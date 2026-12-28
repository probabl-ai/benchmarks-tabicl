"""Tests for the batch-count parser and the low-profile row-batch count.

``_record_nb_batches`` reads one phase log string and writes counts into
``self.observations``, so each test builds a solver stub carrying only the
attributes the parser touches (``observations``, ``kv_cache``, ``device``,
``memory_profile``) and feeds it a captured log; no estimator, device or GPU
is involved.

The low-profile chunked pass prints three lines per pass in tabicl's
``_embed_rows_chunked``; ``low_profile_block`` reproduces them byte for byte
from the format strings there.
"""

import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmark_utils.base_solver import (  # noqa: E402
    _OFFLOAD_STAGES,
    _ROW_BATCHES_TF_COL_RE,
    BaseTabICLSolver,
)

PHASES = ("fit", "predict")


def make_solver(kv_cache=True, device="cuda", memory_profile="low"):
    """Return a solver stub carrying only the batch-parser state."""
    solver = object.__new__(BaseTabICLSolver)
    solver.kv_cache = kv_cache
    solver.device = device
    solver.memory_profile = memory_profile
    solver.observations = {
        f"{phase}_{kind}_{stage}": None
        for phase in PHASES
        for kind in ("nb_batches", "offload")
        for stage in _OFFLOAD_STAGES
    }
    for phase in PHASES:
        solver.observations[f"{phase}_nb_row_batches_tf_col"] = None
    return solver


def low_profile_block(
    *,
    row_budget_mb=1024,
    seq_len=1000,
    inner=64,
    mode_name="none",
    output_mb=128.0,
    row_chunk_size=512,
    num_batches=8,
    total_rows=4096,
):
    """Reproduce the three lines of tabicl's chunked low-profile pass.

    The format strings mirror ``_embed_rows_chunked`` in tabicl's
    ``_model/tabicl.py`` byte for byte, including the blank line that opens
    the budget line.
    """
    return (
        f"\nBatch memory budget: {row_budget_mb / 1024:.2f}GB "
        f"({row_budget_mb:.0f}MB static budget), seq_len: {seq_len}, "
        f"estimated batch size for tf_row: {inner}\n"
        f"Offload request: mode={mode_name}, output size: "
        f"{output_mb / 1024:.2f}GB (repeat=1), device budget: "
        f"{row_budget_mb / 1024:.2f}GB\n"
        f"tf_col row batches: batch size {row_chunk_size}, "
        f"{num_batches} batches over {total_rows} rows\n"
    )


def stage_log(stage, mode="GPU"):
    """Reproduce the two lines the inference manager prints for one stage."""
    return (
        f"\nAvailable GPU memory: 11.80GB, seq_len: 1000, "
        f"estimated batch size for {stage}: 64\n"
        f"Offload decision: mode={mode} (reason=output_fits_gpu)\n"
        f"Output size: 0.10GB (repeat=2), CPU free: 40.00GB, "
        f"GPU free: 11.80GB\n"
    )


def bar(stage, total):
    """Return a completed tqdm progress line for one stage."""
    return f"Processing {stage}: 100%|##########| {total}/{total} [00:00<00:00]\n"


def fit_log(num_batches=12, tf_col_batches=4):
    """Return a low-profile fit log: manager blocks plus the chunked block."""
    return (
        stage_log("tf_col")
        + bar("tf_col", tf_col_batches)
        + low_profile_block(num_batches=num_batches, total_rows=512 * num_batches)
        + bar("tf_row", num_batches)
        + stage_log("tf_icl")
        + bar("tf_icl", 1)
    )


def cached_predict_log(inner=64, num_batches=12, tf_row_batches=None):
    """Return a cached low-profile predict log: no manager tf_col block."""
    tf_row_batches = num_batches if tf_row_batches is None else tf_row_batches
    return (
        low_profile_block(
            inner=inner,
            num_batches=num_batches,
            total_rows=512 * num_batches,
        )
        + bar("tf_row", tf_row_batches)
        + stage_log("tf_icl")
        + bar("tf_icl", 1)
    )


def test_block_matches_the_dedicated_regex_with_expected_groups():
    """The dedicated regex reads chunk size, batch count and row count."""
    block = low_profile_block(row_chunk_size=256, num_batches=7, total_rows=1792)
    assert _ROW_BATCHES_TF_COL_RE.findall(block) == [("256", "7", "1792")]


def test_low_profile_fit_records_stage_and_row_batch_counts():
    """A chunked low-profile fit fills both the stage and row-batch keys."""
    solver = make_solver(memory_profile="low")
    log = fit_log(num_batches=12, tf_col_batches=4)
    solver._record_nb_batches("fit", log)

    assert solver.observations["fit_nb_batches_tf_col"] == 4
    assert solver.observations["fit_nb_batches_tf_row"] == 12
    assert solver.observations["fit_nb_batches_tf_icl"] == 1
    assert solver.observations["fit_nb_row_batches_tf_col"] == 12
    assert solver.observations["predict_nb_row_batches_tf_col"] is None


def test_offload_request_line_records_no_decision():
    """The chunked block's ``Offload request:`` line yields no offload value."""
    solver = make_solver(memory_profile="low")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        solver._record_offload("fit", fit_log())

    assert solver.observations["fit_offload_tf_col"] == "gpu"
    assert solver.observations["fit_offload_tf_row"] is None
    assert solver.observations["fit_offload_tf_icl"] == "gpu"


def test_cached_low_profile_predict_records_row_batch_count_without_raising():
    """A cached predict log leaves tf_col unset and records its row count."""
    solver = make_solver(memory_profile="low")
    solver._record_nb_batches("predict", cached_predict_log(num_batches=12))

    assert solver.observations["predict_nb_batches_tf_col"] is None
    assert solver.observations["predict_nb_row_batches_tf_col"] == 12
    assert solver.observations["predict_nb_batches_tf_row"] == 12
    assert solver.observations["predict_nb_batches_tf_icl"] == 1


def test_cached_predict_log_still_raises_under_the_normal_profile():
    """The absent tf_col manager line raises outside the low profile."""
    solver = make_solver(memory_profile="normal")
    with pytest.raises(RuntimeError, match="No batching log for tf_col during predict"):
        solver._record_nb_batches("predict", cached_predict_log(num_batches=12))


def test_tf_row_manager_line_and_row_batch_line_feed_separate_keys():
    """The tf_row batch count and the row-chunk count stay in distinct keys."""
    solver = make_solver(memory_profile="low")
    log = cached_predict_log(inner=32, num_batches=12, tf_row_batches=24)
    solver._record_nb_batches("predict", log)

    assert solver.observations["predict_nb_batches_tf_row"] == 24
    assert solver.observations["predict_nb_row_batches_tf_col"] == 12
    assert solver.observations["fit_nb_batches_tf_row"] is None
    assert solver.observations["fit_nb_row_batches_tf_col"] is None


def test_last_row_batches_line_in_the_phase_log_wins():
    """Two chunked passes in one phase log record the second count."""
    solver = make_solver(memory_profile="low")
    log = (
        low_profile_block(num_batches=8, total_rows=4096)
        + bar("tf_row", 8)
        + low_profile_block(num_batches=5, total_rows=2560)
        + bar("tf_row", 5)
        + stage_log("tf_icl")
        + bar("tf_icl", 1)
    )
    solver._record_nb_batches("predict", log)

    assert solver.observations["predict_nb_row_batches_tf_col"] == 5


def test_cpu_run_keeps_row_batch_keys_none():
    """The CPU single-pass short-circuit leaves the row-batch keys empty."""
    solver = make_solver(device="cpu", memory_profile="low")
    solver._record_nb_batches("fit", "")
    solver._record_nb_batches("predict", "")

    assert solver.observations["fit_nb_batches_tf_col"] == 1
    assert solver.observations["predict_nb_batches_tf_col"] == 1
    assert solver.observations["fit_nb_row_batches_tf_col"] is None
    assert solver.observations["predict_nb_row_batches_tf_col"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
