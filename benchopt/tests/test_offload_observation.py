"""Tests for the per-stage offload observations and their consolidated columns.

The solver's ``_record_offload`` is exercised on a stub instance: it reads a
captured log string and writes into ``self.observations``, so the attributes it
touches (``observations``, ``kv_cache``, ``device``) are set directly and no
estimator, torch device or GPU is involved.
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import consolidate_result_csv as consolidation  # noqa: E402
from benchmark_utils.base_solver import (  # noqa: E402
    _OFFLOAD_STAGES,
    BaseTabICLSolver,
)

PHASES = ("fit", "predict")


def make_solver(kv_cache=True, device="cuda"):
    """Return a solver stub carrying only the offload-recording state."""
    solver = object.__new__(BaseTabICLSolver)
    solver.kv_cache = kv_cache
    solver.device = device
    solver.observations = {
        f"{phase}_offload_{stage}": None
        for phase in PHASES
        for stage in _OFFLOAD_STAGES
    }
    return solver


def offload_values(solver):
    """Return only the offload observations of a solver stub."""
    return {
        key: value for key, value in solver.observations.items() if "_offload_" in key
    }


def stage_log(stage, mode):
    """Reproduce the two lines InferenceManager prints for one stage."""
    return (
        f"\nAvailable GPU memory: 11.80GB, seq_len: 1000, "
        f"estimated batch size for {stage}: 64\n"
        f"Offload decision: mode={mode} (reason=output_fits_gpu)\n"
        f"Output size: 0.10GB (repeat=2), CPU free: 40.00GB, "
        f"GPU free: 11.80GB\n"
    )


def phase_log(*decisions):
    """Join per-stage log fragments, with tqdm progress lines in between."""
    text = ""
    for stage, mode in decisions:
        text += stage_log(stage, mode)
        text += f"Processing {stage}: 100%|##########| 1/1 [00:00<00:00]\n"
    return text


def record(solver, phase, log):
    """Run one phase log and return the RuntimeWarnings it emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver._record_offload(phase, log)
    return [item for item in caught if issubclass(item.category, RuntimeWarning)]


def recorded_decisions(log):
    """Run one fit log and return the observations plus any warnings."""
    solver = make_solver()
    caught = record(solver, "fit", log)
    return solver, caught


def test_agreeing_stages_are_recorded():
    """Each stage's decision lands in its own fit column."""
    solver, caught = recorded_decisions(
        phase_log(("tf_col", "GPU"), ("tf_row", "GPU"), ("tf_icl", "GPU"))
    )

    assert offload_values(solver) == {
        "fit_offload_tf_col": "gpu",
        "fit_offload_tf_row": "gpu",
        "fit_offload_tf_icl": "gpu",
        "predict_offload_tf_col": None,
        "predict_offload_tf_row": None,
        "predict_offload_tf_icl": None,
    }
    assert caught == []


def test_phases_keep_their_own_placement_per_stage():
    """One stage can resolve to cpu in fit and gpu in predict."""
    solver = make_solver()
    record(solver, "fit", phase_log(("tf_col", "CPU"), ("tf_row", "CPU")))
    record(solver, "predict", phase_log(("tf_col", "GPU"), ("tf_row", "GPU")))

    assert solver.observations["fit_offload_tf_col"] == "cpu"
    assert solver.observations["fit_offload_tf_row"] == "cpu"
    assert solver.observations["predict_offload_tf_col"] == "gpu"
    assert solver.observations["predict_offload_tf_row"] == "gpu"
    assert solver.observations["fit_offload_tf_icl"] is None
    assert solver.observations["predict_offload_tf_icl"] is None


def test_each_decision_goes_to_the_stage_named_above_it():
    """A silent middle stage keeps its column empty while the others record."""
    log = (
        stage_log("tf_col", "CPU")
        + "Processing tf_col: 100%|##########| 4/4 [00:01<00:00]\n"
        + "Not enough GPU memory for the tf_row output; splitting inputs\n"
        + stage_log("tf_icl", "DISK")
        + "Processing tf_icl: 100%|##########| 1/1 [00:02<00:00]\n"
    )
    solver, caught = recorded_decisions(log)

    assert solver.observations["fit_offload_tf_col"] == "cpu"
    assert solver.observations["fit_offload_tf_icl"] == "disk"
    assert solver.observations["fit_offload_tf_row"] is None
    assert caught == []


def test_repr_cache_fit_leaves_the_icl_column_empty_and_silent():
    """A repr-cache fit logs no ICL decision and stays quiet."""
    log = stage_log("tf_col", "GPU") + stage_log("tf_row", "GPU")
    solver = make_solver()
    caught = record(solver, "fit", log)

    assert solver.observations["fit_offload_tf_col"] == "gpu"
    assert solver.observations["fit_offload_tf_row"] == "gpu"
    assert solver.observations["fit_offload_tf_icl"] is None
    assert caught == []


def test_phase_without_decisions_warns_once_and_stays_empty():
    """A phase logging no decision fills nothing and warns once."""
    log = "Processing tf_col: 100%|##########| 1/1 [00:00<00:00]\n"
    solver, caught = recorded_decisions(log)

    assert set(offload_values(solver).values()) == {None}
    assert len(caught) == 1
    assert "fit" in str(caught[0].message)


def test_kv_cache_false_fit_is_silent():
    """A fit that runs no transformer records nothing and warns nothing."""
    solver = make_solver(kv_cache=False)
    log = phase_log(("tf_col", "GPU"), ("tf_row", "GPU"), ("tf_icl", "GPU"))
    caught = record(solver, "fit", log)

    assert caught == []
    assert set(offload_values(solver).values()) == {None}


def test_unknown_mode_is_recorded_as_logged_and_warns():
    """A token outside gpu/cpu/disk is kept lower-cased and warns."""
    solver, caught = recorded_decisions(phase_log(("tf_col", "NUMA")))

    assert solver.observations["fit_offload_tf_col"] == "numa"
    assert len(caught) == 1
    assert "numa" in str(caught[0].message)
    assert "tf_col" in str(caught[0].message)


def test_cpu_device_records_nothing_and_warns_per_phase():
    """A silent device yields empty columns and one warning per phase."""
    solver = make_solver(device="cpu")
    fit_warnings = record(solver, "fit", "")
    predict_warnings = record(solver, "predict", "")

    assert set(offload_values(solver).values()) == {None}
    assert len(fit_warnings) == 1
    assert len(predict_warnings) == 1
    assert "fit" in str(fit_warnings[0].message)
    assert "predict" in str(predict_warnings[0].message)


def _row(**overrides):
    """Return one parquet-shaped result row for the consolidation tests."""
    row = {
        "p_dataset_task": "classification",
        "p_dataset_n_train_samples": 1000,
        "p_dataset_n_features": 20,
        "p_dataset_n_test_samples": 200,
        "p_dataset_n_classes": 10,
        "p_solver_n_estimators": 4,
        "objective_fit_time": 1.0,
        "objective_predict_time": 0.5,
        "objective_ram_peak_mb": 1000.0,
        "objective_vram_peak_mb": 500.0,
        "objective_accuracy": 0.9,
        "objective_log_loss": 0.4,
        "p_solver_batch_size": 8,
        "p_solver_kv_cache": True,
        "p_solver_offload_mode": "auto",
        "p_solver_available_memory": None,
        "p_solver_n_jobs": -1,
        "p_solver_device": "cuda",
        "p_solver_use_amp": False,
        "objective_gpu_name": "Fake GPU",
        "platform": "Linux",
        "platform-architecture": "x86_64",
        "platform-release": "6.0",
        "platform-version": "test",
        "system-cpus": 8,
        "system-processor": "Fake CPU",
        "system-ram (GB)": 32,
        "version-cuda": "12.0",
        "objective_torch_version": "2.15.0",
        "objective_tabicl_version": "2.2.0",
        "version-numpy": "2.0.0",
        "version-scipy": "1.14.0",
        "p_obj_objective_label": "test",
        "run_date": "2026-12-03",
    }
    row.update(overrides)
    return row


def test_consolidation_shows_six_columns_unaveraged_and_backfills_legacy(tmp_path):
    """Six populated cells sit beside a legacy row with six empty ones."""
    new_row = _row(
        p_dataset_n_train_samples=5000,
        objective_fit_offload_tf_col="cpu",
        objective_fit_offload_tf_row="gpu",
        objective_fit_offload_tf_icl="gpu",
        objective_predict_offload_tf_col="gpu",
        objective_predict_offload_tf_row="cpu",
        objective_predict_offload_tf_icl="disk",
    )
    legacy_row = _row()

    new_path = tmp_path / "new.parquet"
    legacy_path = tmp_path / "legacy.parquet"
    pd.DataFrame([new_row]).to_parquet(new_path)
    pd.DataFrame([legacy_row]).to_parquet(legacy_path)

    table = consolidation._build_table([str(legacy_path), str(new_path)])
    columns = consolidation.OFFLOAD_COLUMNS
    by_train = table.set_index(consolidation.NB_TRAIN_SAMPLES)[columns]

    assert list(columns) == [
        "Offload fit tf_col",
        "Offload fit tf_row",
        "Offload fit tf_icl",
        "Offload predict tf_col",
        "Offload predict tf_row",
        "Offload predict tf_icl",
    ]
    assert by_train.loc[5000].tolist() == [
        "cpu",
        "gpu",
        "gpu",
        "gpu",
        "cpu",
        "disk",
    ]
    assert by_train.loc[1000].tolist() == [""] * 6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
