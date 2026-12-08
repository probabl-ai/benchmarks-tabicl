"""Tests for the harness-level out-of-memory retry.

The retry lives in ``BaseTabICLSolver._run``: one attempt runs with the
configured ``offload_mode``, and a ``torch.OutOfMemoryError`` from it earns
exactly one retry with ``offload_mode="cpu"`` on a freshly built estimator.
Only the attempt that returns contributes timings, peaks and observations, and
``get_result`` reports that attempt's policy under the ``offload_mode`` key.

These tests use a fake estimator and a fake ``ResourceTracker``: no checkpoint,
no real torch device and no GPU are involved. ``torch.OutOfMemoryError`` is a
plain exception class and can be raised on a CPU-only machine, which is what
the fake estimator does on the attempt it is told to fail. The cleanup that
separates the two attempts runs after the handler has exited, so the failed
attempt's traceback no longer pins its frames and their tensors.
"""

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import benchmark_utils.base_solver as base_solver  # noqa: E402
import benchmark_utils.memory_tracking as memory_tracking  # noqa: E402
import consolidate_result_csv as consolidation  # noqa: E402
import objective as objective_module  # noqa: E402
from benchmark_utils.base_solver import BaseTabICLSolver  # noqa: E402

# Transformer stages that log an offload decision, per phase.
STAGES = ("tf_col", "tf_row", "tf_icl")


class FakeEstimator:
    """Estimator stand-in that fails the attempts it is told to fail.

    ``behaviors[i]`` is raised by the ``i``-th estimator this class builds
    (one estimator per attempt), or ``None`` to succeed. A successful call
    prints the two verbose lines TabICL prints per stage, which keeps the
    solver's batch-count and offload parsers happy on a non-CPU device.
    """

    behaviors = []
    made = []

    def __init__(self, **params):
        self.params = params
        self.offload_mode = params.get("offload_mode")
        self.verbose = params.get("verbose")
        index = len(FakeEstimator.made)
        self.behavior = (
            FakeEstimator.behaviors[index]
            if index < len(FakeEstimator.behaviors)
            else None
        )
        FakeEstimator.made.append(self)

    @classmethod
    def reset(cls, behaviors=()):
        """Set the per-attempt behaviors and forget previous instances."""
        cls.behaviors = list(behaviors)
        cls.made = []

    def _log_stages(self):
        """Print the stage log lines the solver's parsers read."""
        for stage in STAGES:
            print(
                "Available GPU memory: 11.80GB, seq_len: 1000, "
                f"estimated batch size for {stage}: 64"
            )
            print("Offload decision: mode=GPU (reason=output_fits_gpu)")

    def fit(self, X, y):
        """Raise this attempt's behavior, or log the stages and succeed."""
        if self.behavior is not None:
            raise self.behavior
        self._log_stages()

    def predict(self, X):
        """Log the stages and return a zero prediction for every row."""
        self._log_stages()
        return np.zeros(len(X))


class FakeTracker:
    """Resource tracker that reports the window's creation index.

    Numbering the windows makes it observable which attempt's tracker produced
    the recorded peaks: the failed attempt's trackers get the lowest indices.
    """

    created = 0

    def __init__(self, *args, **kwargs):
        self.index = FakeTracker.created
        FakeTracker.created += 1

    def start(self):
        """Begin the window; nothing to do for a deterministic tracker."""

    def stop(self):
        """Report a peak equal to the window's creation index."""
        value = float(self.index)
        return {
            "ram_peak_mb": value,
            "ram_end_mb": value,
            "vram_peak_mb": value,
            "vram_end_mb": value,
        }


def _prepare(monkeypatch, behaviors, clock_values):
    """Install the fake estimator, tracker, clock and GPU-name lookup."""
    FakeEstimator.reset(behaviors)
    FakeTracker.created = 0
    monkeypatch.setattr(base_solver, "ResourceTracker", FakeTracker)

    ticks = iter(clock_values)

    def perf_counter():
        try:
            return next(ticks)
        except StopIteration:  # pragma: no cover - a stray call is a bug
            raise AssertionError("unexpected perf_counter() call") from None

    monkeypatch.setattr(base_solver, "time", SimpleNamespace(perf_counter=perf_counter))
    # get_result resolves the accelerator name; no GPU exists on a CPU box.
    monkeypatch.setattr(
        base_solver, "get_gpu_info", lambda device: ("Fake GPU", device)
    )


def make_solver(device="cuda", offload_mode=None):
    """Return a solver stub wired to the fake estimator."""
    solver = object.__new__(BaseTabICLSolver)
    solver.estimator_cls = FakeEstimator
    solver.task = "regression"
    solver.needs_proba = False
    solver.device = device
    solver.offload_mode = offload_mode
    solver.n_estimators = 1
    solver.batch_size = 8
    solver.kv_cache = False
    solver.n_jobs = None
    solver.use_amp = False
    solver.set_objective(
        np.zeros((4, 2)), np.zeros(4), np.zeros((3, 2)), "regression", 10, None
    )
    return solver


def _spy_retry_calls(monkeypatch):
    """Record every cleanup and attempt call with the exception in flight.

    Each entry is ``("cleanup", exc_type)`` or
    ``("attempt", offload_mode, exc_type)``, where ``exc_type`` is
    ``sys.exc_info()[0]`` at the moment of the call. The order of the entries
    shows where the retry's cleanup sits; the ``exc_type`` shows whether the
    ``except`` block was still running.
    """
    events = []
    original_cleanup = BaseTabICLSolver._cleanup_before_run
    original_attempt = BaseTabICLSolver._run_attempt

    def cleanup(self):
        events.append(("cleanup", sys.exc_info()[0]))
        return original_cleanup(self)

    def attempt(self, offload_mode):
        events.append(("attempt", offload_mode, sys.exc_info()[0]))
        return original_attempt(self, offload_mode)

    monkeypatch.setattr(BaseTabICLSolver, "_cleanup_before_run", cleanup)
    monkeypatch.setattr(BaseTabICLSolver, "_run_attempt", attempt)
    return events


def test_one_oom_is_retried_with_cpu_offloading(monkeypatch):
    """A first-attempt OOM costs exactly one retry, and only its cost is kept."""
    # Attempt 1 fails in fit (two clock reads), attempt 2 runs both phases
    # (three reads): 100 -> 101 is the retry's fit, 101 -> 102 its predict.
    _prepare(
        monkeypatch,
        [torch.OutOfMemoryError("simulated OOM")],
        [0.0, 10.0, 100.0, 101.0, 102.0],
    )
    solver = make_solver(device="cuda", offload_mode=None)

    solver._run(1)

    assert [estimator.offload_mode for estimator in FakeEstimator.made] == [
        None,
        "cpu",
    ]
    assert solver.offload_mode_used == "cpu"
    # Only the successful attempt's windows are recorded: they are the ones
    # created after the failed attempt's single (stopped) tracker.
    assert solver.resources_fit["ram_peak_mb"] == 1.0
    assert solver.resources_predict["ram_peak_mb"] == 2.0
    assert solver.fit_time == 1.0
    assert solver.predict_time == 1.0
    assert solver.observations["predict_offload_tf_col"] == "gpu"

    result = solver.get_result()
    assert result["offload_mode"] == "cpu"
    assert "oom_retried" not in result
    assert "vram_available_mb" not in result


def test_retry_cleanup_runs_after_the_except_block_is_left(monkeypatch):
    """The retry's cleanup meets no exception in flight.

    A live exception keeps its traceback's frames, and the tensors they hold,
    reachable, so the memory only comes back once the handler has exited. The
    recorded call order places the cleanup between the two attempts, and the
    exception type recorded at that call tells whether the handler was still
    running: ``None`` means it had already been left.
    """
    _prepare(
        monkeypatch,
        [torch.OutOfMemoryError("simulated OOM")],
        [0.0, 10.0, 100.0, 101.0, 102.0],
    )
    solver = make_solver(device="cuda", offload_mode=None)
    events = _spy_retry_calls(monkeypatch)

    solver._run(1)

    assert events == [
        ("cleanup", None),
        ("attempt", None, None),
        ("cleanup", None),
        ("attempt", "cpu", None),
    ]


def test_two_ooms_propagate(monkeypatch):
    """A retry that OOMs too fails the cell; there is no second retry."""
    _prepare(
        monkeypatch,
        [torch.OutOfMemoryError("first"), torch.OutOfMemoryError("second")],
        [0.0, 10.0, 100.0, 110.0],
    )
    solver = make_solver(device="cuda", offload_mode=None)

    with pytest.raises(torch.OutOfMemoryError, match="second"):
        solver._run(1)

    assert len(FakeEstimator.made) == 2


def test_non_oom_exception_is_not_retried(monkeypatch):
    """Any other exception propagates from the first attempt."""
    _prepare(monkeypatch, [ValueError("not an OOM")], [0.0, 10.0])
    solver = make_solver(device="cuda", offload_mode=None)

    with pytest.raises(ValueError, match="not an OOM"):
        solver._run(1)

    assert len(FakeEstimator.made) == 1


def test_cpu_run_does_not_retry(monkeypatch):
    """On CPU there is nothing to fall back to: the OOM propagates at once."""
    _prepare(monkeypatch, [torch.OutOfMemoryError("cpu OOM")], [0.0, 10.0])
    solver = make_solver(device="cpu", offload_mode=None)

    with pytest.raises(torch.OutOfMemoryError):
        solver._run(1)

    assert len(FakeEstimator.made) == 1


def test_policy_already_cpu_does_not_retry(monkeypatch):
    """A second identical attempt cannot succeed, so it is not made."""
    _prepare(monkeypatch, [torch.OutOfMemoryError("cpu-policy OOM")], [0.0, 10.0])
    solver = make_solver(device="cuda", offload_mode="cpu")

    with pytest.raises(torch.OutOfMemoryError):
        solver._run(1)

    assert len(FakeEstimator.made) == 1


def test_successful_first_attempt_records_configured_policy(monkeypatch):
    """Without an OOM the configured policy is the one reported."""
    _prepare(monkeypatch, [], [0.0, 1.0, 2.0])
    solver = make_solver(device="cuda", offload_mode=None)

    solver._run(1)

    assert len(FakeEstimator.made) == 1
    assert solver.offload_mode_used is None
    assert solver.fit_time == 1.0
    assert solver.predict_time == 1.0
    result = solver.get_result()
    assert result["offload_mode"] is None
    assert "oom_retried" not in result


def test_available_memory_is_gone_everywhere():
    """The parameter, its payload key and its columns no longer exist."""
    assert "available_memory" not in BaseTabICLSolver.parameters
    assert "offload_mode" in BaseTabICLSolver.parameters
    assert BaseTabICLSolver.parameters["offload_mode"] == [None]

    evaluate_params = inspect.signature(
        objective_module.Objective.evaluate_result
    ).parameters
    assert "available_memory" not in evaluate_params
    assert "vram_available_mb" not in evaluate_params
    assert "offload_mode" in evaluate_params
    assert "oom_retried" not in evaluate_params

    assert not hasattr(memory_tracking, "allocate_vram_reserve")
    assert not hasattr(memory_tracking, "get_available_vram_mb")


def test_consolidation_reports_the_offload_mode_column():
    """The effective policy is one column named exactly ``Offload mode``."""
    mapping = consolidation.PARQUET_TABLE_DISPLAY_MAPPING
    assert mapping["objective_offload_mode"] == "Offload mode"
    # The requested policy stays in the parquet and out of the table.
    assert "p_solver_offload_mode" not in mapping
    # There is no retry column: the policy value carries the retry.
    assert "objective_oom_retried" not in mapping
    assert "OOM retried" not in consolidation.TABLE_DISPLAY_ORDER

    order = list(consolidation.TABLE_DISPLAY_ORDER)
    assert order.count("Offload mode") == 1
    # The effective policy introduces the six resolved-placement columns.
    assert (
        order.index("Offload mode") == order.index(consolidation.OFFLOAD_COLUMNS[0]) - 1
    )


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
        "p_solver_offload_mode": None,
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


def test_legacy_parquet_loads_with_empty_offload_cells(tmp_path):
    """A pre-retry parquet keeps loading, its new column left empty."""
    legacy = _row(p_dataset_n_train_samples=1000)
    current = _row(
        p_dataset_n_train_samples=5000,
        objective_offload_mode="cpu",
    )

    legacy_path = tmp_path / "legacy.parquet"
    current_path = tmp_path / "current.parquet"
    pd.DataFrame([legacy]).to_parquet(legacy_path)
    pd.DataFrame([current]).to_parquet(current_path)

    table = consolidation._build_table([str(legacy_path), str(current_path)])
    by_train = table.set_index(consolidation.NB_TRAIN_SAMPLES)

    assert by_train.loc[1000, consolidation.OFFLOAD_MODE] == ""
    assert by_train.loc[5000, consolidation.OFFLOAD_MODE] == "cpu"
    assert "OOM retried" not in table.columns


def test_offload_mode_column_reports_the_policy_used(tmp_path):
    """A recorded ``cpu`` fills the cell; the requested ``None`` stays out."""
    row = _row(
        p_solver_offload_mode=None,
        objective_offload_mode="cpu",
    )
    path = tmp_path / "retried.parquet"
    pd.DataFrame([row]).to_parquet(path)

    table = consolidation._build_table([str(path)])
    assert table.loc[0, consolidation.OFFLOAD_MODE] == "cpu"
    assert "p_solver_offload_mode" not in table.columns


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
