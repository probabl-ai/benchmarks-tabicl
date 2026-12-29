"""Tests for the harness-level out-of-memory retry.

``BaseTabICLSolver._run`` runs one attempt with the configured ``offload_mode``;
an out-of-memory failure earns one retry with ``offload_mode="cpu"`` on a
fresh estimator. An out-of-memory failure is a ``RuntimeError`` whose own type
or chain of causes is a torch out-of-memory exception or carries
``"out of memory"`` in its text; TabICL raises its guided error as a
``RuntimeError`` keeping the torch failure as its cause. The tests use a fake
estimator and a fake ``ResourceTracker``, with no checkpoint, device or GPU.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import benchmark_utils.base_solver as base_solver  # noqa: E402
from benchmark_utils.base_solver import BaseTabICLSolver  # noqa: E402


class FakeEstimator:
    """Stand-in: the ``i``-th instance raises ``behaviors[i]``, if any.

    A successful attempt prints the two verbose lines TabICL prints per stage,
    which keeps the solver's batch-count and offload parsers happy.
    """

    behaviors = []
    made = []

    def __init__(self, **params):
        self.offload_mode = params.get("offload_mode")
        index = len(FakeEstimator.made)
        behaviors = FakeEstimator.behaviors
        self.behavior = behaviors[index] if index < len(behaviors) else None
        FakeEstimator.made.append(self)

    def _log_stages(self):
        for stage in ("tf_col", "tf_row", "tf_icl"):
            print(f"estimated batch size for {stage}: 64")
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
    """Resource tracker whose peaks equal the window's creation index."""

    created = 0

    def __init__(self, *args, **kwargs):
        self.index = FakeTracker.created
        FakeTracker.created += 1

    def start(self):
        """Begin the window."""

    def stop(self):
        """Report a peak equal to the window's creation index."""
        keys = ("ram_peak_mb", "ram_end_mb", "vram_peak_mb", "vram_end_mb")
        return dict.fromkeys(keys, float(self.index))


def _make(monkeypatch, behaviors, clock_values, device="cuda", offload_mode=None):
    """Return a solver stub on faked estimator, tracker, clock and GPU lookup."""
    FakeEstimator.behaviors = list(behaviors)
    FakeEstimator.made = []
    FakeTracker.created = 0
    monkeypatch.setattr(base_solver, "ResourceTracker", FakeTracker)
    ticks = iter(clock_values)
    monkeypatch.setattr(
        base_solver, "time", SimpleNamespace(perf_counter=lambda: next(ticks))
    )
    monkeypatch.setattr(base_solver, "get_gpu_info", lambda dev: ("Fake GPU", dev))
    solver = object.__new__(BaseTabICLSolver)
    for name, value in dict(
        estimator_cls=FakeEstimator, task="regression", needs_proba=False,
        device=device, offload_mode=offload_mode, n_estimators=1,
        batch_size=8, memory_budget_mb=1024, memory_profile="normal",
        kv_cache=False, n_jobs=None, use_amp=False,
    ).items():
        setattr(solver, name, value)
    solver.set_objective(
        np.zeros((4, 2)), np.zeros(4), np.zeros((3, 2)), "regression", 10, None
    )
    return solver


def wrapped_oom(message="CUDA out of memory"):
    """Return TabICL's guidance ``RuntimeError`` chained to a torch OOM."""
    failure = RuntimeError("TabICL ran out of accelerator memory during inference.")
    failure.__cause__ = torch.OutOfMemoryError(message)
    return failure


def test_wrapped_oom_is_retried_once_with_cpu_offloading(monkeypatch):
    """A wrapped OOM costs exactly one retry, and only its cost is kept."""
    solver = _make(monkeypatch, [wrapped_oom()], [0.0, 10.0, 100.0, 101.0, 102.0])
    solver._run(1)
    assert [e.offload_mode for e in FakeEstimator.made] == [None, "cpu"]
    assert solver.offload_mode_used == "cpu"
    assert (solver.fit_time, solver.predict_time) == (1.0, 1.0)
    fit, predict = solver.resources_fit, solver.resources_predict
    assert (fit["ram_peak_mb"], predict["ram_peak_mb"]) == (1.0, 2.0)
    assert solver.observations["predict_offload_tf_col"] == "gpu"
    assert solver.get_result()["offload_mode"] == "cpu"


def test_second_wrapped_oom_propagates(monkeypatch):
    """A retry that OOMs too fails the cell; there is no second retry."""
    solver = _make(
        monkeypatch,
        [wrapped_oom("first"), wrapped_oom("second")],
        [0.0, 10.0, 100.0, 110.0],
    )
    with pytest.raises(RuntimeError, match="accelerator memory"):
        solver._run(1)
    assert len(FakeEstimator.made) == 2


def test_non_oom_runtime_error_propagates(monkeypatch):
    """A RuntimeError that is not an out-of-memory failure is not retried."""
    error = RuntimeError("No batching log for tf_col")
    solver = _make(monkeypatch, [error], [0.0, 10.0])
    with pytest.raises(RuntimeError, match="No batching log"):
        solver._run(1)
    assert len(FakeEstimator.made) == 1


def test_cpu_run_does_not_retry(monkeypatch):
    """On CPU there is nothing to fall back to: the failure propagates."""
    solver = _make(monkeypatch, [wrapped_oom()], [0.0, 10.0], device="cpu")
    with pytest.raises(RuntimeError, match="accelerator memory"):
        solver._run(1)
    assert len(FakeEstimator.made) == 1
