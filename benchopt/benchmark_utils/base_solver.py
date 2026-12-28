"""Shared base class for the TabICL classifier and regressor solvers.

Both solvers share the entire inference+measurement pipeline; only the
estimator class, the task they accept, and whether they produce
probabilities differ. Those specifics are declared via class attributes on
the concrete subclass, and everything else lives here.

Measurement windows
-------------------
``run`` always does ``fit`` then ``predict`` inline (benchopt's ``time``
covers both). Peak RAM and peak VRAM are recorded **separately for the fit
and predict phases**: a ``ResourceTracker`` is started before fit and
stopped right after fit (``resources_fit``), then a fresh tracker is started
before predict and stopped after predict (``resources_predict``). A combined
``ram_peak_mb`` / ``vram_peak_mb`` (max of the two windows) is also reported
as the headline aggregate peak.

| kv_cache | benchopt ``time`` | fit-window peak | predict-window peak |
|----------|-------------------|-----------------|---------------------|
| True     | fit + predict     | fit(cache)      | predict             |
| False    | fit + predict     | fit             | predict             |

``fit_time`` and ``predict_time`` are always reported separately as objective
metrics. The per-phase peaks (``ram_peak_fit_mb``, ``vram_peak_predict_mb``,
``vram_peak_fit_mb``, ``vram_peak_predict_mb``) are also reported.

Batch observations
------------------
The estimator runs with ``verbose=True`` and the fit and predict logs are
captured to count how many batches each transformer stage processed. The counts
are stored in ``self.observations`` as ``{fit,predict}_nb_batches_{tf_col,
tf_row,tf_icl}`` and reported as objective metrics. A stage that does not run
(every stage of the fit when ``kv_cache=False``; ``tf_icl`` of the fit when
``kv_cache='repr'``, which caches row representations instead) stays ``None``.

The same logs carry TabICL's *resolved* offload decision for each stage it
auto-batches. TabICL prints ``estimated batch size for <stage>: ...`` followed
by ``Offload decision: mode=<GPU|CPU|DISK> (reason=...)``, so each decision is
attributed to the stage named on the line above it and stored as
``{fit,predict}_offload_{tf_col,tf_row,tf_icl}``, reported as
``objective_<key>``. The value is the placement TabICL resolved for that
stage: ``gpu`` when its outputs were kept on the accelerator, ``cpu`` when
they were kept in host memory, ``disk`` when they were written to the disk
offload directory. Read them next to the solver's ``offload_mode`` parameter,
which is the requested policy. They are per-run observations, never averaged.
The ``offload_mode`` result key records the policy the successful attempt
actually ran with, i.e. ``cpu`` when an out-of-memory retry switched it. That
is a per-run observation, never averaged.

A stage that logs no decision keeps ``None`` in its own column. A phase whose
log carries no decision line at all leaves all three of its columns ``None``
and emits a ``RuntimeWarning`` naming the phase. A mode token outside
``gpu``/``cpu``/``disk`` is recorded as logged and emits a ``RuntimeWarning``.
A fit with ``kv_cache=False`` runs no transformer and records nothing.

Under the low memory profile, the row pass runs in chunks and prints three
lines per chunked pass: ``Batch memory budget: ... estimated batch size for
tf_row: ...``, ``Offload request: mode=...`` and ``tf_col row batches: batch
size <chunk>, <count> batches over <rows> rows``. A stage's slot in
``{fit,predict}_nb_batches_{tf_col,tf_row,tf_icl}`` holds the total of its
``Processing <stage>`` progress bar, or 1 when the stage runs unsplit; the
``estimated batch size for <stage>:`` line only establishes that the stage ran.
In the chunked block that bar runs over the row chunks, so
``{fit,predict}_nb_batches_tf_row`` records the row-chunk count, and the batch
size printed on the budget line stays a per-chunk batch size. The count in the
middle field of the ``tf_col row batches:`` line is stored as
``{fit,predict}_nb_row_batches_tf_col`` and reported as ``objective_<key>``.
Each capture reads its own line. The offload parser matches ``Offload
decision:``, which the inference manager prints, so the chunked block's
``Offload request:`` line records no decision.

A phase that prints no ``tf_col row batches:`` line keeps ``None`` in the
row-batch column, which covers CPU runs and the normal profile. A low-profile
predict pass served from a populated column cache skips the manager's
``tf_col`` pass and prints no ``estimated batch size for tf_col:`` line: its
``predict_nb_batches_tf_col`` is ``None`` and ``predict_nb_row_batches_tf_col``
carries the row-chunk count.

Out-of-memory retry
-------------------
``run`` cleans the device, then runs one attempt covering both ``fit`` and
``predict`` with the configured ``offload_mode``. On an accelerator, an
attempt that fails with an out-of-memory error earns exactly one retry with
``offload_mode="cpu"``.

An out-of-memory failure is recognized by ``_is_torch_oom``, which walks the
exception and its chain of causes (``__cause__`` and ``__context__``) and
matches an exception that is a torch out-of-memory type or whose text carries
``"out of memory"``. TabICL reports the failure as a ``RuntimeError`` carrying
its guidance text, with the torch failure attached as the cause.

The cleanup that separates the two attempts runs after the ``except`` block
has been left, and that ordering is what makes it effective. While the handler
runs, the exception and its traceback keep every frame of the failed attempt
alive, and those frames hold its tensors, so a cleanup inside the handler
leaves the attempt's memory charged to the card. The handler records the
failure and returns; once it has exited, nothing references the exception,
the collector releases the attempt's tensors, and ``empty_cache`` hands their
blocks back to the driver. The retry then rebuilds the estimator from scratch
and runs the whole attempt again under ``offload_mode="cpu"``.

Nothing else is retried. A second OOM propagates and the cell fails, as does
any non-OOM exception, an OOM on ``device="cpu"`` (where there is nothing to
fall back to) and an OOM on a run whose policy is already ``"cpu"`` (where a
second identical attempt cannot succeed).

Only the attempt that returns contributes to the result: its ``fit_time``,
``predict_time``, RAM/VRAM peaks and batch observations are the ones recorded,
so the failed attempt's cost never leaks into the numbers. ``get_result``
reports the policy of that attempt under the ``offload_mode`` result key,
which carries the retry on its own: the requested policy is ``None`` in the
grid, so a ``cpu`` value only comes from the fallback.
"""

import contextlib
import gc
import io
import re
import shutil
import tempfile
import time
import warnings
from pathlib import Path

import tabicl
import torch
from benchopt import BaseSolver

from benchmark_utils.defaults import (
    DEVICE_GRID,
    check_estimator_default,
    check_grid_contains_estimator_default,
    is_device_available,
)
from benchmark_utils.memory_tracking import (
    ResourceTracker,
    cleanup_before_run,
    get_gpu_info,
)

# TabICL's default batch size. The grid literal is verified at import against
# both estimator signatures by ``_verify_grid_defaults``.
_DEFAULT_BATCH_SIZE = 8

# Grid entries whose value is the estimator default itself. Each grid holds
# that single value, and the guard checks it against both estimator classes.
_GRID_EQUALS_DEFAULT = (
    "batch_size",
    "memory_budget_mb",
    "memory_profile",
    "offload_mode",
    "use_amp",
    "n_jobs",
)

# Grid entries that sweep several values, one of which must be the estimator
# default.
_GRID_CONTAINS_DEFAULT = ("n_estimators",)


def _verify_grid_defaults(parameters):
    """Check every default-mirroring grid entry against both estimators.

    ``parameters`` is ``BaseTabICLSolver.parameters``. For each parameter in
    ``_GRID_EQUALS_DEFAULT`` the grid's single value must equal the default of
    both ``TabICLClassifier`` and ``TabICLRegressor``; for each parameter in
    ``_GRID_CONTAINS_DEFAULT`` the swept grid must contain that default. A
    drift raises ``RuntimeError`` at import time.
    """
    for estimator_cls in (tabicl.TabICLClassifier, tabicl.TabICLRegressor):
        for param_name in _GRID_EQUALS_DEFAULT:
            (value,) = parameters[param_name]
            check_estimator_default(estimator_cls, param_name, value)
        for param_name in _GRID_CONTAINS_DEFAULT:
            check_grid_contains_estimator_default(
                estimator_cls, param_name, parameters[param_name]
            )


# ``InferenceManager`` prints a stage's batch-size estimate directly above the
# offload decision it resolves, which is how each decision is attributed to a
# stage.
_ESTIMATED_BATCH_SIZE_RE = re.compile(r"estimated batch size for (\w+):")
_OFFLOAD_DECISION_RE = re.compile(r"Offload decision: mode=(\w+)")

# The low memory profile's row-chunked pass prints one line per chunked pass
# with the row-chunk size, the batch count and the row count. The middle field
# is the row-batch count recorded in ``{phase}_nb_row_batches_tf_col``.
_ROW_BATCHES_TF_COL_RE = re.compile(
    r"tf_col row batches: batch size (\d+), (\d+) batches over (\d+) rows"
)

# The placements TabICL logs, as the lowercase names of its offload modes.
_KNOWN_OFFLOAD_MODES = frozenset({"gpu", "cpu", "disk"})

# Transformer stages that auto-batch and log an offload decision.
_OFFLOAD_STAGES = ("tf_col", "tf_row", "tf_icl")


def _is_torch_oom(exc):
    """Return True when ``exc`` reports a torch out-of-memory failure.

    A failure matches when the exception, or any exception in its chain
    (``__cause__`` and ``__context__``), is an instance of a torch
    out-of-memory exception type or carries ``"out of memory"`` in its
    lowercased text. Older torch releases raise a plain ``RuntimeError`` with
    that text, and TabICL raises a ``RuntimeError`` with its guidance text and
    the original torch failure as the cause, so the whole chain is walked.
    """
    oom_types = tuple(
        oom_type
        for oom_type in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        )
        if oom_type is not None
    )
    seen = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if oom_types and isinstance(current, oom_types):
            return True
        if "out of memory" in str(current).lower():
            return True
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return False


class BaseTabICLSolver(BaseSolver):
    """Common TabICL solver logic; subclass to pin an estimator + task.

    Subclass attributes
    -------------------
    name : str
        Benchopt display/CLI identifier.
    estimator_cls : type
        ``tabicl.TabICLClassifier`` or ``tabicl.TabICLRegressor``.
    task : str
        ``"classification"`` or ``"regression"`` — the only task this solver
        runs; other tasks are skipped.
    needs_proba : bool
        If True, ``run`` also calls ``predict_proba`` and returns ``y_score``
        (classifier only).
    test_config : dict
        Per-subclass fast config for ``benchopt test`` (must pin ``task`` and
        ``device``).
    """

    # --- subclass-overridden hooks ----------------------------------------

    # Grid of TabICL inference knobs that affect walltime / memory.
    parameters = {
        "n_estimators": [1, 2, 4, 8],
        # The library default. The 1-vs-default sweep lives in run.sh's solver
        # strings; the grid keeps the default alone.
        "batch_size": [_DEFAULT_BATCH_SIZE],
        # The library default. Each auto-batching stage sizes its batches from
        # this budget; the parameter stays in the grid so the solved cell
        # records it.
        "memory_budget_mb": [1024],
        # The library default. "low" trades extra compute time for a lower
        # peak memory on large tables; the parameter stays in the grid so the
        # solved cell records which profile it ran.
        "memory_profile": ["normal"],
        "kv_cache": [False, "repr", True],
        # The library default, i.e. no offloading. The parameter stays in the
        # grid so the solved cell records the policy it asked for, next to the
        # ``offload_mode`` result key that records the policy that actually ran.
        "offload_mode": [None],
        # No disk_offload_dir here — it comes from the objective's scratch_dir
        # parameter (see get_objective), so it's set once for all solvers.
        # TabICL's default: None leaves PyTorch's thread count alone (the
        # number of physical CPU cores). ``-1`` would use every logical core.
        "n_jobs": [None],
        "device": DEVICE_GRID,  # explicit; unavailable devices are skipped
        "use_amp": ["auto"],  # automatic mixed precision; extend to sweep later
    }

    # --- shared implementation --------------------------------------------

    def skip(self, X_train, y_train, X_test, task, n_classes, scratch_dir):
        if task != self.task:
            return True, f"{self.name} only handles {self.task}."
        # ``n_classes`` is only meaningful for classification; the cartesian
        # product creates one regression instance per n_classes value with
        # identical data. Keep n_classes=10 as the canonical regression
        # instance and skip the redundant duplicates.
        if task == "regression" and n_classes != 10:
            return True, "n_classes is only used for classification."
        # kv_cache only supports up to 10 classes; skip when above the limit.
        if self.kv_cache and task == "classification" and n_classes > 10:
            return True, f"kv_cache={self.kv_cache!r} only supports n_classes <= 10."
        if not is_device_available(self.device):
            return True, f"device {self.device!r} is not available on this host."
        # disk offload needs a scratch dir; skip (not error) so the full grid
        # runs cleanly without crashing on this config.
        if self.offload_mode == "disk" and scratch_dir is None:
            return True, (
                "scratch_dir must be set when offload_mode='disk'; pass it "
                "via the objective, e.g. "
                '-o "TabICL inference[scratch_dir=/scratch/tabicl]".'
            )
        return False, None

    def _resolve_disk_offload_dir(self):
        """Resolve the disk-offload directory for ``offload_mode='disk'``.

        Uses the objective-provided ``scratch_dir`` as the parent, creating a
        ``disk-offload`` subdirectory inside it (so multiple solvers sharing
        the same scratch dir stay isolated). A fresh, unique subdirectory is
        created on every call so a run never reuses offload files left behind
        by a previous run (or by the warm-up estimator). The resolved path is
        stored on ``self._disk_offload_dir_used`` for reporting in results.
        """
        parent = Path(self.scratch_dir) / "disk-offload"
        parent.mkdir(parents=True, exist_ok=True)
        # Unique per-call subdir to isolate this run's offload files.
        run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
        return str(run_dir)

    def _cleanup_disk_offload_dir(self):
        """Delete the per-run disk-offload directory after the run is done.

        The offload files are only needed during fit/predict; once ``run``
        has stored the predictions they can be removed. The path string in
        ``self._disk_offload_dir_used`` is preserved for ``get_result`` to
        report in the results parquet. Errors are ignored (e.g. if the dir
        was already removed or is on a stale NFS handle).
        """
        d = getattr(self, "_disk_offload_dir_used", None)
        if d is not None:
            shutil.rmtree(d, ignore_errors=True)

    def _cleanup_before_run(self):
        """Release the previous attempt's state, then clean the device.

        Drops the fitted estimator (with its KV cache, which lives on the
        device) and the attempt's disk-offload directory, then calls the
        module-level ``cleanup_before_run`` (gc, host-cache release, synchronize
        and ``empty_cache``). It runs at the start and in the ``finally`` of
        every ``run``, at the end of ``warm_up``, and between the two attempts
        of an out-of-memory retry: benchopt keeps every solver instance alive for
        the whole invocation, so whatever an attempt still references stays
        charged to the driver and would otherwise be charged to the next
        measurement. The retry calls it from outside the handler, after the
        exception and its traceback have been dropped; a call inside the handler
        frees nothing, because the traceback still holds the failed attempt's
        frames and their tensors.

        The disk-offload cleanup belongs here because every attempt allocates
        its own directory, and a retry overwrites ``_disk_offload_dir_used``
        with the new one. Without the call between attempts, the failed
        attempt's directory would be orphaned: its path is no longer recorded
        anywhere and no later cleanup can find it.
        """
        self.estimator = None
        self._cleanup_disk_offload_dir()
        # Drop the references first, let the collector reclaim them, and only
        # then empty the cache: a live tensor cannot be handed back to the
        # driver, and a dead one only becomes reclaimable after a collection.
        gc.collect()
        cleanup_before_run(self.device)

    def _build_estimator(self, offload_mode):
        """Construct a fresh estimator for one attempt.

        ``offload_mode`` is the policy this attempt runs with: the solver's
        configured parameter, or ``"cpu"`` for an out-of-memory retry.

        ``disk_offload_dir`` is resolved from ``scratch_dir`` whenever a
        scratch dir is available, regardless of ``offload_mode``, so the
        directory is recorded even for policies that never write to it. When
        ``scratch_dir`` is None, ``disk_offload_dir`` stays None and
        ``offload_mode='disk'`` is skipped upstream (see ``skip``).
        """
        disk_offload_dir = None
        if self.scratch_dir is not None:
            disk_offload_dir = self._resolve_disk_offload_dir()
        self._disk_offload_dir_used = disk_offload_dir
        return self.estimator_cls(
            n_estimators=self.n_estimators,
            batch_size=self.batch_size,
            memory_budget_mb=self.memory_budget_mb,
            memory_profile=self.memory_profile,
            kv_cache=self.kv_cache,
            offload_mode=offload_mode,
            disk_offload_dir=disk_offload_dir,
            n_jobs=self.n_jobs,
            verbose=True,
            device=self.device,
            use_amp=self.use_amp,
        )

    def set_objective(self, X_train, y_train, X_test, task, n_classes, scratch_dir):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        # Shared scratch dir from the objective; used by _resolve_disk_offload_dir.
        self.scratch_dir = scratch_dir
        # Default; overwritten when an estimator is built.
        self._disk_offload_dir_used = None
        # Estimator is built per attempt in run().
        self.estimator = None
        # The policy the successful attempt ran with, reported in get_result.
        self.offload_mode_used = None

    def _predict(self, X):
        """Run the timed prediction on ``X``.

        Returns ``(y_pred, y_score, y_encoder)``:
        * classifier: ``y_pred`` is ``None`` (derived later, untimed, in the
          objective from ``y_score`` + ``y_encoder``), ``y_score`` is the output
          of a single ``predict_proba`` call, and ``y_encoder`` is the fitted
          label encoder. Only one forward pass is run — ``predict`` would just
          redo ``predict_proba`` + argmax + inverse_transform.
        * regressor: ``y_pred`` is the output of ``predict``, ``y_score`` and
          ``y_encoder`` are ``None``.
        """
        if self.needs_proba:
            y_score = self.estimator.predict_proba(X)
            return None, y_score, self.estimator.y_encoder_
        y_pred = self.estimator.predict(X)
        return y_pred, None, None

    def warm_up(self):
        """Untimed fit + predict on a tiny dummy slice.

        Purpose is to trigger CUDA kernel / cuDNN / FA3 JIT autotuning. ``run``
        builds its own fresh estimator, so this one is discarded.
        """
        import numpy as np
        from sklearn.base import clone

        # Untimed and not benchmarked: keep the estimator quiet.
        est = clone(self._build_estimator(self.offload_mode)).set_params(verbose=False)
        n_feat = self.X_train.shape[1]
        rng = np.random.default_rng(0)
        X_fit = rng.standard_normal((2, n_feat))
        X_pred = rng.standard_normal((2, n_feat))
        if self.task == "classification":
            y_fit = np.zeros(2, dtype=self.y_train.dtype)
        else:
            y_fit = np.zeros(2, dtype=self.y_train.dtype)
        est.fit(X_fit, y_fit)
        if self.needs_proba:
            est.predict_proba(X_pred)
        else:
            est.predict(X_pred)
        del est
        self._cleanup_before_run()

    # --- batch observations ------------------------------------------------

    def _record_nb_batches(self, phase, output):
        """Record the batches processed by each transformer stage in a phase.

        TabICL's ``InferenceManager`` prints one "estimated batch size" line
        per stage it runs, and a tqdm "Processing <stage>: i/n" bar only when
        that stage is split into several batches. The line is therefore always
        there for a stage that ran, with two exceptions, both about ``tf_icl``:

        * when building a ``repr`` cache (see ``forward_with_cache``), which
          bakes ``y_train`` into the row representations instead of running the
          ICL transformer;
        * in hierarchical classification (any class count above the model's
          10-class head), where the ICL head is applied once per tree node with
          ``auto_batch=False`` (see ``_predict_hierarchical``) and the manager
          returns before printing. There is no single batch count to record, so
          the value stays ``None``.

        On CPU there is nothing to parse: the manager returns before the
        verbose line is printed, because auto-batching does not exist there
        (``if self.exe_device.type == "cpu": return self._run_forward(...)``).
        Every stage that runs does so in a single pass, so the stage count is
        1. The row-batch count follows the log alone and stays ``None`` there.

        The low memory profile's row-chunked pass prints its own count in a
        ``tf_col row batches: batch size <chunk>, <count> batches over <rows>
        rows`` line, recorded in ``{phase}_nb_row_batches_tf_col`` from the
        last match in the phase log. A low-profile predict pass served from a
        populated column cache skips the manager's ``tf_col`` pass and prints
        no ``estimated batch size for tf_col:`` line; on a predict pass that
        logs the chunked block's ``estimated batch size for tf_row:`` line the
        absent manager line leaves ``predict_nb_batches_tf_col`` ``None``, and
        the row-batch column carries the count. Any other absent stage line
        raises ``RuntimeError``; the ``tf_icl`` line of a hierarchical predict
        pass is the one other line allowed to be absent, and leaves its slot
        ``None`` as well.
        """
        # With kv_cache=False, fit runs no transformer at all: nothing to parse,
        # every fit count stays None.
        if phase == "fit" and not self.kv_cache:
            return
        # No batching on CPU: record the single pass instead of looking for a
        # log line that TabICL never prints there.
        on_cpu = self.device == "cpu"
        prefix = f"{phase}_nb_batches_"
        not_run = {"tf_icl"} if (phase == "fit" and self.kv_cache == "repr") else set()
        for key in self.observations:
            if not key.startswith(prefix):
                continue
            stage = key.removeprefix(prefix)
            if stage in not_run:
                continue
            if on_cpu:
                self.observations[key] = 1
                continue
            if f"estimated batch size for {stage}:" not in output:
                # Hierarchical classification runs the ICL head once per tree
                # node without auto-batching, so TabICL never prints the line.
                # Leave the observation unset rather than invent a count.
                if stage == "tf_icl" and phase == "predict":
                    continue
                # A cached low-profile predict pass skips the manager's
                # tf_col pass, so no tf_col line is printed; the row-chunked
                # block's tf_row line and the row-batch line below carry the
                # counts instead.
                if (
                    phase == "predict"
                    and stage == "tf_col"
                    and self.memory_profile == "low"
                    and "estimated batch size for tf_row:" in output
                ):
                    continue
                raise RuntimeError(
                    f"No batching log for {stage} during {phase}; cannot record {key}."
                )
            totals = re.findall(rf"Processing {stage}:.*?(\d+)/(\d+) \[", output)
            self.observations[key] = int(totals[-1][1]) if totals else 1
        # The row-chunked low-profile pass reports its own count; the key
        # stays None when the line is absent, as on CPU and for the normal
        # profile.
        row_batch_matches = _ROW_BATCHES_TF_COL_RE.findall(output)
        if row_batch_matches:
            self.observations[f"{phase}_nb_row_batches_tf_col"] = int(
                row_batch_matches[-1][1]
            )

    def _record_offload(self, phase, output):
        """Record the offload placement TabICL resolved for each stage of a phase.

        ``InferenceManager`` weighs a stage's estimated output size against the
        free accelerator, host and disk memory and prints its answer in two
        lines: ``estimated batch size for <stage>: ...`` and, directly below it,
        ``Offload decision: mode=<GPU|CPU|DISK> (reason=...)``. The mode is the
        placement TabICL resolved for that stage; the solver's ``offload_mode``
        parameter is the policy it was asked for.

        The phase log is walked line by line, and each decision is written to
        the column of the stage named by the closest preceding batch-size line,
        as ``{phase}_offload_{stage}``. Stages that resolve differently keep
        their own values, and a stage that logs no decision keeps ``None`` in
        its column; ``kv_cache='repr'`` leaves ``fit_offload_tf_icl`` empty
        that way, and hierarchical classification leaves ``predict_offload_tf_icl``
        empty because the ICL head runs without auto-batching.

        A phase whose log carries no decision line at all leaves its three
        columns ``None`` and emits one ``RuntimeWarning`` naming the phase. A
        mode token outside ``gpu``/``cpu``/``disk`` is recorded as logged and
        emits a ``RuntimeWarning``. A fit with ``kv_cache=False`` runs no
        transformer, returns before parsing and stays silent.
        """
        if phase == "fit" and not self.kv_cache:
            return

        stage = None
        recorded = False
        warned_modes = set()
        for line in output.splitlines():
            batch_size_match = _ESTIMATED_BATCH_SIZE_RE.search(line)
            if batch_size_match is not None:
                stage = batch_size_match.group(1).lower()
                continue

            decision_match = _OFFLOAD_DECISION_RE.search(line)
            if decision_match is None or stage not in _OFFLOAD_STAGES:
                continue

            mode = decision_match.group(1).lower()
            key = f"{phase}_offload_{stage}"
            self.observations[key] = mode
            recorded = True
            if mode not in _KNOWN_OFFLOAD_MODES and mode not in warned_modes:
                warned_modes.add(mode)
                warnings.warn(
                    f"The {phase} log records the offload mode {mode!r} for "
                    f"{stage}, outside gpu/cpu/disk; it is kept as logged in "
                    f"{key}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if not recorded:
            warnings.warn(
                f"No 'Offload decision' line in the {phase} log: every "
                f"{phase}_offload_* column stays empty.",
                RuntimeWarning,
                stacklevel=2,
            )

    # --- timed run --------------------------------------------------------

    def run(self, stop_val):
        # Timed entry point. The cleanup is in a ``finally`` so that a cell
        # that aborts (an OOM, typically) cannot leave its reserve or its
        # fitted estimator charged to the device: benchopt keeps every solver
        # object alive for the whole invocation, so nothing else would release
        # them before the end of the run.
        try:
            self._run(stop_val)
        finally:
            self._cleanup_before_run()

    def _run_attempt(self, offload_mode):
        """Run one complete ``fit`` + ``predict`` attempt under a policy.

        Everything a single attempt needs lives here and nowhere else: the
        estimator built for it, one ``ResourceTracker`` per phase, the captured
        stage logs and their two parsers, and the two phase timings. The result
        is returned rather than written to the solver, so an attempt that
        raises leaves no timing or peak behind — the caller records only the
        attempt that returns (see ``_run``).

        Parameters
        ----------
        offload_mode : str or None
            Offload policy this attempt runs with: the solver's configured
            value, or ``"cpu"`` for the out-of-memory retry.

        Returns
        -------
        dict
            The attempt's predictions, ``fit_time``/``predict_time``, the two
            phase resource dicts, its observations, the ``offload_mode`` it ran
            with, and the disk-offload directory used.
        """
        self.estimator = self._build_estimator(offload_mode)

        # Batches processed and resolved offload placement, per transformer
        # stage and phase. Stages that log nothing keep their None default;
        # both sets are filled from the captured logs below. The row-chunk
        # count of the low-profile tf_col pass has its own keys because its
        # line carries another quantity from the per-stage batch counts.
        self.observations = {
            **{
                f"{phase}_{kind}_{stage}": None
                for phase in ("fit", "predict")
                for kind in ("nb_batches", "offload")
                for stage in _OFFLOAD_STAGES
            },
            **{
                f"{phase}_nb_row_batches_tf_col": None
                for phase in ("fit", "predict")
            },
        }

        # Fit window: tracker covers the fit (incl. kv_cache build) only. The
        # tracker is stopped in a ``finally`` so an attempt that raises (an
        # OOM, typically) cannot leave its sampling thread running.
        tracker_fit = ResourceTracker()
        tracker_fit.start()
        # Capture TabICL's verbose stage logs (tqdm bars go to stderr) to count
        # the batches processed by each transformer stage.
        stdout, stderr = io.StringIO(), io.StringIO()
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.estimator.fit(self.X_train, self.y_train)
        finally:
            t1 = time.perf_counter()
            resources_fit = tracker_fit.stop()
        # One string per phase, shared by both parsers (no re-reading).
        fit_log = stdout.getvalue() + stderr.getvalue()
        self._record_nb_batches("fit", fit_log)
        self._record_offload("fit", fit_log)

        # Predict window: fresh tracker, baseline is the post-fit state so
        # the peak reflects only the incremental predict allocations.
        tracker_predict = ResourceTracker()
        tracker_predict.start()
        stdout, stderr = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                y_pred, y_score, y_encoder = self._predict(self.X_test)
        finally:
            t2 = time.perf_counter()
            resources_predict = tracker_predict.stop()
        predict_log = stdout.getvalue() + stderr.getvalue()
        self._record_nb_batches("predict", predict_log)
        self._record_offload("predict", predict_log)

        return dict(
            offload_mode=offload_mode,
            y_pred=y_pred,
            y_score=y_score,
            y_encoder=y_encoder,
            fit_time=t1 - t0,
            predict_time=t2 - t1,
            resources_fit=resources_fit,
            resources_predict=resources_predict,
            observations=dict(self.observations),
            disk_offload_dir=self._disk_offload_dir_used,
        )

    def _run(self, stop_val):
        # Release whatever the previous repetition left behind (estimator, KV
        # cache, disk-offload dir) and clean the device before the first
        # attempt is measured.
        self._cleanup_before_run()

        try:
            attempt = self._run_attempt(self.offload_mode)
        except RuntimeError as exc:
            # A RuntimeError that is not an out-of-memory failure propagates
            # unchanged.
            if not _is_torch_oom(exc):
                raise
            # Exactly one retry, and only for an OOM on an accelerator: a CPU
            # run has no fallback, and a policy already asking for CPU
            # offloading would repeat an attempt that cannot succeed. A second
            # OOM escapes this handler and fails the cell.
            if self.device == "cpu" or self.offload_mode == "cpu":
                raise
            # Record the failure and fall out of the handler. The exception is
            # left unbound: a name that outlived this block would keep the
            # traceback — and every frame and tensor it holds — alive, which
            # is the memory the retry needs back.
            oom = True
        else:
            oom = False

        # Clean up here, with the ``except`` block left. While the handler was
        # running, the exception's traceback kept the failed attempt's frames
        # alive, so the collector and ``empty_cache`` inside it freed nothing;
        # outside it, the tensors are unreachable and their blocks return to
        # the driver before the retry allocates anything.
        if oom:
            self._cleanup_before_run()
            attempt = self._run_attempt("cpu")

        # Record only the attempt that returned: its timings, its peaks and
        # its observations. The failed attempt's cost is not accounted for.
        self.y_pred = attempt["y_pred"]
        self.y_score = attempt["y_score"]
        self.y_encoder = attempt["y_encoder"]
        self.fit_time = attempt["fit_time"]
        self.predict_time = attempt["predict_time"]
        self.resources_fit = attempt["resources_fit"]
        self.resources_predict = attempt["resources_predict"]
        self.observations = attempt["observations"]
        self.offload_mode_used = attempt["offload_mode"]
        self._disk_offload_dir_used = attempt["disk_offload_dir"]

        # Predict-phase footprint accounting for the resident fit state (e.g.
        # the kv cache, the fitted estimator) that persists into predict: the
        # predict window's baseline is the post-fit state, so its peak is only
        # the *incremental* predict allocations. Adding the fit window's
        # end-of-window usage (the retained fit state) gives the absolute
        # footprint during predict — closer to a real inference workload.
        ram_predict_abs = (
            self.resources_fit["ram_end_mb"] + self.resources_predict["ram_peak_mb"]
        )
        vram_predict_abs = (
            self.resources_fit["vram_end_mb"] + self.resources_predict["vram_peak_mb"]
        )

        # Combined peak (max of the fit and predict windows). The predict
        # contribution is the absolute footprint (resident fit state + predict
        # peak), not the pure incremental peak. This is the headline aggregate
        # the figures plot.
        self.resources = {
            "ram_peak_mb": max(self.resources_fit["ram_peak_mb"], ram_predict_abs),
            "vram_peak_mb": max(self.resources_fit["vram_peak_mb"], vram_predict_abs),
            "ram_peak_predict_mb": ram_predict_abs,
            "vram_peak_predict_mb": vram_predict_abs,
        }

        # Offload files are no longer needed once predict is done; remove the
        # per-run temp dir so the scratch dir doesn't fill up across runs.
        # The path string is preserved in _disk_offload_dir_used for get_result.
        self._cleanup_disk_offload_dir()

    def get_result(self):
        # Resolve GPU info for the device the solver actually used (not just
        # what's available on the host), so a CPU run on a GPU machine records
        # device='cpu', gpu_name=None.
        gpu_name, device = get_gpu_info(self.device)
        return dict(
            y_pred=self.y_pred,
            y_score=self.y_score,
            y_encoder=self.y_encoder,
            fit_time=self.fit_time,
            predict_time=self.predict_time,
            # Combined peak (max of fit & predict windows) — headline aggregate.
            ram_peak_mb=self.resources["ram_peak_mb"],
            vram_peak_mb=self.resources["vram_peak_mb"],
            # Fit-phase peak: incremental peak within the fit window.
            ram_peak_fit_mb=self.resources_fit["ram_peak_mb"],
            vram_peak_fit_mb=self.resources_fit["vram_peak_mb"],
            # Predict-phase peak: absolute footprint during predict — the fit
            # window's retained state (e.g. kv cache) + the predict window's
            # incremental peak. Closer to a real inference workload.
            ram_peak_predict_mb=self.resources["ram_peak_predict_mb"],
            vram_peak_predict_mb=self.resources["vram_peak_predict_mb"],
            disk_offload_dir=self._disk_offload_dir_used,
            device=device,
            gpu_name=gpu_name,
            # The offload policy the successful attempt ran with (``"cpu"``
            # after an out-of-memory retry), a per-run observation. The
            # requested policy is recorded separately as
            # ``p_solver_offload_mode``.
            offload_mode=self.offload_mode_used,
            **self.observations,
        )


# Verified once at import: every grid entry that mirrors a TabICL estimator
# default is checked against both estimator signatures.
_verify_grid_defaults(BaseTabICLSolver.parameters)
