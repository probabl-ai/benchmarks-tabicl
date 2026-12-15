"""Entry point for the TabArena reproduction folder.

Every mode runs from this file so a run's options travel with it:

    python TabArena/run.py provenance [--json] [--write DIR]
    python TabArena/run.py selftest
    python TabArena/run.py stub [--dataset NAME]
        [--variant tabiclv2|tabicl_gpu] [--offline]
    python TabArena/run.py reproduce [--subset lite]
    python TabArena/run.py rerun --tabicl SOURCE [--subset lite]
    python TabArena/run.py compare RUN_ID [RUN_ID ...]

``provenance``, ``selftest`` and ``stub`` are self-contained here. ``reproduce``,
``rerun`` and ``compare`` belong to the reproduction tooling built on this folder:
they need the harness task data and the cached baselines, and the parser only
reserves their names and options.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
HARNESS_DIR = HERE / "harness"
OUTPUTS_DIR = HERE / "outputs"

#: The harness checkout every run resolves against (``autogluon/tabarena`` main).
HARNESS_COMMIT = "b43f4990856110825842ad238f8f0274f456ef21"

#: The single environment this folder installs into; ``REPO_ROOT/.venv`` symlinks to it.
SHARED_VENV = Path("/shared/venvs/tabicl-benchmarks-tabarena")

#: Keys a manifest must carry. ``tabicl_commit`` may be null, and a run refuses to start
#: in that case, so the key is always present.
MANIFEST_KEYS = (
    "tabicl_version",
    "tabicl_commit",
    "tabicl_source",
    "autogluon_version",
    "torch_version",
    "cuda_available",
    "harness_commit",
    "subset",
    "variant",
    "timestamp",
    "host",
)


def _git_stdout(args: list[str], cwd: Path) -> str | None:
    """Return stripped ``git`` output, or None when the command cannot answer."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _package_dir(name: str) -> Path | None:
    """Locate an installed package's directory through the import system."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or spec.origin is None:
        return None
    return Path(spec.origin).resolve().parent


def _git_root(start: Path) -> Path | None:
    """Walk up from ``start`` to the nearest directory holding a ``.git`` entry."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _installed_source(dist_name: str) -> str | None:
    """Read the install source (wheel path, URL or git ref) from ``direct_url.json``."""
    try:
        text = importlib.metadata.distribution(dist_name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not text:
        return None
    data = json.loads(text)
    if "url" in data:
        return data["url"]
    return None


def tabicl_build() -> dict:
    """Identify the installed ``tabicl`` build at commit granularity.

    The version string alone cannot separate two builds of one release, so the
    commit is read with ``git rev-parse`` inside the installed tree. A build
    installed from a wheel carries no git metadata and reports ``commit: None``.
    """
    try:
        version = importlib.metadata.version("tabicl")
    except importlib.metadata.PackageNotFoundError:
        return {
            "version": None,
            "commit": None,
            "source": None,
            "path": None,
            "dirty": None,
        }
    package_dir = _package_dir("tabicl")
    commit = None
    dirty = None
    if package_dir is not None:
        root = _git_root(package_dir)
        if root is not None:
            commit = _git_stdout(["rev-parse", "HEAD"], root)
            status = _git_stdout(["status", "--porcelain"], root)
            dirty = bool(status)
    return {
        "version": version,
        "commit": commit[:12] if commit else None,
        "source": _installed_source("tabicl"),
        "path": str(package_dir) if package_dir is not None else None,
        "dirty": dirty,
    }


def _version_of(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_state() -> tuple[str | None, bool | None]:
    """Return the torch version and whether CUDA is visible."""
    version = _version_of("torch")
    if version is None:
        return None, None
    import torch

    return version, bool(torch.cuda.is_available())


def provenance_record(*, subset: str | None = None, variant: str | None = None) -> dict:
    """Build the manifest record for a run of this folder."""
    build = tabicl_build()
    torch_version, cuda_available = _torch_state()
    harness_commit = (
        _git_stdout(["rev-parse", "HEAD"], HARNESS_DIR)
        if HARNESS_DIR.is_dir()
        else None
    )
    record = {
        "tabicl_version": build["version"],
        "tabicl_commit": build["commit"],
        "tabicl_source": build["source"],
        "tabicl_path": build["path"],
        "tabicl_worktree_dirty": build["dirty"],
        "autogluon_version": _version_of("autogluon.tabular"),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "harness_commit": harness_commit,
        "harness_pin": HARNESS_COMMIT,
        "subset": subset,
        "variant": variant,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
    }
    return record


def run_id_for(variant: str, record: dict) -> str:
    """Name a run directory after the model variant and the tabicl commit it ran on."""
    commit = record["tabicl_commit"]
    if commit is None:
        raise SystemExit(
            "the installed tabicl build carries no git metadata, so the run "
            "cannot be attributed to a commit; reinstall it with "
            "TabArena/setup.sh --tabicl <checkout>",
        )
    return f"{variant}-{commit}"


def mode_provenance(args: argparse.Namespace) -> int:
    """Print the manifest record, optionally writing it to a directory."""
    record = provenance_record(subset=args.subset, variant=args.variant)
    if args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        width = max(len(key) for key in record)
        for key in record:
            print(f"{key:<{width}}  {record[key]}")
    if args.write:
        destination = Path(args.write)
        destination.mkdir(parents=True, exist_ok=True)
        manifest = destination / "manifest.json"
        manifest.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {manifest}")
    return 0


def mode_selftest(args: argparse.Namespace) -> int:
    """Check what a run depends on, without fitting TabICL or touching the network.

    Each check prints one line; the exit code is 0 only when every check passes. The
    check writes nothing to the checkout: the stub is built inside a temporary
    directory, so the command is safe to repeat from any working directory.
    """
    failures: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        status = "ok  " if condition else "FAIL"
        suffix = f": {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")
        if not condition:
            failures.append(name)

    venv_link = REPO_ROOT / ".venv"
    check(".venv is a symlink", venv_link.is_symlink(), str(venv_link))
    if venv_link.is_symlink():
        check(
            ".venv points at the shared environment",
            Path(os.path.realpath(venv_link)) == Path(os.path.realpath(sys.prefix)),
            f"{os.path.realpath(venv_link)} vs interpreter {sys.prefix}",
        )

    try:
        import tabarena.contexts  # noqa: F401
        import tabarena.legacy.end_to_end  # noqa: F401
        import tabarena.models.tabicl.model  # noqa: F401

        check("harness imports resolve", True)
    except Exception as exc:  # noqa: BLE001
        check("harness imports resolve", False, repr(exc))

    harness_commit = (
        _git_stdout(["rev-parse", "HEAD"], HARNESS_DIR)
        if HARNESS_DIR.is_dir()
        else None
    )
    check(
        "harness checkout sits on the pinned commit",
        harness_commit == HARNESS_COMMIT,
        str(harness_commit),
    )

    record = provenance_record()
    try:
        round_tripped = json.loads(json.dumps(record))
        check("provenance record round-trips through JSON", round_tripped == record)
        missing = [key for key in MANIFEST_KEYS if key not in round_tripped]
        check("manifest carries every required key", not missing, ", ".join(missing))
    except Exception as exc:  # noqa: BLE001
        check("provenance record round-trips through JSON", False, repr(exc))

    try:
        from stub_model import TabICLStub

        # An AutoGluon model creates its own directory under the current directory when
        # it is constructed. Building it inside a temporary directory keeps this check
        # from writing into the checkout, wherever it is invoked from.
        previous_dir = Path.cwd()
        with tempfile.TemporaryDirectory() as scratch:
            os.chdir(scratch)
            try:
                stub = TabICLStub()
            finally:
                os.chdir(previous_dir)
        check(
            "stub model constructs",
            stub.ag_name == "TabICLStub"
            and "binary" in TabICLStub.supported_problem_types(),
        )
    except Exception as exc:  # noqa: BLE001
        check("stub model constructs", False, repr(exc))

    try:
        from models import TabICLv2Repro
        from tabarena.models.tabicl.model import TabICLv2Model

        resolves = issubclass(TabICLv2Repro, TabICLv2Model)
        check(
            "TabICLv2Repro resolves against the pinned checkout",
            resolves
            and "harness"
            in str(Path(sys.modules[TabICLv2Model.__module__].__file__).resolve()),
        )
    except Exception as exc:  # noqa: BLE001
        check("TabICLv2Repro resolves against the pinned checkout", False, repr(exc))

    if failures:
        print(f"selftest: {len(failures)} check(s) failed")
        return 1
    print("selftest: all checks passed")
    return 0


def _offline_task(cache_dir: Path):
    """Build the wiring-proof task: a small deterministic classification frame on disk.

    The frame is generated from a fixed seed, so the run is reproducible anywhere. Its
    score exists to show the pipeline produced a number, never to be read as a result.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from tabarena.legacy.benchmark.task import UserTask
    from tabarena.legacy.benchmark.task.user_task import (
        from_sklearn_splits_to_user_task_splits,
    )

    rng = np.random.default_rng(0)
    n_rows, n_classes = 180, 3
    labels = rng.integers(0, n_classes, size=n_rows)
    centres = np.array([[0.0, 1.0], [4.0, 0.0], [0.0, -4.0]])
    features = centres[labels] + rng.normal(scale=0.7, size=(n_rows, 2))
    frame = pd.DataFrame(features, columns=["feature_a", "feature_b"])
    frame["feature_c"] = rng.normal(size=n_rows)
    frame["category"] = pd.Categorical(np.take(["red", "green", "blue"], labels))
    frame["target"] = labels

    n_splits = 3
    splits = from_sklearn_splits_to_user_task_splits(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(
            frame.drop(columns="target"),
            frame["target"],
        ),
        n_splits=n_splits,
    )
    task = UserTask(task_name="wiring-proof", task_cache_path=cache_dir)
    wrapper = task.create_task(
        dataset=frame,
        target_feature="target",
        problem_type="classification",
        splits=splits,
    )
    task.save_task(wrapper)
    return task, wrapper.metadata


def _run_offline(run_dir: Path, experiments: list):
    """Drive the stub through a local task: no downloads, no GPU, no TabICL."""
    from tabarena.contexts import (
        TABARENA_V0PT1_VALIDATION_PROTOCOL,
        AbstractArenaContext,
    )
    from tabarena.legacy.benchmark.task.metadata import TaskMetadataCollection

    task, task_metadata = _offline_task(run_dir / "task_cache")
    collection = TaskMetadataCollection.from_source([task_metadata])
    context = AbstractArenaContext(
        task_metadata=collection,
        methods=[],
        validation_protocol=TABARENA_V0PT1_VALIDATION_PROTOCOL,
    )
    results = context.build_and_run_jobs(
        experiments,
        expname=str(run_dir / "raw"),
        user_tasks=[task],
        new_result_prefix="[stub] ",
        debug_mode=True,
    )
    return context, collection, results


def _run_lite(dataset: str, run_dir: Path, experiments: list):
    """Drive the stub through one dataset of the TabArena-lite subset."""
    from tabarena.contexts import TabArenaContext

    context = TabArenaContext()
    results = context.build_and_run_jobs(
        experiments,
        expname=str(run_dir / "raw"),
        subset="lite",
        build_kwargs={"dataset_names": [dataset]},
        new_result_prefix="[stub] ",
        debug_mode=True,
    )
    return context, context.task_metadata_collection, results


def mode_stub(args: argparse.Namespace) -> int:
    """Run the stub model through the pipeline, end to end, and report the wiring."""
    from stub_model import STUB_LABEL, stub_experiments

    variant = args.variant
    run_id = f"stub-{variant}-offline" if args.offline else f"stub-{variant}"
    run_dir = OUTPUTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # AutoGluon writes its own model directories under the current directory. Running
    # from the run directory keeps every artefact of the proof inside the run's folder.
    os.chdir(run_dir)

    record = provenance_record(
        subset="lite" if not args.offline else "synthetic", variant=variant
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    experiments = stub_experiments()
    if args.offline:
        # The comparison stage ranks at least two methods, and a synthetic task ships no
        # baselines, so a cheap registry model joins the run as the reference entry.
        from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle

        experiments = (
            experiments
            + TabArenaV0pt1ExperimentBundle(
                models=[("RandomForest", 0)]
            ).build_experiments()
        )
        context, collection, results = _run_offline(run_dir, experiments)
    else:
        context, collection, results = _run_lite(args.dataset, run_dir, experiments)

    if not results:
        print(
            "the pipeline produced no results; the wiring proof needs a completed run"
        )
        return 1

    from tabarena.legacy.end_to_end import EndToEnd

    # The raw results.pkl files the runner wrote, turned into results the arena
    # can score. ``from_path_raw`` groups by method directory, so the reference
    # method stays separate. ``backend="native"`` runs the pass in this process:
    # no Ray cluster, no worker processes holding a second copy of the library,
    # which is what keeps the proof cheap.
    end_to_end = EndToEnd.from_path_raw(
        path_raw=run_dir / "raw",
        task_metadata=collection,
        cache=False,
        verbose=False,
        backend="native",
    )

    leaderboard = context.compare(
        output_dir=run_dir / "compare",
        subset=None,
        plot=False,
    )

    print(f"run id: {run_id}")
    print("model=TabICLStub")
    stub_results = (
        end_to_end.method_results_lst[0].get_results(use_model_results=True)
        if end_to_end.method_results_lst
        else None
    )
    if stub_results is not None and len(stub_results):
        for row in stub_results.itertuples(index=False):
            print(
                f"metric_error [{STUB_LABEL}] {row.dataset} "
                f"fold {row.fold} ({row.metric}): {row.metric_error}",
            )
    print(f"leaderboard rows: {0 if leaderboard is None else len(leaderboard)}")
    print(f"artefacts: {run_dir}")
    print("stub scores prove the pipeline runs; they measure nothing")
    print("wiring: OK")
    return 0


def mode_not_wired(name: str):
    """Report that a mode belongs to the reproduction tooling this scaffold feeds."""

    def run(args: argparse.Namespace) -> int:
        print(
            f"mode {name!r} belongs to the reproduction tooling built on this "
            "folder: it needs the harness task data and the cached baselines, "
            "which that tooling supplies",
        )
        return 2

    return run


def build_parser() -> argparse.ArgumentParser:
    """Build the command line: one subcommand per mode."""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description=(
            "Reproduce the published TabArena TabICL entries and re-run them "
            "against a chosen tabicl build."
        ),
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    provenance = sub.add_parser(
        "provenance", help="identify the installed tabicl build and the harness"
    )
    provenance.add_argument(
        "--json", action="store_true", help="print the record as JSON"
    )
    provenance.add_argument("--write", metavar="DIR", help="write DIR/manifest.json")
    provenance.add_argument(
        "--subset", default=None, help="subset the record describes"
    )
    provenance.add_argument(
        "--variant", default=None, help="variant the record describes"
    )
    provenance.set_defaults(func=mode_provenance)

    selftest = sub.add_parser(
        "selftest", help="check the wiring without fitting TabICL"
    )
    selftest.set_defaults(func=mode_selftest)

    stub = sub.add_parser("stub", help="drive the stub model through the pipeline")
    stub.add_argument("--dataset", default=None, help="a TabArena-lite dataset name")
    stub.add_argument(
        "--variant", default="tabiclv2", choices=["tabiclv2", "tabicl_gpu"]
    )
    stub.add_argument(
        "--offline",
        action="store_true",
        help="use the built-in synthetic task instead of a TabArena-lite dataset",
    )
    stub.set_defaults(func=mode_stub)

    reproduce = sub.add_parser(
        "reproduce", help="reproduce the published entry (needs task data)"
    )
    reproduce.add_argument("--subset", default="lite")
    reproduce.set_defaults(func=mode_not_wired("reproduce"))

    rerun = sub.add_parser(
        "rerun", help="re-run the protocol against another tabicl build"
    )
    rerun.add_argument(
        "--tabicl",
        required=True,
        metavar="SOURCE",
        help="wheel path, checkout path or git ref",
    )
    rerun.add_argument("--subset", default="lite")
    rerun.set_defaults(func=mode_not_wired("rerun"))

    compare = sub.add_parser(
        "compare", help="compare runs against the published leaderboard"
    )
    compare.add_argument("runs", nargs="+", metavar="RUN_ID")
    compare.set_defaults(func=mode_not_wired("compare"))

    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve the default dataset for a stub run and dispatch the chosen mode."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "stub" and not args.offline and args.dataset is None:
        args.dataset = smallest_lite_dataset()
    if getattr(args, "mode", None) == "stub":
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return args.func(args)


def smallest_lite_dataset() -> str:
    """Return the lite dataset with the fewest rows.

    The names and sizes come from the golden tables the harness ships.
    """
    import pandas as pd

    golden = (
        HARNESS_DIR
        / "packages"
        / "tabarena"
        / "src"
        / "tabarena"
        / "contexts"
        / "tabarena"
        / "golden"
    )
    datasets = pd.read_csv(golden / "datasets.csv")
    splits = pd.read_csv(golden / "splits.csv")
    lite_datasets = (
        set(splits["dataset"])
        if "dataset" in splits.columns
        else set(datasets["dataset"])
    )
    culled = datasets[datasets["dataset"].isin(lite_datasets)]
    return culled.sort_values("n_rows").iloc[0]["dataset"]


if __name__ == "__main__":
    sys.exit(main())
