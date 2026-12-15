"""Entry point for the TabArena reproduction folder.

Every mode runs from this file so a run's options travel with it:

    python TabArena/run.py provenance [--json] [--write DIR] [--check RUN_ID]
    python TabArena/run.py selftest
    python TabArena/run.py stub [--dataset NAME]
        [--variant tabiclv2|tabicl_gpu] [--offline] [--dry-run]
    python TabArena/run.py reproduce [--subset lite]
        [--variant tabiclv2|tabicl_gpu] [--model tabicl|stub] [--dataset NAME]
        [--dry-run]
    python TabArena/run.py rerun --tabicl SOURCE [--subset lite]
        [--variant tabiclv2|tabicl_gpu] [--model tabicl|stub] [--dataset NAME]
        [--dry-run]
    python TabArena/run.py compare RUN_ID [RUN_ID ...]

``provenance``, ``selftest`` and ``stub`` are self-contained here. ``reproduce`` and
``rerun`` execute the published protocol on the installed ``tabicl`` build and write
their manifest before the first experiment; ``compare`` reads finished runs and the
published reference. ``--model stub`` runs the deterministic stub through the same
protocol path, which is how the wiring is proved on a machine that cannot fit TabICL.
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
from datetime import UTC, datetime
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
    "model",
    "dataset",
    "result_prefix",
    "timestamp",
    "host",
)

#: Fields that identify the build a run executes. A run refuses to start when its
#: manifest and the installed environment disagree on any of them.
BUILD_FIELDS = (
    "tabicl_version",
    "tabicl_commit",
    "tabicl_source",
    "autogluon_version",
    "torch_version",
    "cuda_available",
    "harness_commit",
)

#: Fields that identify what a run computes. A finished run directory is reused only
#: when these agree with the request.
RUN_FIELDS = ("subset", "variant", "model", "dataset")

#: The model ``--model`` values: the published TabICL entry, or the wiring-proof stub.
MODELS = ("tabicl", "stub")

#: Row prefix a run gives its own results, so its rows stay apart from the baselines.
RESULT_PREFIX = {"tabicl": "[repro] ", "stub": "[stub] "}

#: The published leaderboard row each variant is read against.
PUBLISHED_METHOD = {
    "tabiclv2": "TABICLV2 (default)",
    "tabicl_gpu": "TABICL_GPU (default)",
}

GOLDEN_DIR = (
    HARNESS_DIR
    / "packages"
    / "tabarena"
    / "src"
    / "tabarena"
    / "contexts"
    / "tabarena"
    / "golden"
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


def _direct_url(dist_name: str) -> dict:
    """Read a distribution's PEP 610 ``direct_url.json``, or an empty record.

    An install from a directory or a wheel records the ``file://`` URL it came from.
    An install from a git reference records the repository URL and puts the commit in
    ``vcs_info``; nothing is copied into ``site-packages`` to hold that commit.
    """
    try:
        text = importlib.metadata.distribution(dist_name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return {}
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _installed_source(dist_name: str) -> str | None:
    """Return the URL a distribution was installed from."""
    url = _direct_url(dist_name).get("url")
    return url if isinstance(url, str) else None


def _installed_vcs_commit(dist_name: str) -> str | None:
    """Return the commit a git-reference install records, or None."""
    vcs_info = _direct_url(dist_name).get("vcs_info")
    if not isinstance(vcs_info, dict):
        return None
    commit = vcs_info.get("commit_id")
    return commit if isinstance(commit, str) and commit else None


def tabicl_build() -> dict:
    """Identify the installed ``tabicl`` build at commit granularity.

    The version string alone cannot separate two builds of one release, so the commit
    comes from whichever git metadata the install carries: ``vcs_info.commit_id`` when
    the build came from a git reference, and ``git rev-parse`` inside the tree when it
    came from a checkout. A wheel carries neither and reports ``commit: None``, which
    stops a run before its first experiment.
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
    commit = _installed_vcs_commit("tabicl")
    dirty = None
    if package_dir is not None:
        root = _git_root(package_dir)
        if root is not None:
            if commit is None:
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


def provenance_record(
    *,
    subset: str | None = None,
    variant: str | None = None,
    model: str | None = None,
    dataset: str | None = None,
) -> dict:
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
        "model": model,
        "dataset": dataset,
        "result_prefix": RESULT_PREFIX.get(model) if model else None,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
    }
    return record


def run_id_for(variant: str, record: dict, model: str = "tabicl") -> str:
    """Name a run directory after the model, the variant and the tabicl commit.

    A protocol run is ``<variant>-<tabicl_commit12>``; a wiring-proof run of the stub
    keeps the ``stub-`` prefix of the standalone stub mode so it can never be read as
    a protocol result. Two builds of the same version number land in different
    directories because the commit differs.
    """
    commit = record["tabicl_commit"]
    if commit is None:
        raise SystemExit(
            "the installed tabicl build carries no git metadata, so the run "
            "cannot be attributed to a commit; reinstall it with "
            "TabArena/setup.sh --tabicl <checkout>",
        )
    prefix = "stub-" if model == "stub" else ""
    return f"{prefix}{variant}-{commit}"


def source_url(source: str) -> str:
    """Normalise an install source to the URL form ``direct_url.json`` records.

    A directory resolves to the ``file://`` URL a local install records. A git
    reference such as ``git+https://host/repo@<ref>`` reduces to its repository URL,
    because the record holds the repository and keeps the reference in ``vcs_info``.
    """
    if source.startswith("git+"):
        repository, _, ref = source[4:].rpartition("@")
        if repository and ref and "/" not in ref:
            return repository
        return source[4:]
    path = Path(source)
    if path.exists():
        return "file://" + str(path.resolve())
    return source


def _git_ref(source: str) -> str | None:
    """Return the revision of a ``git+<url>@<ref>`` source, or None."""
    if not source.startswith("git+"):
        return None
    _, _, ref = source[4:].rpartition("@")
    if ref and "/" not in ref:
        return ref
    return None


def _is_commit_prefix(text: str) -> bool:
    """Return True when ``text`` reads as a full or abbreviated commit id."""
    return 7 <= len(text) <= 40 and all(
        char in "0123456789abcdef" for char in text.lower()
    )


def _url_key(url: str) -> str:
    """Reduce a URL to the form that ignores a trailing slash or ``.git`` suffix."""
    key = url.rstrip("/")
    if key.endswith(".git"):
        key = key[: -len(".git")]
    return key


def source_mismatch(source: str, record: dict) -> str | None:
    """Explain how the installed build differs from ``source``, or return None.

    The recorded source is the repository or directory URL alone, so it is compared
    with a trailing ``.git`` ignored. A reference that reads as a commit id is checked
    against the installed commit too, which is what separates two builds installed
    from one repository URL.
    """
    installed = record["tabicl_source"] or ""
    expected = source_url(source)
    if _url_key(installed) != _url_key(expected):
        return f"the installed tabicl build came from {installed}, not from {expected}"
    ref = _git_ref(source)
    commit = record["tabicl_commit"] or ""
    if ref and _is_commit_prefix(ref) and ref[: len(commit)] != commit[: len(ref)]:
        return (
            f"the installed tabicl build is at commit {record['tabicl_commit']}, "
            f"not at {ref}"
        )
    return None


def _read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def check_build(run_dir: Path, record: dict, *, starting_run: bool = False) -> bool:
    """Compare a run's manifest with the installed build, field by field.

    Prints one line per disagreement and returns False when any field differs, so a
    caller can stop before touching the run directory. The check exists because a run
    directory is keyed by a 12-character commit: without it, a manifest left behind by
    an earlier build, or restored beside a new one, would silently claim provenance it
    does not have.

    ``starting_run`` says which question the caller asks. A run asks whether it may
    start, and its failure line says the run was not started. ``provenance --check``
    asks the same of a run that already finished, so its failure line stops at the
    disagreement.
    """
    manifest_path = run_dir / "manifest.json"
    try:
        manifest = _read_manifest(run_dir)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"provenance check: cannot read {manifest_path}: {exc}")
        return False
    differences = [f for f in BUILD_FIELDS if manifest.get(f) != record.get(f)]
    print(f"provenance check: {manifest_path}")
    if differences:
        for field in differences:
            print(
                f"  {field}: manifest={manifest.get(field)!r} "
                f"installed={record.get(field)!r}"
            )
        verdict = (
            "provenance check: FAILED - the manifest does not describe the "
            "installed build"
        )
        print(f"{verdict}; the run was not started" if starting_run else verdict)
        return False
    print(
        "provenance check: OK - the manifest matches the installed tabicl "
        f"{record['tabicl_version']} build at {record['tabicl_commit']}"
    )
    return True


def check_run_identity(run_dir: Path, record: dict) -> bool:
    """Check that an existing run directory was made by the same kind of run."""
    manifest = _read_manifest(run_dir)
    differences = [f for f in RUN_FIELDS if manifest.get(f) != record.get(f)]
    if not differences:
        return True
    for field in differences:
        print(
            f"  {field}: run directory={manifest.get(field)!r} "
            f"requested={record.get(field)!r}"
        )
    print(
        "the run directory exists and holds a different subset, variant, model or "
        "dataset; choose another run or remove it"
    )
    return False


def start_run(run_dir: Path, record: dict) -> bool:
    """Write the manifest before the first experiment, or verify an existing one."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        if not check_build(run_dir, record, starting_run=True):
            return False
        if not check_run_identity(run_dir, record):
            return False
        print(f"reusing {run_dir}; its manifest matches the installed build")
        return True
    manifest_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"manifest: {manifest_path} (written before the first experiment)")
    return True


def mode_provenance(args: argparse.Namespace) -> int:
    """Print the manifest record, write it to a directory, or check a run's manifest."""
    if args.check:
        run_dir = OUTPUTS_DIR / args.check
        if not (run_dir / "manifest.json").exists():
            print(f"no manifest at {run_dir / 'manifest.json'}")
            return 1
        manifest = _read_manifest(run_dir)
        record = provenance_record(
            subset=manifest.get("subset"),
            variant=manifest.get("variant"),
            model=manifest.get("model"),
            dataset=manifest.get("dataset"),
        )
        return 0 if check_build(run_dir, record) else 1

    record = provenance_record(
        subset=args.subset,
        variant=args.variant,
        model=args.model,
        dataset=args.dataset,
    )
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

    experiments = stub_experiments()
    if args.dry_run:
        record = provenance_record(
            subset="synthetic" if args.offline else "lite",
            variant=variant,
            model="stub",
            dataset=None if args.offline else args.dataset,
        )
        print(f"planned run id: {run_id}")
        print("model: TabICLStub (wiring proof only)")
        print(
            f"tabicl: {record['tabicl_version']} at {record['tabicl_commit']} "
            f"({record['tabicl_source']})"
        )
        print(f"subset: {record['subset']}")
        print(f"dataset: {record['dataset'] or 'synthetic task built in memory'}")
        print(f"experiments: {len(experiments)}")
        print("nothing executed (--dry-run)")
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)

    # AutoGluon writes its own model directories under the current directory. Running
    # from the run directory keeps every artefact of the proof inside the run's folder.
    os.chdir(run_dir)

    record = provenance_record(
        subset="lite" if not args.offline else "synthetic",
        variant=variant,
        model="stub",
        dataset=args.dataset if not args.offline else None,
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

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
    # method stays separate. ``backend="native"`` runs the pass in this process with
    # one copy of the library loaded, which keeps the proof cheap.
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


def lite_datasets() -> list[str]:
    """Return the datasets of the TabArena-lite subset, from the golden tables."""
    import pandas as pd

    return list(pd.read_csv(GOLDEN_DIR / "datasets.csv")["dataset"])


def smallest_lite_dataset() -> str:
    """Return the lite dataset with the fewest rows.

    The names and sizes come from the golden tables the harness ships.
    """
    import pandas as pd

    datasets = pd.read_csv(GOLDEN_DIR / "datasets.csv")
    return datasets.sort_values("n_rows").iloc[0]["dataset"]


def _protocol_experiments(model: str, variant: str) -> tuple[list, str]:
    """Return the experiments a protocol run executes and the prefix its rows carry."""
    if model == "stub":
        from stub_model import stub_experiments

        return stub_experiments(), RESULT_PREFIX["stub"]
    from models import repro_experiments

    return repro_experiments(variant), RESULT_PREFIX["tabicl"]


def _model_label(model: str, variant: str) -> str:
    """Return the name a run reports for the model it drives."""
    if model == "stub":
        return "TabICLStub (wiring proof only)"
    from models import variant_model_cls

    return variant_model_cls(variant).ag_name


def _print_plan(
    run_id: str, record: dict, model: str, variant: str, experiments: list
) -> None:
    """Print what a protocol run would do, without building a context or fitting."""
    datasets = [record["dataset"]] if record["dataset"] else lite_datasets()
    print(f"planned run id: {run_id}")
    print(f"model: {_model_label(model, variant)}")
    print(
        f"tabicl: {record['tabicl_version']} at {record['tabicl_commit']} "
        f"({record['tabicl_source']})"
    )
    print(f"subset: {record['subset']} ({len(datasets)} dataset(s))")
    print(f"datasets: {', '.join(datasets)}")
    print(f"experiments: {len(experiments)}")
    print("nothing executed (--dry-run)")


def _run_protocol(
    run_dir: Path,
    experiments: list,
    subset: str,
    dataset: str | None,
    prefix: str,
):
    """Build the jobs for the lite subset and run them in this process."""
    from tabarena.contexts import TabArenaContext

    context = TabArenaContext()
    build_kwargs = {"dataset_names": [dataset]} if dataset else None
    results = context.build_and_run_jobs(
        experiments,
        expname=str(run_dir / "raw"),
        subset=subset,
        build_kwargs=build_kwargs,
        new_result_prefix=prefix,
        debug_mode=True,
    )
    return context, context.task_metadata_collection, results


def _score_protocol_run(
    run_dir: Path, context, prefix: str, compare_subset: str | None
) -> list[str]:
    """Score the registered results against the baselines and keep the run's rows.

    The leaderboard the harness writes stays inside the run directory, beside the
    manifest that names the build. ``run_results.csv`` is the run's own rows, which is
    what ``compare`` reads afterwards; keeping it small and explicit means two runs are
    read side by side without re-scoring anything.
    """
    import pandas as pd

    context.compare(output_dir=run_dir / "compare", subset=compare_subset, plot=False)
    per_split = pd.read_csv(run_dir / "compare" / "results_per_split.csv")
    own = per_split[per_split["method"].astype(str).str.startswith(prefix)]
    own.to_csv(run_dir / "run_results.csv", index=False)
    return [
        f"{row.dataset} fold {row.fold} ({row.metric}): {row.metric_error}"
        for row in own.itertuples(index=False)
    ]


def _protocol_mode(args: argparse.Namespace, source: str | None = None) -> int:
    """Run the published protocol on the installed build: the shared reproduce path."""
    dataset = args.dataset
    if args.model == "stub" and dataset is None:
        dataset = smallest_lite_dataset()
    record = provenance_record(
        subset=args.subset,
        variant=args.variant,
        model=args.model,
        dataset=dataset,
    )

    if source is not None:
        problem = source_mismatch(source, record)
        if problem is not None:
            print(problem)
            print(f"install it first: ./TabArena/setup.sh --tabicl {source}")
            return 1

    run_id = run_id_for(args.variant, record, model=args.model)
    run_dir = OUTPUTS_DIR / run_id
    experiments, prefix = _protocol_experiments(args.model, args.variant)

    if args.dry_run:
        _print_plan(run_id, record, args.model, args.variant, experiments)
        return 0

    if not start_run(run_dir, record):
        return 1

    # AutoGluon writes its model directories under the current directory, so the run
    # executes from its own folder and every artefact stays inside it.
    os.chdir(run_dir)
    context, collection, results = _run_protocol(
        run_dir, experiments, args.subset, dataset, prefix
    )
    if not results:
        print("the pipeline produced no results; the run did not complete")
        return 1

    compare_subset = None if dataset else args.subset
    rows = _score_protocol_run(run_dir, context, prefix, compare_subset)

    print(f"run id: {run_id}")
    print(f"model: {_model_label(args.model, args.variant)}")
    print(
        f"tabicl: {record['tabicl_version']} at {record['tabicl_commit']} "
        f"({record['tabicl_source']})"
    )
    print(f"subset: {args.subset}, dataset: {dataset or 'all'}")
    print(f"manifest: {run_dir / 'manifest.json'}")
    for row in rows:
        print(f"metric_error: {row}")
    if args.model == "stub":
        print("stub scores prove the pipeline runs; they measure nothing")
    print(f"results: {run_dir / 'run_results.csv'}")
    print(f"leaderboard: {run_dir / 'compare'}")
    return 0


def mode_reproduce(args: argparse.Namespace) -> int:
    """Reproduce the published entry on the build that is installed right now."""
    return _protocol_mode(args)


def mode_rerun(args: argparse.Namespace) -> int:
    """Run the same protocol on a build that ``setup.sh`` installed from ``--tabicl``.

    The install itself belongs to ``setup.sh``, which is the one path that replaces
    ``tabicl``; this mode verifies that the installed build came from the named source
    and stops otherwise, so a run never silently measures a different build.
    """
    return _protocol_mode(args, source=args.tabicl)


def _published_aggregates(variants: list[str]) -> None:
    """Print the published lite leaderboard rows the runs are read against."""
    import pandas as pd

    golden = pd.read_csv(GOLDEN_DIR / "leaderboard_lite.csv")
    print("published lite aggregates (contexts/tabarena/golden/leaderboard_lite.csv):")
    for variant in variants:
        method = PUBLISHED_METHOD.get(variant)
        if method is None:
            continue
        row = golden[golden["method"] == method]
        if row.empty:
            print(f"  {method}: no row in the golden leaderboard")
            continue
        row = row.iloc[0]
        print(
            f"  {method}: elo {row['elo']:g}  rank {row['rank']:.2f}  "
            f"median_metric_error {row['median_metric_error']:.4f}  "
            f"suite {row['ta_suite']}  method {row['ta_name']}"
        )


def _published_per_task(run_dir: Path, variant: str):
    """Return the published per-task metric of one variant, scored by the harness."""
    import pandas as pd

    path = run_dir / "compare" / "results_per_split.csv"
    method = PUBLISHED_METHOD.get(variant)
    if not path.exists() or method is None:
        return None
    per_split = pd.read_csv(path)
    rows = per_split[per_split["method"] == method]
    if rows.empty:
        return None
    return rows.set_index(["dataset", "fold"])["metric_error"].rename(method)


def mode_compare(args: argparse.Namespace) -> int:
    """Read finished runs side by side and against the published reference."""
    import pandas as pd

    runs = []
    for run_id in args.runs:
        run_dir = OUTPUTS_DIR / run_id
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"no manifest at {manifest_path}; {run_id} is not a finished run")
            return 1
        results_path = run_dir / "run_results.csv"
        if not results_path.exists():
            print(
                f"{run_id} has no run_results.csv; run it again so the compare step "
                "has the run's own rows"
            )
            return 1
        runs.append(
            (run_id, _read_manifest(run_dir), run_dir, pd.read_csv(results_path))
        )

    print("runs compared:")
    for run_id, manifest, _, _ in runs:
        model = _model_label(manifest.get("model") or "tabicl", manifest.get("variant"))
        print(
            f"  {run_id}: model={model}  "
            f"tabicl {manifest['tabicl_version']} @ {manifest['tabicl_commit']}  "
            f"subset={manifest['subset']}  dataset={manifest['dataset'] or 'all'}"
        )

    table = None
    for run_id, _, _, frame in runs:
        series = frame.set_index(["dataset", "fold"])["metric_error"].rename(run_id)
        table = series.to_frame() if table is None else table.join(series, how="outer")

    variants: list[str] = []
    for _, manifest, run_dir, _ in runs:
        variant = manifest.get("variant")
        if variant and variant not in variants:
            variants.append(variant)
        published = _published_per_task(run_dir, variant)
        if published is not None and published.name not in table.columns:
            table = table.join(published, how="outer")

    if len(runs) == 2:
        first, second = runs[0][0], runs[1][0]
        table["delta"] = table[first] - table[second]

    print("\nper task (metric error, lower is better):")
    print(table.to_string())

    print()
    _published_aggregates(variants)

    stub_runs = [r[1] for r in runs if r[1].get("model") == "stub"]
    if stub_runs:
        print(
            "\nstub wiring proof: these rows come from a deterministic class-mean "
            "model and measure nothing. The published columns are TabArena's numbers, "
            "not the stub's."
        )
    print(
        "\nnot comparable:"
        "\n  - absolute elo and rank across hardware: the published run used an H200 "
        "with 140 GB of VRAM, and TabICL's automatic offload changes behaviour below "
        "that"
        "\n  - anything on the full suite: this folder runs the lite subset"
        "\n  - TabICL_GPU against TabICLv2: separate entries, separate frozen "
        "configurations, separate published suites"
        "\n  - any number printed by a stub run: the stub is a deterministic "
        "class-mean model"
        "\n  - any number produced on a laptop: the real runs belong on a GPU machine"
    )
    return 0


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
        "--check",
        metavar="RUN_ID",
        help="check a run's manifest against the installed build",
    )
    provenance.add_argument(
        "--subset", default=None, help="subset the record describes"
    )
    provenance.add_argument(
        "--variant", default=None, help="variant the record describes"
    )
    provenance.add_argument("--model", default=None, choices=list(MODELS))
    provenance.add_argument("--dataset", default=None)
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
        help="run the built-in synthetic task and ignore the dataset",
    )
    stub.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned run without executing an experiment",
    )
    stub.set_defaults(func=mode_stub)

    def add_protocol_options(command: argparse.ArgumentParser) -> None:
        command.add_argument("--subset", default="lite")
        command.add_argument(
            "--variant", default="tabiclv2", choices=["tabiclv2", "tabicl_gpu"]
        )
        command.add_argument(
            "--model",
            default="tabicl",
            choices=list(MODELS),
            help="the published entry, or the stub for a wiring proof",
        )
        command.add_argument(
            "--dataset",
            default=None,
            help="one lite dataset; the default runs the whole subset",
        )
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="print the planned run without executing an experiment",
        )

    reproduce = sub.add_parser(
        "reproduce", help="reproduce the published entry on the installed build"
    )
    add_protocol_options(reproduce)
    reproduce.set_defaults(func=mode_reproduce)

    rerun = sub.add_parser(
        "rerun", help="re-run the protocol against another tabicl build"
    )
    rerun.add_argument(
        "--tabicl",
        required=True,
        metavar="SOURCE",
        help=(
            "the source setup.sh installed tabicl from: a checkout path, a wheel, "
            "or a git reference such as git+https://github.com/soda-inria/tabicl@<ref>"
        ),
    )
    add_protocol_options(rerun)
    rerun.set_defaults(func=mode_rerun)

    compare = sub.add_parser(
        "compare", help="compare runs against the published leaderboard"
    )
    compare.add_argument("runs", nargs="+", metavar="RUN_ID")
    compare.set_defaults(func=mode_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve the default dataset for a stub run and dispatch the chosen mode."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "stub" and not args.offline and args.dataset is None:
        args.dataset = smallest_lite_dataset()
    if args.mode == "stub":
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
