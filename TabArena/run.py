"""Run TabICLv2 through TabArena's own benchmark protocol.

The harness carries the work: it builds the experiments, runs them, and scores the
leaderboard against the published entries. This file supplies the model entry, the task
scope and the directories a run writes to, then prints the leaderboard row of this run
beside the published `TabICLv2` one.

    python run.py                  # the lite subset: 51 datasets, one split each
    python run.py --subset full    # the whole suite: 51 datasets, every split
    python run.py --dataset NAME   # one dataset of the chosen subset
"""

from __future__ import annotations

import argparse
import platform
import re
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: Where a run writes: its results cache and its leaderboard. Git-ignored, and created
#: on first use.
OUTPUTS = HERE / "outputs"

#: The task scopes the reader chooses from. `lite` scores one split of every dataset;
#: `full` scores every split. The whole suite takes no subset predicate when the harness
#: builds jobs, and the scoring pass resolves its expressions against the subset
#: predicates, where `full` names an empty list, so the whole suite scores as `None`.
SUBSETS = {
    "lite": {"jobs": "lite", "score": "lite"},
    "full": {"jobs": None, "score": None},
}

#: Leaderboard columns the comparison prints, in this order. A column the installed
#: harness does not carry is skipped.
PRINTED_COLUMNS = (
    "elo",
    "elo+",
    "elo-",
    "rank",
    "winrate",
    "mrr",
    "time_train_s",
    "time_infer_s",
    "time_total_s",
    "time_train_s_per_1K",
    "time_infer_s_per_1K",
    "time_total_s_per_1K",
    "normalized-error",
    "imputed",
)

#: The published entry a run is read against, and this folder's own entry, each as the
#: start of a leaderboard method name (`TABICLV2 (default)`; `TabICLv2Bench (default)`).
PUBLISHED_ENTRY = "tabiclv2"
NEW_ENTRY = "tabiclv2bench"


def subset_datasets(context, subset: str) -> list[str]:
    """List the dataset names of one task scope, as the installed harness has it."""
    jobs = SUBSETS[subset]["jobs"]
    return context.task_metadata_collection.subset_tasks(subset=jobs).dataset_names()


def print_build() -> datetime:
    """Print the installed packages and the run's start time, and return it."""
    print(f"python {platform.python_version()}")
    for package in ("tabarena", "tabicl", "torch"):
        try:
            version: str = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "not installed"
        print(f"{package} {version}")
    started = datetime.now(UTC)
    print(f"started {started.isoformat(timespec='seconds')}")
    return started


def print_finish(started: datetime) -> None:
    """Print the end time of the run and the seconds it took."""
    finished = datetime.now(UTC)
    elapsed = (finished - started).total_seconds()
    print(f"finished {finished.isoformat(timespec='seconds')}, elapsed {elapsed:.0f}s")


def rows_of(frame, entry: str):
    """Return the leaderboard rows of one method entry, by display name.

    A leaderboard row is named after the method it scored, so every row of one method
    family -- the default, tuned and ensemble variants alike -- starts with the family
    name. A row the harness names otherwise is found through `ta_name`, the registered
    method behind it.
    """
    named = frame["method"].str.lower().str.match(rf"{re.escape(entry)}\b")
    if not named.any() and "ta_name" in frame.columns:
        named = frame["ta_name"].fillna("").str.lower().str.startswith(entry)
    return frame[named]


def leaderboard_view(frame):
    """Return the printed columns of one leaderboard, indexed by method name."""
    if "method" in frame.columns:
        frame = frame.set_index("method")
    return frame[[column for column in PRINTED_COLUMNS if column in frame.columns]]


def print_comparison(leaderboard) -> None:
    """Print the row of this run, then the published TabICLv2 row of the same table."""
    print("\nthis run:")
    print(leaderboard_view(rows_of(leaderboard, NEW_ENTRY)).to_string())
    print("\npublished TabICLv2 entry:")
    print(leaderboard_view(rows_of(leaderboard, PUBLISHED_ENTRY)).to_string())


def main(argv: list[str] | None = None) -> int:
    """Run the chosen scope, or one dataset of it, and print its leaderboard row."""
    parser = argparse.ArgumentParser(
        description="Run TabICLv2 through TabArena's benchmark protocol.",
    )
    parser.add_argument(
        "--subset",
        choices=sorted(SUBSETS),
        default="lite",
        help="the task scope: lite (default) scores one split of each dataset,"
        " full scores every split",
    )
    parser.add_argument(
        "--dataset",
        metavar="NAME",
        help="run one dataset of the chosen scope instead of all of it; the leaderboard"
        " is still scored on the whole scope",
    )
    args = parser.parse_args(argv)
    scope = SUBSETS[args.subset]

    # The model entry sits beside this file and stays importable however it is invoked.
    sys.path.insert(0, str(HERE))

    from models import config_generator
    from tabarena.contexts import TabArenaContext
    from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle

    context = TabArenaContext()
    datasets = subset_datasets(context, args.subset)
    if args.dataset is not None and args.dataset not in datasets:
        print(
            f"{args.dataset!r} is not a dataset of the {args.subset} scope,"
            f" which holds {len(datasets)}:"
        )
        print("\n".join(f"  {name}" for name in datasets))
        return 2

    run_name = args.dataset or args.subset
    run_dir = OUTPUTS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    started = print_build()
    print(
        f"scope {run_name}: subset {args.subset}, "
        "TabICLv2 low-memory configuration, no HPO",
    )

    experiments = TabArenaV0pt1ExperimentBundle(
        models=[(config_generator(), 0)],
    ).build_experiments()
    context.build_and_run_jobs(
        experiments,
        expname=str(run_dir / "results"),
        subset=scope["jobs"],
        build_kwargs={"dataset_names": [args.dataset]} if args.dataset else {},
        debug_mode=True,
    )

    # The harness scores this run beside every published entry, so the leaderboard holds
    # the whole field and the figures that rank it. The pass scores on the whole chosen
    # subset: the tasks it did not run are filled in from the harness's default method.
    leaderboard = context.compare(
        output_dir=run_dir / "leaderboard",
        subset=scope["score"],
    )
    print_comparison(leaderboard)
    print_finish(started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
