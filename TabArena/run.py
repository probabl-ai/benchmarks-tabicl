"""Run TabICLv2 through TabArena's own benchmark protocol on the lite subset.

The harness carries the work: it builds the experiments, runs them, and scores the
leaderboard against the published entries. This file supplies the model entry, the task
scope and the directories a run writes to, then prints the leaderboard row of that run.

    python run.py                  # the 51 datasets of the lite subset, one task each
    python run.py --dataset NAME   # one dataset of that subset
"""

from __future__ import annotations

import argparse
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: Where a run writes: its results cache and its leaderboard. Git-ignored.
OUTPUTS = HERE / "outputs"

#: Leaderboard columns the comparison prints, in this order. A column the installed
#: harness does not carry is skipped.
PRINTED_COLUMNS = ("elo", "elo+", "elo-", "rank", "winrate", "median_normalized-error")

#: The published entry a run is read against, as a prefix of the leaderboard's method
#: names.
PUBLISHED_ENTRY = "tabiclv2"


def lite_datasets(context) -> list[str]:
    """List the dataset names of the lite subset, as the installed harness has it."""
    return context.task_metadata_collection.subset_tasks(subset="lite").dataset_names()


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


def leaderboard_view(frame):
    """Return the printed columns of one leaderboard, indexed by method name."""
    if "method" in frame.columns:
        frame = frame.set_index("method")
    return frame[[column for column in PRINTED_COLUMNS if column in frame.columns]]


def print_comparison(ours, published, dataset: str | None, n_lite: int) -> None:
    """Print the row of this run, then the published row of the lite pass."""
    print("\nthis run:")
    print(leaderboard_view(ours).to_string())
    if dataset is not None:
        print(
            f"\nA single-dataset run scores one of the {n_lite} lite tasks;"
            " the published rows describe the whole subset."
        )
        return
    print("\npublished TabICLv2 entry of the golden lite leaderboard:")
    print(leaderboard_view(published).to_string())


def main(argv: list[str] | None = None) -> int:
    """Run the lite pass, or one dataset of it, and print its leaderboard row."""
    parser = argparse.ArgumentParser(
        description="Run TabICLv2 through TabArena's lite benchmark protocol.",
    )
    parser.add_argument(
        "--dataset",
        metavar="NAME",
        help="score one lite dataset instead of the whole subset",
    )
    args = parser.parse_args(argv)

    # The model entry sits beside this file and stays importable however it is invoked.
    sys.path.insert(0, str(HERE))

    from models import config_generator
    from tabarena.contexts import TabArenaContext, golden
    from tabarena.legacy.benchmark.experiment import TabArenaV0pt1ExperimentBundle

    context = TabArenaContext()
    datasets = lite_datasets(context)
    if args.dataset is not None and args.dataset not in datasets:
        print(
            f"{args.dataset!r} is not a dataset of the lite subset,"
            f" which holds {len(datasets)}:"
        )
        print("\n".join(f"  {name}" for name in datasets))
        return 2

    scope = args.dataset or "lite"
    run_dir = OUTPUTS / scope
    started = print_build()
    print(
        f"scope {scope}: {1 if args.dataset else len(datasets)} task(s), first split,"
        " TabICLv2 defaults, no HPO"
    )

    experiments = TabArenaV0pt1ExperimentBundle(
        models=[(config_generator(), 0)],
    ).build_experiments()
    context.build_and_run_jobs(
        experiments,
        expname=str(run_dir / "results"),
        subset="lite",
        build_kwargs={"dataset_names": [args.dataset]} if args.dataset else {},
        debug_mode=True,
    )

    ours = context.compare(
        output_dir=run_dir / "leaderboard",
        subset="lite",
        plot=False,
        new_methods_only=True,
    )
    pinned = golden.read_leaderboard(
        golden.GOLDEN_ARENAS["tabarena"].path("leaderboard_lite.csv"),
    )
    methods = pinned["method"].str.lower()
    published = pinned[methods.str.startswith(PUBLISHED_ENTRY)]
    print_comparison(ours, published, args.dataset, len(datasets))
    print_finish(started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
