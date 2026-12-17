# tabicl-benchmarks

A catalogue of benchmarks that score [TabICL](https://tabicl.readthedocs.io)
against other models. Each entry lives in its own folder at the root, and that
folder holds everything the entry needs: its setup, its entry point, its
results and its instructions. To add a benchmark, add a folder.

## Entries

### `benchopt/` — walltime and memory across sizes, solver settings and hardware

A [benchopt](https://benchopt.github.io/) benchmark measuring execution
walltime and peak RAM/VRAM of `TabICLClassifier` and `TabICLRegressor` on
simulated classification and regression problems. Its
`benchopt/results/results.csv` holds 279 cells: training rows, features and
test rows swept independently, class counts up to 1000, ensemble sizes from 1
to 8, the three cache modes (`False`, `'repr'`, `True`), and CPU or GPU runs,
with the offload policy, batch size and measured hardware recorded alongside
each row. It carries the grids behind the compute-time figures of the TabICL
documentation, the consolidated CSV of the published study, and the scripts
that render the figures.

Setup, run and results: [`benchopt/README.md`](benchopt/README.md).

### `TabBench-Bio/` — a third-party benchmark, scored on its published grid

[TabBench-Bio](https://tabbench-bio.eu) ranks tabular classifiers and
regressors on a fixed grid of feature caps by sample budgets, using frozen
cross-validation folds and fold-level Elo ratings. This folder points at the
fork that adds a TabICL entry to that benchmark: the clone, the branch, and the
install, run and comparison commands.

Setup, run and comparability: [`TabBench-Bio/README.md`](TabBench-Bio/README.md).

### `TabArena/` — TabICLv2 re-run through the harness's own protocol

[TabArena](https://github.com/autogluon/tabarena) is a published benchmark of
tabular models. This folder re-runs `TabICLv2` through the harness's Python API
on the build of `tabicl` installed in the environment, and scores the result
beside every published entry. `run.py` is a thin runner: it supplies
this folder's model entry and the task scope, and the harness generates the
jobs, runs them, and writes the leaderboards and figures. Two scopes cover the
suite: `--subset lite` (51 datasets, one split each, the default) and
`--subset full` (816 tasks over the same 51 datasets). `--dataset NAME` narrows
a pass to one dataset, and the leaderboard is scored over the whole chosen scope
with the tasks the pass did not run filled in from the harness's default method.
The install takes the harness's `tabicl` and `plot` extras: `tabicl` is the
library this folder measures, and `plot` draws the figures a pass writes. A pass
writes its results cache and its leaderboard under the git-ignored
`TabArena/outputs/`.

Setup, scopes and the leaderboard columns: [`TabArena/README.md`](TabArena/README.md).

## Shared configuration

`ruff.toml` and `.pre-commit-config.yaml` apply to the whole tree, so the Python
in every entry folder is linted and formatted the same way.
