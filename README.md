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

### `TabArena/` — the published leaderboard, reproduced and re-run

[TabArena](https://github.com/autogluon/tabarena) is a published benchmark of
tabular models, and TabICL appears in it as two registered entries, `TabICLv2`
and `TabICL_GPU`. This folder reproduces those entries on the lite subset (51
tasks) and re-runs the same protocol against a chosen build of `tabicl`, with
every run keyed by commit and carrying a manifest. Three modes cover it:
`reproduce` executes the published protocol on the installed build, `rerun`
does the same after checking that the installed build came from the source you
name, and `compare` prints finished runs side by side beside the published
numbers. A `stub` model drives the pipeline end to end without fitting TabICL.

Setup, modes and attribution: [`TabArena/README.md`](TabArena/README.md).

## Shared configuration

`ruff.toml` and `.pre-commit-config.yaml` apply to the whole tree, so the Python
in every entry folder is linted and formatted the same way.
