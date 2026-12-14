# tabicl-benchmarks

A catalogue of benchmarks that score [TabICL](https://tabicl.readthedocs.io)
against other models. Each entry lives in its own folder at the root, and that
folder holds everything the entry needs: its setup, its entry point, its
results and its instructions. To add a benchmark, add a folder.

## Entries

### `benchopt/` — walltime and memory across sizes, solver settings and hardware

A [benchopt](https://benchopt.github.io/) benchmark measuring execution
walltime and peak RAM/VRAM of `TabICLClassifier` and `TabICLRegressor` on
simulated classification and regression problems, over a grid of dataset
sizes, ensemble and cache settings, offload modes, and CPU or GPU hardware. It
carries the grids behind the compute-time figures of the TabICL documentation,
the consolidated CSV of the published study, and the scripts that render the
figures.

Setup, run and results: [`benchopt/README.md`](benchopt/README.md).

### `TabBench-bio/` — a third-party benchmark, scored on its published grid

[TabBench-bio](https://tabbench-bio.eu) ranks tabular classifiers and
regressors on a fixed grid of feature caps by sample budgets, using frozen
cross-validation folds and fold-level Elo ratings. This folder holds the model
definition that plugs TabICL into that harness, a launcher that labels each run
with its provenance, and the instructions for setting it up and for reading
its numbers beside the published ones.

Setup, run and comparability: [`TabBench-bio/README.md`](TabBench-bio/README.md).

## Shared configuration

`ruff.toml` and `.pre-commit-config.yaml` apply to the whole tree, so the Python
in every entry folder is linted and formatted the same way.
