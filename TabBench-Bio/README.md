# TabBench-Bio: TabICL on the biological benchmark grid

[TabBench-Bio](https://tabbench-bio.eu) benchmarks machine learning on
biological tables with many features and few samples, such as gene-expression
and methylation data. It fixes the train/test splits, scores models on frozen
cross-validation folds and ranks them with fold-level Elo. The published grid
covers 33 classification and 13 regression datasets at four feature caps and
seven sample budgets.

This folder points at the fork that carries the TabICL entry, with the commands
that install it, run it and read its numbers against the published ones.

## Clone

```bash
git clone --branch model/tabicl git@github.com:fcharras/TabBench-Bio.git
cd TabBench-Bio
```

`model/tabicl` is the branch carrying the work. `main` on the fork tracks
upstream, `not-a-feature/TabBench-Bio`.

## Why the fork exists

Upstream TabBench-Bio 3.0.0 carries no TabICL entry. The fork registers
`TABICL` as a native GPU model: a catalog row covering classification and
regression with no feature cap, and a `tabicl` estimator factory that loads the
package when the model is prepared. The `tabicl` build it measures comes from
the git reference pinned in `environments/tabicl.txt`.

## Install

Run from the fork's root. The core environment runs the merge, leaderboard and
report commands; the `tabicl` profile holds the model itself.

```bash
uv venv --python 3.13
uv pip install --python .venv/bin/python -e .

uv venv .venvs/tabicl --python 3.13
uv pip install --python .venvs/tabicl/bin/python -r environments/tabicl.txt
```

`tabbench-bio MODELKEY` runs the model in its environment profile, so keep the
core `.venv` active when running. Missing profiles and environments stop the
run before fitting.

## Run

```bash
tabbench-bio TABICL              # the reference cell, results/tabicl/
tabbench-bio TABICL --full-grid  # all 28 cells of the grid
```

## Compare with the published numbers

The published database is a GitHub release asset, listed with its SHA-256 in
the [artifact browser](https://tabbench-bio.eu/artifacts.html). Download it and
place `results.sqlite` at the repository root, then merge the model run into it
and build the leaderboard:

```bash
uv run --no-sync tabbench-bio merge results.sqlite results/tabicl/results.sqlite \
    --output results/combined/results.sqlite

git submodule update --init website
uv run --no-sync tabbench-bio leaderboard results/combined/results.sqlite --workers 4
python -m http.server 8000 --directory website
```

`tabbench-bio evaluate --model <file> --baseline latest` fetches that asset
through `release_reference` for a model scored from a Python file: left unset,
`--baseline` takes the release matching the installed version, falling back to
the nearest older release that ships `results.sqlite`; `latest` takes GitHub's
latest release; a version string takes that tag; a path takes a local file.
Every download is checked against the asset's digest.

The merge writes a new database: the inputs stay unchanged, duplicate attempts
are removed, and the leaderboard build reads that database without touching it.
Open `http://localhost:8000/` for the site the build writes into `website/`,
with per-cell plots and CSV tables in the git-ignored `website/local/`.

The per-model report is generated from the merged database:

```bash
uv run --no-sync tabbench-bio report \
    --database results/combined/results.sqlite --model TABICL --workers 4
```

It writes an HTML report per dataset modality and a leaderboard overview under
`results/model-reports/`.

## Reading the numbers

The leaderboard compares models on shared classification folds at the reference
cell `cap_10000_n100`; a run without `--full-grid` covers that cell, so the
model has a comparable row. The website run behind the published results used
one NVIDIA L40S with 48 GB of VRAM, 16 CPU cores and 80 GB of RAM per model, so
cell timings stay comparable only at the same hardware.
