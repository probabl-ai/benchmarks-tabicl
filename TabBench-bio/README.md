# TabBench-bio

[TabBench-bio](https://tabbench-bio.eu) benchmarks machine learning on biological
tables with many features and few samples. It downloads datasets, fixes the
train/test splits, fits models on those folds and ranks predictions with
fold-level Elo ratings. This folder holds the estimator file that plugs TabICL
into the framework's `evaluate` command, a launcher that labels every run with
its provenance, and the setup and comparability notes needed to read the
numbers beside the published ones.

The framework lives at
[not-a-feature/TabBench-Bio](https://github.com/not-a-feature/TabBench-Bio) and
is installed from PyPI as `tabbench-bio`. This folder uses the framework's
documented third-party route: a Python file defining `create_model(task)` that
returns a cloneable scikit-learn estimator, scored by `tabbench-bio evaluate`.

## The published grid

The published benchmark defines 28 cells: four feature caps (`2000`, `10000`,
`25000`, `full`, where `full` keeps every feature) crossed with seven training-row
budgets (`20`, `50`, `100`, `200`, `500`, `1000`, `full`). A cell name combines
the two, for example `cap_10000_n100` (the reference cell) or `cap_full` (every
feature, the full training split). Each cell runs 5-fold cross-validation on
folds frozen in the released reference database. Classification is scored by
macro-F1 and regression by RMSE, and Elo ratings use Random Forest as the anchor
at 1000.

A published feature cap keeps a seeded random subset of columns, nested across
caps and shared by every model on a split.

## Setup

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
export UV_CACHE_DIR=/shared/uv-cache
export UV_PYTHON_INSTALL_DIR=/shared/uv-python

uv venv --python 3.13 /shared/venvs/tabicl-bench-bio
ln -sfn /shared/venvs/tabicl-bench-bio TabBench-bio/.venv

uv pip install --python /shared/venvs/tabicl-bench-bio/bin/python "tabbench-bio==2.0.0"
uv pip install --python /shared/venvs/tabicl-bench-bio/bin/python \
  torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python /shared/venvs/tabicl-bench-bio/bin/python "tabicl==2.2.1"
```

The environment lives at `/shared/venvs/tabicl-bench-bio`, and
`TabBench-bio/.venv` is a symlink to it. `TabBench-bio/.venv` and
`TabBench-bio/outputs/` are git-ignored. On a machine without `/shared`,
substitute any environment path in the first two commands.

The three pins are the framework (`tabbench-bio==2.0.0`), a CPU build of torch,
and the exact TabICL release (`tabicl==2.2.1`). If the PyTorch CPU index is
unreachable, `uv pip install --python /shared/venvs/tabicl-bench-bio/bin/python
torch` installs a CUDA build from PyPI that still runs on CPU.

## Check the installation

The commands below construct objects and inspect arguments without fitting or
predicting with TabICL.

```sh
TabBench-bio/.venv/bin/tabbench-bio evaluate --help
TabBench-bio/.venv/bin/python TabBench-bio/scripts/check_contract.py
TabBench-bio/scripts/run.sh --first-n-columns 100 --dry-run
```

`check_contract.py` builds both pipelines, clones them, and checks the first-N
slice on a synthetic array with the cap set and unset. The dry run prints the
`evaluate` command, the output path, the model name and the provenance record
for a capped run without writing anything.

## Run

The launcher invokes `tabbench-bio evaluate` with the model file in
`scripts/tabicl_model.py`. `TabICLClassifier` and `TabICLRegressor` are
constructed with no arguments, so every estimator setting stays at the library
default. The pipeline adds a median imputer (the preprocessing from the
framework's documented example) and the optional first-N column cap.

```sh
# Reference cell, classification, uncapped
TabBench-bio/scripts/run.sh

# Another published cell, regression
TabBench-bio/scripts/run.sh --cell cap_2000_n500 --task regression

# First-N column cap on the reference cell
TabBench-bio/scripts/run.sh --first-n-columns 100 --cell cap_10000_n100
```

Options:

| Option | Meaning |
|---|---|
| `--cell CELL` | published cell name, default `cap_10000_n100` |
| `--task TASK` | `classification`, `regression` or `overall`, default `classification` |
| `--first-n-columns N` | keep the leading N columns, a positive integer; default uncapped |
| `--baseline RELEASE` | reference database release or local SQLite path, default `2.1.0` |
| `--threads T` | CPU threads passed to the framework, default `2` |
| `--dataset ID` | restrict the run to one dataset of the cell; repeatable |
| `--dry-run` | print the command, output path and provenance, then exit |

The first run downloads the reference database, a file of about 1.8 GB, into
the framework's cache (`~/.cache/tabbench_bio` by default, or the directory
given by `--cache-dir`), along with any missing datasets. Threads are capped by
`--threads`, which the launcher also forwards to `OMP_NUM_THREADS`.

### The first-N column cap

`--first-n-columns N` keeps the first N columns of the feature matrix by
position, at the head of the pipeline. The launcher passes `N` to the `evaluate`
process through `TABICL_FIRST_N_COLUMNS`; an uncapped run clears that variable
for its `evaluate` process, so a value exported in the shell cannot cap a run
whose command line has no cap flag.

A capped run is labelled in three places: the model name
(`TabICL-<version>-firstN<N>`), the output directory, and the
`run_provenance.txt` file the launcher writes inside the output directory after
the run succeeds. The provenance file records the mode, the cap, the model
name, the cell, the task, the baseline release, the framework version, the
TabICL version, the thread count and the command.

## Output

Each run writes a new directory under `TabBench-bio/outputs/`, named:

```
outputs/tabbench-bio-<framework>-baseline-<release>-tabicl-<version>[-firstN<N>]-<cell>
```

For example:

```
outputs/tabbench-bio-2.0.0-baseline-2.1.0-tabicl-2.2.1-cap_10000_n100
outputs/tabbench-bio-2.0.0-baseline-2.1.0-tabicl-2.2.1-firstN100-cap_10000_n100
```

The framework writes the following files into the directory:

| Path | Contents |
|---|---|
| `report/report.html` | comparison report with Elo ranking, plots and per-dataset results |
| `report/leaderboard.csv` | Elo ranking table |
| `fold_metrics.csv` | our model's per-fold scores and timings |
| `metrics/` | per-fold scores for our model and the reference models |
| `attempts.csv` | passed, failed and skipped fold outcomes with reasons |
| `model.json` | the model file and estimator representation |
| `baseline.json` | the reference database identity (release tag, URL, SHA-256) |
| `config.json` | the cell configuration and dataset list used for the run |
| `split_manifest.json` | the held-out row identities of the frozen folds |
| `run_provenance.txt` | written by the launcher: mode, cap, versions, command |

`tabbench-bio evaluate --report-only --name <name> --output <directory>` rebuilds
a report from the saved fold scores without fitting.

## Comparability with the published numbers

A run of this folder on any of the 28 cells listed above evaluates
`TabICL-2.2.1` on the frozen folds of the release `v2.1.0` reference database,
the database behind the current published grid and leaderboard. Its report
shows the published models of that cell beside our external entry on the same
folds.

- **Framework:** `tabbench-bio==2.0.0` from PyPI. The evaluation code
  (`evaluate.py`, `fold_metrics.py`, `leaderboard.py`, `metrics.py`,
  `seeds.py`, `split_manifest.py`) is identical between tags `v2.0.0` and
  `v2.1.0` of the framework.
- **Reference database:** release `v2.1.0` of `not-a-feature/TabBench-Bio`, the
  latest release carrying `results.sqlite`. The installed package's automatic
  release resolution falls back to `v1.6.0`, because release `v2.0.0` carries no
  `results.sqlite` asset; the launcher pins `--baseline 2.1.0` to select the
  current published grid.
- **TabICL build:** `tabicl==2.2.1`, pinned in the environment.

Two modes of ours stand outside the published grid:

- A `--first-n-columns N` run keeps the leading N columns by position. Published
  cells keep a seeded random column subset, nested across caps and shared per
  split. A capped run measures a different experiment, and its name, directory
  and provenance record carry `firstN<N>`.
- The framework's model roster carries a hidden `TABICL` entry ("TabICL v2",
  `max_features: 2000`, hidden from the published ranking) that runs inside the
  AutoGluon extra with `tabicl>=2.0,<2.1`. Our numbers enter the report as an
  external model named `TabICL-2.2.1`, from a `tabicl==2.2.1` build through the
  third-party `create_model` interface.
