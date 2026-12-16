# benchopt: TabICL walltime and memory

Benchopt benchmark measuring **execution walltime and memory footprint** of
[TabICL](https://tabicl.readthedocs.io) classifiers and regressors across
**dataset sizes and hardware**.

This directory is the benchopt entry of the repository's benchmark catalogue.
[benchopt](https://benchopt.github.io/) takes the benchmark directory as its
argument, so the commands below run from the repository root and name
`benchopt/`. Each command names the files it reads and writes relative to the
repository root.

Benchopt takes the benchmark's name from the `url` declared in `objective.py`,
so every run records `benchmark_name = tabicl-benchmarks`. The rest of the
recorded provenance does not depend on where the benchmark directory sits.

It records, per `(dataset, solver, parameters, repetition)` cell:

| What | Where it comes from |
| --- | --- |
| Solver walltime (`time`) | benchopt, built-in |
| `fit_time`, `predict_time` | this benchmark (split inside `Solver.run`) |
| Peak **RAM** (`ram_peak_mb`) | this benchmark (psutil sampling) |
| Peak **VRAM** (`vram_peak_mb`) | this benchmark (`torch.cuda.max_memory_allocated`) |
| Accuracy / log-loss, RMSE / R2 | this benchmark (sklearn) |
| Run label (`p_objective_objective_label`) | benchopt, from the required `objective_label` parameter |
| `torch` / `tabicl` versions | this benchmark (`objective_torch_version`, `objective_tabicl_version`) |
| CPU model, core count, system RAM, CUDA version, run date | benchopt provenance (automatic) |
| GPU name + selected device | this benchmark (`objective_gpu_name`, `objective_device`) |

> **`objective_label` is required.** Every run must describe *why* it is
> performed via the `objective_label` objective parameter, e.g.
> `-o "TabICL inference[objective_label='baseline CPU vs GPU']"`. Leaving it
> unset raises a `ValueError`. The label is recorded as
> `p_objective_objective_label` in the output parquet.

> TabICL does not *train*: `fit` stores/prepares data, learning happens in
> `predict` via in-context learning. Both are timed inside `run`; `fit_time`
> and `predict_time` are reported separately on top of benchopt's `time`.

## Structure

Files in this directory:

```
objective.py              # what is scored: timings, RAM/VRAM, accuracy/RMSE
datasets/simulated.py      # synthetic classification/regression grids
solvers/tabicl_classifier.py
solvers/tabicl_regressor.py
benchmark_utils/           # RAM/VRAM tracker, metrics, GPU info (shipped)
run.sh                     # the compute-time study (core and extended grids)
config_run.yml             # commented selector template for a run
test_config.py
tests/test_offload_observation.py  # the offload-observation columns
display/gallery_figures.py # Plotly figures for the sphinx gallery
consolidate_result_csv.py  # parquet → CSV consolidation + Google Sheets sync
results/results.csv        # consolidated CSV of the published compute-time study
```

## Install

```bash
# Into the current env (needs torch; on a GPU machine use a CUDA torch build):
benchopt install benchopt/

# Or into an isolated conda env pinned to python 3.12 (recommended on shared
# GPU boxes):
benchopt install benchopt/ -e
benchopt run benchopt/ -e
```

Download the TabICL checkpoint once (it is cached afterwards):

```bash
benchopt prepare benchopt/     # runs Dataset.prepare (no-op for Simulated)
```

## Run

```bash
# Smoke test (one dataset, one solver config, one repetition):
benchopt run benchopt/ -d Simulated -s "TabICL-Classifier[device=cpu]" -n 1 \
    -o "TabICL inference[objective_label='smoke test']"

# Restrict to one size and force CPU to compare hardware on the same machine:
benchopt run benchopt/ \
    -d "Simulated[n_train_samples=5000,n_features=50,task=classification]" \
    -s "TabICL-Classifier[device=cpu]" \
    -o "TabICL inference[objective_label='baseline CPU vs GPU']"
```

`benchopt/config_run.yml` carries the scaling and size-ladder selectors as
comments; uncomment the grids to run and pass the file with `--config`:

```bash
benchopt run benchopt/ --config benchopt/config_run.yml \
    -o "TabICL inference[objective_label='size ladder']"
```

A run that selects no dataset and no solver expands both full default grids.
The dataset grid is 768 instances and the solver grid 48 configurations, so a
real run names the slices it wants.

### Comparing hardware

Each run is self-contained: the result parquet carries its own provenance
(CPU model, cores, RAM, CUDA version, GPU name). To aggregate runs from
several machines:

```bash
# All parquets collect in benchopt/outputs/, then:
benchopt merge --keep all benchopt/   # keep every machine's rows
benchopt plot benchopt/               # regenerate the dashboard
```

Use `--keep all` (not the default `last`) so identical configs run on
different machines are not collapsed.

### `benchopt/run.sh` — the compute-time study

`benchopt/run.sh` runs the study whose consolidated output is
`benchopt/results/results.csv` and whose figures are
`benchopt/display/gallery_figures.py`. It changes into the benchmark directory
itself, so it runs from the repository root or from anywhere else. It takes a
single flag:

```bash
./benchopt/run.sh          # core study, ~3 h on a single L4
./benchopt/run.sh --full   # core study plus the extended database, ~6 h
```

The core study is four slices: GPU scaling (training rows, features and test
size, each swept over five log-spaced points while the other two stay fixed),
GPU memory (`available_memory` budgets from the real device down to 450 MB),
CPU scaling on the same axes, and a small-workload slice that repeats the
scaling axes on both devices inside the 0.4-5.5 s band. The core scaling
slices sweep the three cache modes (`kv_cache=False`, `'repr'`, `True`).

The extended set adds nine-point versions of the scaling slices (the five core
points plus four geometric midpoints), class counts up to 1000, the regression
grids, a 2×2×2 factorial, memory sweeps at a small and a large workload, and
`n_estimators` as its own axis. Estimator settings otherwise stay at the
library defaults: eight estimators, `offload_mode='auto'`, automatic mixed
precision, and the physical-core thread count.

Each invocation writes one parquet to `benchopt/outputs/`, named after its
slice. Consolidate the study into the committed CSV:

```bash
# core study
python benchopt/consolidate_result_csv.py \
    benchopt/outputs/compute_time_*.parquet > benchopt/results/results.csv

# core study and extended database
python benchopt/consolidate_result_csv.py \
    benchopt/outputs/compute_time_*.parquet \
    benchopt/outputs/extra_gpu_*.parquet > benchopt/results/results.csv
```

The script also syncs a sheet to Google Sheets (`--sync-to-gspread`). The
script's header documents the measured memory floors and the reason each grid
has the shape it has; `./benchopt/run.sh --help` prints it.

### `display/gallery_figures.py` — gallery figures

Builds the three Plotly figures (KV cache timing, KV cache VRAM, offload
comparison) from a consolidated `results.csv`. The script imports its sibling
`consolidate_result_csv` from this directory, so `PYTHONPATH=benchopt` puts
that directory on the import path:

```bash
PYTHONPATH=benchopt python benchopt/display/gallery_figures.py \
    --csv benchopt/results/results.csv \
    --out benchopt/display/gallery_figures
# -> benchopt/display/gallery_figures/fig{1,2,3}_*.html
```

Every figure is rendered once per colour theme (`theme="light"` / `"dark"`),
because Plotly bakes its colours into the SVG and the documentation page is
readable in both themes.

The standalone HTML follows `--theme {light,dark,both}` (default `light`;
`both` writes `<name>.html` and `<name>_dark.html`, handy for eyeballing the
dark palette in a browser). The gallery-embed mode always writes both themes
and both layouts:

```bash
PYTHONPATH=benchopt python benchopt/display/gallery_figures.py \
    --csv benchopt/results/results.csv \
    --out benchopt/display/gallery_figures \
    --gallery-html
# -> benchopt/display/gallery_figures/embed/fig{1,2,3}_*.html
```

Each embed file holds four pre-rendered variants wrapped in
`.plotly-{desktop,mobile}` and `.plotly-light` / `.plotly-dark` divs, from
which the TabICL docs CSS displays exactly one (viewport width and
`html[data-theme]`). Copy them into the TabICL repository as
`docs/_static/compute_tradeoffs/fig{1,2,3}.html`; the sphinx-gallery page
inlines them with `.. raw:: html :file:`. See the script's `--help` for the
comparison (`--compare-csv`) mode.

## Results

Results land in `benchopt/outputs/` as `benchopt_run_<timestamp>.parquet`
plus an HTML dashboard. The consolidated CSV of the published compute-time
study is `benchopt/results/results.csv`. Inspect a run in Python:

```python
from benchopt.results import read_results

df = read_results("benchopt/outputs/benchopt_run_*.parquet")
# Final point per (dataset, solver, repetition):
final = (
    df.sort_values("stop_val")
    .groupby(["dataset_name", "solver_name", "idx_rep"], as_index=False)
    .last()
)
```

## Tested solvers and datasets

- **Solvers**: `TabICL-Classifier`, `TabICL-Regressor` (TabICL-only for now;
  reference baselines such as gradient-boosted trees can be added later).

  Parameter grid (each combination is a distinct result row):

  | Parameter | Values | Notes |
  | --- | --- | --- |
  | `n_estimators` | `1, 2, 4, 8` | ensemble size |
  | `batch_size` | TabICL's default (`8`) | one value; extend to sweep |
  | `kv_cache` | `False, 'repr', True` | cache built during `fit`. `True` caches the column-embedding and ICL transformer KV projections; `'repr'` caches the column-embedding KV projections and the row representations, which costs about 24× less ICL memory and re-runs the ICL transformer at predict time |
  | `offload_mode` | `auto` | the estimator default, recorded so the results table carries it; a run may override the value to compare policies. The placement TabICL resolved is recorded in the `Offload fit …` / `Offload predict …` result columns (see below) |
  | `available_memory` | `None` | simulated free VRAM, in MB: allocates a random-float reserve until only that much is left free, then runs. Above the measured free VRAM is an error. `cuda` only; other devices are skipped when it is set |
  | `n_jobs` | `None` | leaves PyTorch's thread count alone, which is the physical-core count; `-1` would use every logical core |
  | `device` | `cpu, cuda, mps, xpu` | explicit; runs for unavailable devices are skipped |
  | `use_amp` | `auto` | automatic mixed precision; one value, extend to sweep |

  **Objective parameters** (set once for all solvers via `-o`):

  | Parameter | Values | Notes |
  | --- | --- | --- |
  | `objective_label` | required | short free-text label describing why this run is performed |
  | `scratch_dir` | `None` | shared scratch location; solvers that use `offload_mode='disk'` create a `disk-offload/` subdir inside it (with a per-run temp dir). Required when any solver uses `offload_mode='disk'` (skipped otherwise). |

  Each run does `fit` then `predict` inline (benchopt's `time` covers both).
  Peak RAM and peak VRAM are recorded **separately for the fit and predict
  phases** (a `ResourceTracker` is started/stopped around each), in addition
  to a combined `ram_peak_mb` / `vram_peak_mb` (max of the two windows) as the
  headline aggregate peak:

  | kv_cache | benchopt `time` | fit-window peak | predict-window peak |
  |----------|----------------|----------------|---------------------|
  | `False`   | fit + predict | fit            | predict             |
  | `True` / `'repr'` | fit + predict | fit (cache) | predict       |

  ``fit_time`` and ``predict_time`` are always reported separately, so the
  breakdown is recoverable. The per-phase peaks (`ram_peak_fit_mb`,
  `vram_peak_fit_mb`, `vram_peak_predict_mb`, `vram_peak_predict_mb`) let the
  fit and predict memory costs be plotted independently.

  The solver grid expands to 4 ensemble sizes × 3 cache modes × 4 devices = 48
  configurations per dataset instance, with unavailable devices skipped;
  restrict with `-s` for faster iteration. For disk offload, override the
  policy and pass `scratch_dir=/path/to/dir` via the objective (e.g.
  `-s "TabICL-Classifier[offload_mode=disk]" -o "TabICL
  inference[objective_label='disk offload',scratch_dir=/scratch]"`).

  Results also carry six observations of the *resolved* offload placement,
  `Offload fit tf_col` through `Offload predict tf_icl`: one per transformer
  stage and phase, read from TabICL's verbose decision log. TabICL prints
  `Offload decision: mode=...` on the line below the stage's batch-size
  estimate, and each decision is attributed to the stage named there. A stage
  records `gpu` when its outputs were kept on the accelerator, `cpu` when they
  were kept in host memory, and `disk` when they were written to the disk
  offload directory. A stage that logs no decision keeps an
  empty cell, as with `Offload predict tf_icl` in hierarchical classification,
  where the ICL head runs without auto-batching. A phase that logs no decision
  at all leaves its three cells empty and emits a `RuntimeWarning` naming the
  phase; a `kv_cache=False` fit runs no transformer and stays empty without a
  warning. The six columns are per-run observations, never averaged across
  repetitions.

- **Datasets**: `Simulated`, a synthetic generator with independent
  `n_train_samples`, `n_features` and `n_test_samples` parameters, so the rows
  and columns axes can be swept separately. The default grid is the full
  cartesian product: `n_train_samples ∈ {100, 300, 1000, 2000, 4000, 5000,
  10000, 50000}` × `n_features ∈ {10, 20, 40, 50, 100, 200}` ×
  `n_test_samples ∈ {1, 32, 512, 2048}` × `n_classes ∈ {10, 100}` ×
  `{classification, regression}`, which is 768 instances. Override per run
  with `-d` or `config_run.yml`.
