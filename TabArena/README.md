# TabArena: TabICLv2 on the lite subset

## What this folder is

TabArena is a published benchmark of tabular machine-learning models, distributed as
[`autogluon/tabarena`](https://github.com/autogluon/tabarena). TabICL appears on it as the
registered entry `TabICLv2`, which covers classification and regression, and the published
leaderboard carries its numbers.

This folder runs that entry through the harness's own protocol on the lite subset, then prints
the result beside the published number. It adds the model entry, the task scope and the two
directories a run writes to; the harness generates the jobs, runs them and scores the
leaderboard against its golden `leaderboard_lite.csv`.

| Path | Purpose |
| --- | --- |
| `run.py` | the runner: one protocol pass, then the leaderboard row of that run |
| `models.py` | `TabICLv2Bench`, the harness's `TabICLv2Model` under a name of this folder's own |
| `requirements.txt` | the library the benchmark measures |
| `outputs/` | the results cache and the leaderboard of each run, git-ignored |

`TabICLv2Bench` subclasses the harness's `TabICLv2Model` and sets its `ag_key` and
`ag_name`; the model definition, the default checkpoints and the frozen default
configuration come from the harness. A run of this folder lands as its own leaderboard row
beside the published `TabICLv2` entry.

## Setup

The folder needs a `python` between 3.11 and 3.13 with the harness installed in the environment
you activate before running. Take a copy of [`autogluon/tabarena`](https://github.com/autogluon/tabarena)
at the commit you want the protocol from, then install its benchmark extra and this folder's
requirements:

```bash
# from inside this folder, in the environment you activated
pip install "/path/to/tabarena/packages/tabarena[benchmark]"
pip install -r requirements.txt
```

The `benchmark` extra installs the benchmarked models, the plotting stack and the AutoGluon
build the harness pins. The reference runs of this folder used commit
`b43f4990856110825842ad238f8f0274f456ef21`.

Before it starts, `run.py` prints the `python` and the versions of `tabarena`, `tabicl` and
`torch` it finds, so the builds behind a run's numbers travel with its output.

## Running

Every command runs from inside this folder. `run.py` resolves its own directory, so it writes
under `outputs/` here whatever the shell's working directory is.

```bash
python run.py                              # the lite subset: 51 datasets, one task each
python run.py --dataset GiveMeSomeCredit   # one dataset of that subset
```

A pass builds one experiment from `TabICLv2Bench` at the frozen default configuration, with no
hyperparameter search, runs the harness's bagged protocol on the first split of each dataset,
and scores the result against the published entries. It then prints the leaderboard row of the
run, and, after a full pass, the published `TabICLv2` row of `leaderboard_lite.csv`.

A name outside the subset prints the 51 datasets of the list and exits with status 2.

The first pass downloads the datasets and the published results of the other entries into the
harness's caches; later passes read them from there.

## What a pass writes

`outputs/lite/` holds `results/`, the harness's results cache, and `leaderboard/`, the scored
leaderboards. `--dataset NAME` writes the same two directories under `outputs/NAME/`. Both are
git-ignored: the cache stays on the machine that produced it, and the branch carries no measured
number. A task whose results are already in the cache is read from it on a later pass.

## Cost

A lite pass is 51 tasks. TabICL is an inference-time method, so a task's cost is dominated by
encoding the training context and by the bagged fits around it; the encoding grows roughly with
the square of the row count, and the largest lite datasets carry 150 000 rows.

From that shape, a full lite pass is **2 to 6 GPU-hours on an H200-class card**, with the
largest datasets dominating. The figure is an estimate reasoned from the workload. A 24 GB
card sits at the top of the range or above it, since TabICL's automatic offload changes how
much of the work runs on the GPU.

The full suite is 816 tasks, several GPU-days per entry, and out of reach for a numbers refresh.

Calibrate before committing to a pass: one pass on the smallest dataset of the subset,
`blood-transfusion-service-center`, and one on the largest, `GiveMeSomeCredit`, then extrapolate
from the elapsed seconds each run prints when it finishes, over the 51 tasks.

```bash
python run.py --dataset blood-transfusion-service-center
python run.py --dataset GiveMeSomeCredit
```

## Reading the numbers

The row of a run is scored against the published results of the other entries, so its elo and
rank sit on the same scale as theirs. A single-dataset run scores one of the 51 lite tasks: read
it as a magnitude before a full pass, since the published rows describe the whole subset.

The leaderboard a run writes, `outputs/<scope>/leaderboard/tabarena_leaderboard.csv`, also
carries `time_train_s`, `time_infer_s` and `time_total_s` for each method, with per-1000-row
twins. A time describes the machine that produced the row it sits in: the values of this
folder's own row describe the machine you ran it on, and the values of the published rows
describe the machine that produced the published suite. Elo, rank and win-rate compare across
machines; a time compares between rows measured on the same one.
