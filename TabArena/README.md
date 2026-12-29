# TabArena: TabICLv2 on the harness's own protocol

## What this folder is

TabArena is a published benchmark of tabular machine-learning models, distributed as
[`autogluon/tabarena`](https://github.com/autogluon/tabarena). It ranks `TabICLv2`, which
covers classification and regression; the published leaderboard carries its numbers.

This folder runs `TabICLv2` through the harness's own protocol and scores the result beside
every published entry. It adds the model entry, the task scope and the directories a run
writes to; the harness generates the jobs, runs them, scores the leaderboard and draws the
figures that go with it.

The harness ships no benchmark command line: its entry points are the Python API that
`run.py` calls.

| Path | Purpose |
| --- | --- |
| `run.py` | the runner: one protocol pass, then the scored leaderboard of that run |
| `models.py` | `TabICLv2Bench`, the harness's `TabICLv2Model` under a name of this folder's own |
| `environments/tabicl.txt` | the pinned `tabicl` ref the runs install |
| `outputs/` | the results cache and the leaderboard of each run, created on first use, git-ignored |

`TabICLv2Bench` subclasses the harness's `TabICLv2Model` and sets its `ag_key` and
`ag_name`; the model definition and the default checkpoints come from the harness. The
entry sets the low-memory configuration, `LOW_MEMORY_CONFIG` in `models.py`:
`batch_size=1`, `memory_profile="low"` and `memory_budget_mb=2048`. The three parameters
travel in the experiment config, so every built experiment records them in its
`model_hyperparameters`. The folder's own name keeps the run a leaderboard row of its own,
beside the published `TabICLv2` entry.

## Setup

The folder needs a `python` between 3.11 and 3.13 with the harness installed in the environment
you activate before running. Take a copy of [`autogluon/tabarena`](https://github.com/autogluon/tabarena)
at the commit you want the protocol from, then install the two extras this folder uses:

```bash
# from inside this folder, in the environment you activated
pip install "/path/to/tabarena/packages/tabarena[tabicl,plot]"
```

`tabicl` is the library this folder measures, and `plot` draws the figures a run writes beside
its leaderboard.

The extras install `tabicl` from PyPI. Install the pinned fork ref on top of them:

```bash
pip install -r environments/tabicl.txt
```

`environments/tabicl.txt` pins `tabicl` to commit
`fa2425a4deec99447cfbfca7a32130f1d8473d81` of the `AnneBeyer/tabicl` fork, branch
`inference-row-chunking`, which carries the row-chunking inference path the `low` profile
drives.

Before it starts, `run.py` prints the `python` and the versions of `tabarena`, `tabicl` and
`torch` it finds, so the builds behind a run's numbers travel with its output.

## Running

Every command runs from inside this folder. `run.py` resolves its own directory, so it writes
under `outputs/` here whatever the shell's working directory is.

```bash
python run.py                                  # the lite subset: 51 datasets, one split each
python run.py --subset full                    # the whole suite: 51 datasets, every split
python run.py --dataset GiveMeSomeCredit       # one dataset of the lite subset
python run.py --subset full --dataset GiveMeSomeCredit
```

A pass builds one experiment from `TabICLv2Bench` at the low-memory configuration, with no
hyperparameter search, and runs the harness's bagged protocol on every task of the chosen
scope: 51 tasks for `lite`, 816 for `full`. It then scores the run against the published
entries and prints this run's row beside the published `TabICLv2` row, followed by the seconds
the pass took.

`--dataset` narrows what a pass runs: one split of that dataset under `--subset lite`, all
of its splits under `--subset full`. The leaderboard is scored on the whole chosen subset, so
the tasks the pass did not run are filled in from the harness's default fill method,
`RF (default)`, and the share of a row's tasks filled that way is its `imputed` value. Read
such a row as the subset's row, where most tasks stand on another method's results.

A dataset name outside the chosen scope prints that scope's dataset list and exits with status
2.

The first pass downloads the datasets and the published results of the other entries into the
harness's caches; later passes read them from there.

## What a pass writes

`outputs/lite/` holds `results/`, the harness's results cache, and `leaderboard/`, the scored
leaderboards and figures. `--subset full` writes `outputs/full/`, and `--dataset NAME` writes
`outputs/NAME/`. Each directory is created by the pass that writes into it, and all of them are
git-ignored: the cache stays on the machine that produced it, and the branch carries no measured
number. A task whose results are already in the cache is read from it on a later pass.

`leaderboard/tabarena_leaderboard.csv` is the harness's own table for the run: one row per
method, this run's entry beside every entry the published leaderboard carries, all of them
scored on the tasks of the chosen subset. `method_info.csv`, `results_per_split.csv` and the
figures sit in the same directory.

## Reading the numbers

Each row carries the leaderboard's own measures: `elo` with its `elo+` and `elo-` bounds,
`rank`, `winrate`, `mrr`, the training, inference and total times with their per-1000-row
twins (`time_train_s`, `time_infer_s`, `time_total_s`, `time_train_s_per_1K`,
`time_infer_s_per_1K`, `time_total_s_per_1K`), `normalized-error`, and `imputed`, the share of
a row's tasks whose result the harness took from its fill method instead of from that row's
model.

A time describes the machine that produced the row it sits in: the values of this folder's own
row describe the machine you ran it on, and the values of the published rows describe the
machine that produced the published suite. Elo, rank and win-rate compare across machines; a
time compares between rows measured on the same one.

## Cost

A lite pass is 51 tasks. TabICL is an inference-time method, so a task's cost is dominated by
encoding the training context and by the bagged fits around it; the encoding grows roughly with
the square of the row count, and the largest lite datasets carry 150 000 rows.

From that shape, a full lite pass is **2 to 6 GPU-hours on an H200-class card**, with the
largest datasets dominating. The figure is an estimate reasoned from the workload. A 24 GB
card sits at the top of the range or above it, since TabICL's automatic offload changes how
much of the work runs on the GPU.

The low-memory configuration trades roughly 50% more compute time on the largest tables for
lower peak memory, as the library documents; the elapsed seconds a run prints carry that
cost.

The full suite is 816 tasks, several GPU-days per entry, and out of reach for a numbers refresh.

Calibrate before committing to a pass: one pass on the smallest dataset of the subset,
`blood-transfusion-service-center`, and one on the largest, `GiveMeSomeCredit`, then extrapolate
from the elapsed seconds each run prints when it finishes, over the 51 tasks.

```bash
python run.py --dataset blood-transfusion-service-center
python run.py --dataset GiveMeSomeCredit
```
