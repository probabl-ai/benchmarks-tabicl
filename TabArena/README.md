# TabArena reproduction

## What this folder is

TabArena is a published benchmark of tabular models, distributed as
[`autogluon/tabarena`](https://github.com/autogluon/tabarena). TabICL appears in it as two
registered entries, `TabICLv2` and `TabICL_GPU`, and the published leaderboard carries their
results.

This folder reproduces those TabICL entries and re-runs the same protocol against a chosen
build of `tabicl`. Two uses follow from that: refreshing the published numbers after a change
to the inference code, and reading a candidate build against the reference numbers and
against a previous run before a release. Both need every run attributable to one `tabicl`
build, which is why a run is keyed by commit and carries a manifest.

The contents:

| Path | Purpose |
| --- | --- |
| `run.py` | the entry point, one subcommand per mode |
| `models.py` | the TabICL entries this folder drives, subclassed from the harness |
| `stub_model.py` | a deterministic CPU model that exercises the pipeline without TabICL |
| `setup.sh` | builds the environment and installs the harness and a chosen `tabicl` |
| `outputs/` | one directory per run, each holding `manifest.json` and the run's artefacts |
| `harness/` | the pinned `autogluon/tabarena` checkout, cloned by `setup.sh` and git-ignored |

## Subset and variants

Runs cover the `lite` subset: 51 tasks, one task per dataset, the first split of each. The
harness ships it as a first-class subset (`contexts/tabarena/golden/subsets.csv`, fingerprint
`ada74b6423dc2a77`), and it is the subset the TabArena maintainers point reproducers at. The
full suite is 816 tasks and costs GPU-days, so it is out of reach for a numbers refresh.

The variants are `TabICLv2` (default, handles classification and regression, published against
suite `tabarena-2026-09-16`) and `TabICL_GPU` (the v1 entry, classification only, published
against suite `tabarena-2025-06-12`). `--variant` selects one, and a run covers one variant.

Both entries run their frozen default configuration: the harness declares them `can_hpo=False`,
`compute="gpu"`, with an empty `default_config`. Reproducing a published number is therefore a
run of the library defaults, and the installed `tabicl` build is the only input that moves
between runs.

## Setup

Python packages come from [uv](https://docs.astral.sh/uv/). The folder uses one environment,
`/shared/venvs/tabicl-benchmarks-tabarena` by default, with `.venv` at the repository root
symlinked to it; `TABARENA_VENV` overrides that path on a machine with a different layout.
Everything except `tabicl` is installed once; `tabicl` is reinstalled per run from an explicit
source.

```bash
./TabArena/setup.sh                          # environment, harness, nothing else
./TabArena/setup.sh --tabicl /path/to/tabicl # then install tabicl from a checkout
./TabArena/setup.sh --tabicl git+https://github.com/soda-inria/tabicl@<ref>
```

`setup.sh` pins the harness checkout to `b43f4990856110825842ad238f8f0274f456ef21` and installs
`packages/tabarena[benchmark]` with `--prerelease=allow`, which is what resolves the AutoGluon
pre-release the harness depends on. A `tabicl` source installed from a checkout path goes in
editable, so its git metadata stays reachable, and a git reference records its repository and
its commit in the distribution's `direct_url.json`. A wheel records neither, and is refused,
because a run cannot name the commit that produced it.

## Running

The entry point:

```bash
python TabArena/run.py provenance [--json] [--write DIR] [--check RUN_ID]
python TabArena/run.py selftest
python TabArena/run.py stub [--dataset NAME] [--variant tabiclv2|tabicl_gpu] [--offline] [--dry-run]
python TabArena/run.py reproduce [--subset lite] [--variant …] [--model tabicl|stub] [--dataset NAME] [--dry-run]
python TabArena/run.py rerun --tabicl SOURCE [--subset lite] [--variant …] [--model …] [--dataset NAME] [--dry-run]
python TabArena/run.py compare RUN_ID [RUN_ID ...]
```

`provenance` prints the record a run writes to its manifest. `--check RUN_ID` compares that
run's manifest against the build installed right now and exits non-zero on any disagreement.
`selftest` checks the environment, the harness checkout, the imports and the model subclasses
without fitting anything.

`reproduce` executes the published protocol on whichever `tabicl` build is installed, and its
counterpart `rerun --tabicl SOURCE` executes the same protocol after confirming that the
installed build came from `SOURCE`. `setup.sh` is the one command that replaces `tabicl`; a
`rerun` whose source does not match the installed one stops and names the `setup.sh` command to
run first. `--dry-run` prints the planned run id, the dataset list and the number of
experiments, and executes no experiment; it is the cheap way to check what a run will cover.

`compare` reads finished run directories and prints their per-task metric errors side by side,
with the change between them, beside the per-task numbers and the lite aggregates TabArena
publishes. It also prints what is not comparable.

### On the GPU VM

A real run fits TabICL and belongs on the GPU machine. The sequence for a candidate build:

```bash
./TabArena/setup.sh                                   # once: environment and harness
./TabArena/setup.sh --tabicl /path/to/tabicl-checkout # the build to measure
python TabArena/run.py reproduce --subset lite        # 51 tasks, the reference protocol
```

The run writes `outputs/tabiclv2-<commit12>/` as its first act and its leaderboard under
`outputs/tabiclv2-<commit12>/compare/`. To read another build against it:

```bash
./TabArena/setup.sh --tabicl /path/to/another-checkout
python TabArena/run.py rerun --tabicl /path/to/another-checkout --subset lite
python TabArena/run.py compare tabiclv2-<commit12> tabiclv2-<first-commit12>
```

`--dataset NAME` narrows a run to one lite dataset. Both modes accept it, and it is how the
wiring proof below covers a single task quickly.

### Wiring proof

`stub` drives a stub model through the same pipeline on a CPU: experiment generation, the
runner, the raw `results.pkl` artefacts, the end-to-end results, and the arena comparison. It
prints the run id, the model name, one metric per task labelled `stub (wiring proof only)`, and
`wiring: OK`:

```bash
python TabArena/run.py stub --dataset blood-transfusion-service-center
```

`--offline` runs the same proof against a small synthetic task built in memory, for a machine
that cannot fetch a dataset; it writes `outputs/stub-<variant>-offline` where the dataset run
writes `outputs/stub-<variant>`.

`reproduce --model stub` and `rerun --model stub --tabicl SOURCE` drive the stub through the
protocol path itself, manifest and all, so the reproduction tooling can be exercised end to end
without fitting TabICL. Those runs land in `outputs/stub-<variant>-<commit12>/` and their rows
carry the `[stub]` prefix, which `compare` reports as a wiring proof. Stub scores exist to show
that the pipeline produces a number, and they carry no relation to the leaderboard.

## Attribution

A protocol run (`reproduce` or `rerun`) writes `outputs/<run_id>/manifest.json` before its
first experiment, where `run_id = <variant>-<tabicl_commit12>` (for example
`tabiclv2-1a2b3c4d5e6f`). Two builds of the same version number therefore land in different
directories, and two runs are diffable by path. A wiring-proof run of the stub adds the `stub-`
prefix: `stub-<variant>-<commit12>`. The standalone `stub` mode keeps its earlier directory
names, `outputs/stub-<variant>` and `outputs/stub-<variant>-offline`, and writes its own
manifest there.

The manifest records the `tabicl` version, its 12-character commit, the source `setup.sh`
installed it from, the installed `autogluon` and `torch` versions and the CUDA availability, the
harness commit, the subset, the variant, the model, the dataset, an ISO 8601 UTC timestamp, and
the hostname. The commit comes from `vcs_info.commit_id` when the build was installed from a git
reference, and from `git rev-parse` inside the package's tree when it came from a checkout;
`tabicl_worktree_dirty` records whether that tree carried uncommitted changes.

`rerun --tabicl SOURCE` compares the installed build against `SOURCE` before it starts. The
comparison is the source URL that `direct_url.json` records, which is the repository URL for a
git reference; when `SOURCE` names its revision by commit id, the installed commit is compared
too, so two builds installed from one repository are told apart.

The provenance gate is the reason a run can be trusted at all. When a run directory already
exists, the entry point compares the manifest's build fields against the installed build and
stops on the first disagreement, printing both values; a matching manifest lets the run proceed
and reuse the directory. `python TabArena/run.py provenance --check RUN_ID` runs the same
comparison alone.

The harness field is bound to the checkout: `setup.sh` leaves the pinned harness in
`TabArena/harness`, and a run directory is re-checkable on a machine that holds that checkout.
Checking a copy of the branch that carries no `harness/` reports `harness_commit` as the
disagreement, printing the manifest's commit beside `installed=None`.

### Which build produced which numbers

The published numbers in `contexts/tabarena/golden/leaderboard_lite.csv` are TabArena's, produced
by their runs on their hardware; the file names the method and the published suite, and the
`tabicl` library commit behind each entry is not part of the golden. Any run of this folder
records its own commit in its manifest, so a number produced here is read against the published
reference together with the build that produced it. The branch carries the code and the
instructions rather than the runs: `outputs/` is git-ignored, so a run directory, its manifest
included, lives on the machine that produced it, and no measured TabICL number is part of the
branch.

## What is not comparable

Absolute Elo and rank are hardware-dependent: the published TabArena run used an H200 with
140 GB of VRAM, and TabICL's automatic offload changes behaviour below that. A run's leaderboard
position is readable against the reference at the same hardware and the same subset, and its
`tabicl` commit is what tells you which build it measures.

Outside the comparison:

- any result on the full suite, which this folder does not run;
- `TabICL_GPU` against `TabICLv2`, which are separate published entries with separate frozen
  configurations and separate published suites;
- any score printed by a stub run, which proves the wiring and measures nothing;
- any run made on a laptop. No number in this repository's evidence was measured; every real run
  is made on the GPU machine, and its manifest is what makes it attributable;
- a run narrowed with `--dataset`, whose leaderboard aggregates describe the tasks it ran and
  not the lite subset.
