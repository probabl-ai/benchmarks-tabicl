# TabArena reproduction

## What this folder is

TabArena is a published benchmark of tabular models, distributed as
[`autogluon/tabarena`](https://github.com/autogluon/tabarena). TabICL appears in it as two
registered entries, `TabICLv2` and `TabICL_GPU`, and the leaderboard carries their results.

This folder reproduces the TabICL entries of that benchmark and re-runs the same protocol against a
chosen build of `tabicl`. It serves two uses: refreshing the published numbers after a change to
the inference code, and reading one candidate build against the reference numbers and against a
previous run before a release. Both uses need every run to name the `tabicl` build that produced
it, which is why a run is keyed by commit and carries a manifest.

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
`compute="gpu"`, with an empty `default_config`. Reproducing a published number is therefore a run
of the library defaults, and the installed `tabicl` build is the only input that moves between
runs.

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
editable, so its git metadata stays reachable; a build without git metadata is refused, because a
run could not name its commit.

## Running

The entry point:

```bash
python TabArena/run.py provenance [--json] [--write DIR]
python TabArena/run.py selftest
python TabArena/run.py stub [--dataset NAME] [--variant tabiclv2|tabicl_gpu] [--offline]
python TabArena/run.py reproduce [--subset lite]
python TabArena/run.py rerun --tabicl SOURCE [--subset lite]
python TabArena/run.py compare RUN_ID [RUN_ID ...]
```

`provenance` prints the record a run writes to its manifest. `selftest` checks the environment,
the harness checkout, the imports and the model subclasses without fitting anything.

`reproduce`, `rerun` and `compare` carry out the published protocol on a GPU machine. They need
the harness task data and the cached baselines, which the reproduction tooling built on this
folder supplies; here the parser reserves their names and options.

A real run belongs on a GPU machine, where `tabicl` can fit its default configuration:

```bash
./TabArena/setup.sh --tabicl <source>
python TabArena/run.py reproduce --subset lite
python TabArena/run.py rerun --tabicl <another source> --subset lite
python TabArena/run.py compare <run-id> <run-id>
```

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
writes `outputs/stub-<variant>`. Stub scores exist to show that the pipeline produces a number,
and they carry no relation to the leaderboard.

## Attribution

A protocol run (`reproduce` or `rerun`) writes `outputs/<run_id>/manifest.json` before its
first experiment, where `run_id = <variant>-<tabicl_commit12>` (for example
`tabiclv2-1a2b3c4d5e6f`). Two builds of the same version number therefore land in different
directories, and two runs are diffable by path. The wiring-proof runs name their directory
`outputs/stub-<variant>` for a dataset run and `outputs/stub-<variant>-offline` for an
`--offline` run, write their own `manifest.json` inside it, and keep that name across
rebuilds.

The manifest records the `tabicl` version, its 12-character commit, the source `setup.sh`
installed it from, the installed `autogluon` and `torch` versions and the CUDA availability, the
harness commit, the subset, the variant, an ISO 8601 UTC timestamp, and the hostname. The commit
is read with `git rev-parse` inside the installed package's tree.

## What is not comparable

Absolute Elo and rank are hardware-dependent: the published TabArena run used an H200 with
140 GB of VRAM, and TabICL's automatic offload changes behaviour below that. A run's leaderboard
position is readable against the reference at the same hardware and the same subset, and its
`tabicl` commit is what tells you which build it measures.

Outside the comparison:

- any result on the full suite, which this folder does not run;
- `TabICL_GPU` against `TabICLv2`, which are separate published entries with separate frozen
  configurations and separate published suites;
- any score printed by `stub`, which proves the wiring and measures nothing;
- any run made on a laptop. No number in this repository's evidence was measured; every real run
  is made on the GPU machine, and its manifest is what makes it attributable.
