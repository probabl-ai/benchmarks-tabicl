#!/usr/bin/env bash
# Score TabICL on a published TabBench-bio cell through the framework's evaluate command.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FOLDER="$(dirname -- "$HERE")"
VENV="${FOLDER}/.venv"
PY="${VENV}/bin/python"
EVALUATE="${VENV}/bin/tabbench-bio"

CELL="cap_10000_n100"
TASK="classification"
BASELINE="2.1.0"
THREADS=2
FIRST_N=""
DRY_RUN=0
DATASETS=()

usage() {
  cat <<'EOF'
Usage: TabBench-bio/scripts/run.sh [options]

Score TabICL on one published TabBench-bio cell with the framework evaluate
command. TabICLClassifier and TabICLRegressor run at library defaults; the
optional first-N column cap is the only intervention.

Options:
  --cell CELL           published cell, default cap_10000_n100
  --task TASK           classification, regression or overall (default classification)
  --first-n-columns N   keep only the first N columns (non-published mode; default uncapped)
  --baseline RELEASE    reference database release or path, default 2.1.0
  --threads T           CPU threads passed to the framework, default 2
  --dataset ID          restrict the run to one dataset of the cell; repeatable
  --dry-run             print the command, output path and provenance, then exit
  -h, --help            show this message
EOF
}

die() {
  printf 'run.sh: %s\n' "$*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cell)
      [[ $# -ge 2 ]] || die "--cell needs a value"
      CELL="$2"
      shift 2
      ;;
    --task)
      [[ $# -ge 2 ]] || die "--task needs a value"
      TASK="$2"
      shift 2
      ;;
    --first-n-columns)
      [[ $# -ge 2 ]] || die "--first-n-columns needs a value"
      FIRST_N="$2"
      shift 2
      ;;
    --baseline)
      [[ $# -ge 2 ]] || die "--baseline needs a value"
      BASELINE="$2"
      shift 2
      ;;
    --threads)
      [[ $# -ge 2 ]] || die "--threads needs a value"
      THREADS="$2"
      shift 2
      ;;
    --dataset)
      [[ $# -ge 2 ]] || die "--dataset needs a value"
      DATASETS+=("$2")
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1 (try --help)"
      ;;
  esac
done

case "$TASK" in
  classification | regression | overall) ;;
  *) die "--task must be classification, regression or overall, got: $TASK" ;;
esac

[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || die "--threads must be a positive integer, got: $THREADS"
[[ "$BASELINE" =~ ^[A-Za-z0-9._+/-]+$ ]] || die "--baseline is not a release name or path: $BASELINE"
if [[ ! "$CELL" =~ ^cap_(2000|10000|25000|full)(_n(20|50|100|200|500|1000))?$ ]]; then
  die "--cell must be one of the 28 published cells, such as cap_10000_n100 or cap_full (got: $CELL)"
fi

if [[ -n "$FIRST_N" ]]; then
  [[ "$FIRST_N" =~ ^[1-9][0-9]*$ ]] ||
    die "--first-n-columns must be a positive integer, got: $FIRST_N"
fi

resolve_version() {
  local distribution="$1"
  if [[ -x "$PY" ]]; then
    "$PY" -c "import importlib.metadata as m; print(m.version('${distribution}'))" 2>/dev/null ||
      printf 'unresolved'
  else
    printf 'unresolved'
  fi
}

TABICL_VERSION="$(resolve_version tabicl)"
TBB_VERSION="$(resolve_version tabbench-bio)"

MODEL_NAME="TabICL-${TABICL_VERSION}"
CAP_TAG=""
if [[ -n "$FIRST_N" ]]; then
  CAP_TAG="-firstN${FIRST_N}"
  MODEL_NAME="${MODEL_NAME}-firstN${FIRST_N}"
  PROVENANCE_MODE="first-N column cap, non-published mode"
else
  PROVENANCE_MODE="published-grid cell, uncapped"
fi

OUTPUT_DIR="${FOLDER}/outputs/tabbench-bio-${TBB_VERSION}-baseline-${BASELINE}-tabicl-${TABICL_VERSION}${CAP_TAG}-${CELL}"

CMD=("$EVALUATE" evaluate
  --model "$HERE/tabicl_model.py"
  --name "$MODEL_NAME"
  --task "$TASK"
  --cell "$CELL"
  --baseline "$BASELINE"
  --output "$OUTPUT_DIR"
  --threads "$THREADS")
for dataset in "${DATASETS[@]}"; do
  CMD+=(--dataset "$dataset")
done

if [[ ${#DATASETS[@]} -eq 0 ]]; then
  DATASETS_LINE="all"
else
  DATASETS_LINE="${DATASETS[*]}"
fi

provenance() {
  printf 'mode: %s\n' "$PROVENANCE_MODE"
  printf 'first_n_columns: %s\n' "${FIRST_N:-unset}"
  printf 'model_name: %s\n' "$MODEL_NAME"
  printf 'cell: %s\n' "$CELL"
  printf 'task: %s\n' "$TASK"
  printf 'baseline_release: %s\n' "$BASELINE"
  printf 'tabbench-bio_version: %s\n' "$TBB_VERSION"
  printf 'tabicl_version: %s\n' "$TABICL_VERSION"
  printf 'threads: %s\n' "$THREADS"
  printf 'datasets: %s\n' "$DATASETS_LINE"
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'dry run: no model is built and no file is written\n'
  printf 'output_dir: %s\n' "$OUTPUT_DIR"
  provenance
  if [[ -n "$FIRST_N" ]]; then
    printf 'env: TABICL_FIRST_N_COLUMNS=%s\n' "$FIRST_N"
  else
    printf 'env: TABICL_FIRST_N_COLUMNS unset\n'
  fi
  printf 'command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

if [[ ! -x "$EVALUATE" || ! -x "$PY" ]]; then
  printf 'run.sh: no environment at %s; follow the setup steps in TabBench-bio/README.md\n' \
    "$VENV" >&2
  exit 1
fi

export OMP_NUM_THREADS="$THREADS"
if [[ -n "$FIRST_N" ]]; then
  TABICL_FIRST_N_COLUMNS="$FIRST_N" "${CMD[@]}"
else
  env -u TABICL_FIRST_N_COLUMNS "${CMD[@]}"
fi

{
  provenance
  printf 'command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
} >"${OUTPUT_DIR}/run_provenance.txt"
printf 'provenance: %s\n' "${OUTPUT_DIR}/run_provenance.txt"
