#!/usr/bin/env bash
# Build the one environment this folder runs in and install a chosen tabicl build.
#
#     ./TabArena/setup.sh                      # environment and pinned harness only
#     ./TabArena/setup.sh --tabicl <source>    # also (re)install tabicl from <source>
#
# <source> is anything `uv pip install` accepts: a checkout path, a wheel, or a git
# reference such as `git+https://github.com/soda-inria/tabicl@<ref>`. A checkout path is
# installed editable, which keeps its git metadata reachable, and a git reference records
# its commit in `direct_url.json`; a wheel records neither and is refused here, because a
# run has to name the commit that produced it.
#
# uv only. The environment lives on the same volume as the uv cache, so uv hardlinks the
# packages and the volume holds one copy; the repository's `.venv` is a symlink to it.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$HERE")"

HARNESS_URL="https://github.com/autogluon/tabarena.git"
HARNESS_COMMIT="b43f4990856110825842ad238f8f0274f456ef21"
VENV="${TABARENA_VENV:-/shared/venvs/tabicl-benchmarks-tabarena}"
PYTHON_VERSION="3.12"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/shared/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/shared/uv-python}"

usage() {
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

TABICL_SOURCE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tabicl)
      [[ $# -ge 2 ]] || { echo "error: --tabicl needs a source" >&2; exit 2; }
      TABICL_SOURCE="$2"
      shift 2
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

command -v uv > /dev/null || { echo "error: uv is not on PATH; see https://docs.astral.sh/uv/" >&2; exit 1; }

echo "== environment: $VENV (Python $PYTHON_VERSION)"
if [[ ! -x "$VENV/bin/python" ]]; then
  uv venv --python "$PYTHON_VERSION" "$VENV"
fi

if [[ -e "$REPO_ROOT/.venv" && ! -L "$REPO_ROOT/.venv" ]]; then
  echo "error: $REPO_ROOT/.venv exists and is not a symlink; move it aside so it can point at $VENV" >&2
  exit 1
fi
ln -sfn "$VENV" "$REPO_ROOT/.venv"

echo "== harness checkout: $HERE/harness at $HARNESS_COMMIT"
if [[ ! -d "$HERE/harness/.git" ]]; then
  git clone --quiet "$HARNESS_URL" "$HERE/harness"
fi
git -C "$HERE/harness" checkout --quiet "$HARNESS_COMMIT"

echo "== harness install: tabarena[benchmark] (--prerelease=allow resolves the AutoGluon pre-release)"
uv pip install --python "$VENV/bin/python" --prerelease=allow \
  -e "$HERE/harness/packages/tabarena[benchmark]"

if [[ -n "$TABICL_SOURCE" ]]; then
  echo "== tabicl: $TABICL_SOURCE"
  if [[ -d "$TABICL_SOURCE" ]]; then
    uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --reinstall-package tabicl -e "$TABICL_SOURCE"
  else
    uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --reinstall-package tabicl "$TABICL_SOURCE"
  fi

  provenance="$("$VENV/bin/python" "$HERE/run.py" provenance --json)"
  if grep -q '"tabicl_commit": null' <<< "$provenance"; then
    echo "error: the tabicl build just installed carries no git metadata, so no run can name its commit." >&2
    echo "       install it from a checkout path, or from a git reference." >&2
    exit 1
  fi
  echo "$provenance"
fi

echo
echo "environment ready. Next:"
echo "  $VENV/bin/python $HERE/run.py selftest"
