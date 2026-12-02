#!/usr/bin/env bash
# Run the released method pipeline with the active Python environment.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS="${WORKERS:-4}"
JOBS="${JOBS:-2}"

"$PYTHON_BIN" scripts/simulate.py --workers "$WORKERS"
"$PYTHON_BIN" scripts/build_atlas.py
"$PYTHON_BIN" scripts/train_recognisers.py --jobs "$JOBS"
"$PYTHON_BIN" scripts/evaluate.py
