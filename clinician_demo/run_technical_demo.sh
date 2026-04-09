#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="/c/Users/LEGION CARLOS/anaconda3/envs/DL-env/python.exe"
if [ -x "$PY" ]; then
  "$PY" "$SCRIPT_DIR/build_clinician_package.py" --data_root "$ROOT/data" --template_root "$ROOT/artifacts/templates" --ages A,B,C --split valid --strategy medoid --selection_mode per_action --out_dir "$ROOT/results/clinician_demo_technical" --cache_dir "$ROOT/results/clinician_demo/cache" "$@"
else
  python "$SCRIPT_DIR/build_clinician_package.py" --data_root "$ROOT/data" --template_root "$ROOT/artifacts/templates" --ages A,B,C --split valid --strategy medoid --selection_mode per_action --out_dir "$ROOT/results/clinician_demo_technical" --cache_dir "$ROOT/results/clinician_demo/cache" "$@"
fi
