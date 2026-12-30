#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$project_dir"
python_bin="${TRACKING_PYTHON:-$project_dir/.venv-tracking/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  python_bin="python3"
fi
if command -v cargo >/dev/null && ! "$python_bin" -c 'from tracking_app import traffic_core' 2>/dev/null; then
  "$python_bin" -m tracking_app.build_native
fi
"$python_bin" -m tracking_app.check
exec "$python_bin" -m tracking_app
