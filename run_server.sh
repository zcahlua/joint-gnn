#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-python3}"
if [[ $# -eq 0 ]]; then
    exec "$python_bin" -B run.py --help
fi
exec "$python_bin" -B -u run.py "$@"
