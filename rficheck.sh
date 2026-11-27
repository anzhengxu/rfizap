#!/usr/bin/env bash
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
here="$(cd -- "$(dirname -- "$script_path")" && pwd)"
# Reuse rfizap's environment selection without requiring PSRCHIVE for review.
if [[ -n "${PYTHON:-}" ]]; then
    py="$PYTHON"
else
    py=""
    for candidate in "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" python python3; do
        if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null 2>&1; then
            py="$candidate"
            break
        fi
    done
    [[ -n "$py" ]] || { echo '需要 Python >= 3.10。' >&2; exit 1; }
fi
export PYTHONDONTWRITEBYTECODE=1
exec "$py" "$here/rficheck.py" "$@"
