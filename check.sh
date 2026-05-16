#!/usr/bin/env bash
set -euo pipefail

VENV="$(dirname "$0")/venv"

"$VENV/bin/mypy" --strict */concepts_*.py
"$VENV/bin/pytest" */concepts_*.py
