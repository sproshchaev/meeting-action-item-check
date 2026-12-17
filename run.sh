#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
actual=$(python3 -B check.py)
diff -u expected.txt <(printf '%s\n' "$actual")
printf '%s\n' "$actual"
