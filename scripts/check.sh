#!/bin/sh
# The checks CI runs, in order. Stops at the first failure and exits with its status.
# A pipe hides that status (`check.sh | tail` exits with tail's): use `set -o pipefail`
# or redirect to a file.
set -eu

unset CDPATH
cd -- "$(dirname -- "$0")/.."

run() {
    status=0
    "$@" || status=$?
    if [ "$status" -ne 0 ]; then
        # the newline ends a line the check may have left unfinished
        printf '\ncheck: FAILED (exit %s): %s\n' "$status" "$*"
        exit "$status"
    fi
}

run uv run ruff check .
run uv run ruff format --check .
run uv run mypy src
run uv run pytest
printf 'check: OK (ruff check, ruff format, mypy, pytest)\n'
