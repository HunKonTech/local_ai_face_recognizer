#!/usr/bin/env bash
# Build (venv + deps + models) and launch Tree Studio instead of Face-Local.
# Extra arguments are passed through, e.g. --db PATH.
exec "$(dirname "$0")/build_and_run.sh" --tree-studio "$@"
