#!/usr/bin/env bash
#
# Runner for when you are already root (e.g. invoked via `sudo -s`, `sudo -E ...`,
# or inside a privileged container).
#
# This does NOT call sudo; it just runs the capture directly.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

exec "$REPO_ROOT/run_capture.sh" --no-sudo "$@"

