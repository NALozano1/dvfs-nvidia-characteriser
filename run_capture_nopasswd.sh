#!/usr/bin/env bash
#
# Runner for hosts with NOPASSWD sudo configured.
# Equivalent to `./run_capture.sh`, but uses `sudo -n` (non-interactive).
#
# If sudo is not configured for NOPASSWD, this will fail fast.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

sudo -n -E env PYTHONPATH="$REPO_ROOT" DVFS_NVIDIA_NCU_PATH="${DVFS_NVIDIA_NCU_PATH:-}" \
  HOME="$(mktemp -d)" TMPDIR="$(mktemp -d)" \
  "$REPO_ROOT/run_capture.sh" --no-sudo "$@"
echo "Done."

