#!/usr/bin/env bash
# Convenience alias for the canonical handoff runner.
# Prefer: export SUDO_PASSWORD='…' ./run_capture.sh
# Never commit passwords; use NOPASSWD + ./run_capture_nopasswd.sh when possible.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
exec "$REPO_ROOT/run_capture.sh" "$@"
