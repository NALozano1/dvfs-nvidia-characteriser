#!/usr/bin/env bash
# Example helper (same as ./run_elevated.sh once copied). Do not put real passwords here.
#
# Recommended patterns:
#   export SUDO_PASSWORD='your-password-once-per-shell'
#   ./run_capture.sh
#
# For NOPASSWD sudo:
#   ./run_capture_nopasswd.sh
#
# Already root:
#   ./run_capture_in_sudo.sh
#
# Pin Nsight Compute if needed:
#   export DVFS_NVIDIA_NCU_PATH=/opt/nvidia/nsight-compute/…/ncu

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
exec "$REPO_ROOT/run_capture.sh" "$@"
