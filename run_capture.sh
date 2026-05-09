#!/usr/bin/env bash
#
# Single handoff runner: comprehensive device capture.
# - Builds benchmarks
# - Runs one sweep per GPU concurrently by default
# - Writes per-GPU output dirs (hostname + GPU UUID)
# - Attempts to reset clocks via sweep cleanup
# - Runs post-processing on sweep/transition dirs created in this invocation only
#
# Elevated runs: set SUDO_PASSWORD in the environment (never commit it). Prefer
# ./run_capture_nopasswd.sh when sudo is configured for NOPASSWD.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

# Pick newest host Nsight Compute CLI from NVIDIA's APT layout when unset:
# /opt/nvidia/nsight-compute/<ver>/ncu (avoids stale /usr/bin/ncu -> /usr/lib/... shim).
dvfs_pick_ncu_from_opt_install() {
  if [[ -n "${DVFS_NVIDIA_NCU_PATH:-}" ]]; then
    return 0
  fi
  shopt -s nullglob
  local -a nd=( /opt/nvidia/nsight-compute/*/ncu )
  shopt -u nullglob
  [[ ${#nd[@]} -eq 0 ]] && return 0
  local best
  best=$(printf '%s\n' "${nd[@]}" | LC_ALL=C sort -V | tail -n1)
  if [[ -n "$best" && -x "$best" ]]; then
    export DVFS_NVIDIA_NCU_PATH="$best"
  fi
}

PYTHON_BIN="${DVFS_NVIDIA_PYTHON:-$(command -v python3)}"
CONFIG_DEFAULT="config/sweep_comprehensive_capture.json"

CONFIG="$CONFIG_DEFAULT"
GPU_LIST=""          # default: all GPUs
NO_BUILD=0
NO_POST=0
DRY_RUN=0
ELEVATE=1  # default on (clock locking usually requires it)
WITH_TRANSITIONS=1
INSTALL_PY_DEPS=0

usage() {
  cat <<'EOF'
Usage:
  ./run_capture.sh [--config PATH] [--gpus 0,1,...] [--no-build] [--no-post]
                   [--no-sudo] [--dry-run] [--no-transitions]
                   [--install-python-deps]

Defaults:
  --config config/sweep_comprehensive_capture.json
  Runs all GPUs concurrently (one sweep per GPU)
  Uses sudo/root by default (clock locking): set SUDO_PASSWORD in the environment,
  or use ./run_capture_nopasswd.sh / ./run_capture_in_sudo.sh as appropriate.

Python: install deps from requirements.txt. Optional --install-python-deps runs
pip install nvidia-ml-py when pynvml is missing.

Nsight Compute: set DVFS_NVIDIA_NCU_PATH to pin the CLI; otherwise the newest
/opt/nvidia/nsight-compute/*/ncu is exported automatically when present.

Optional: DVFS_NVIDIA_TRANSITION_CONFIG=/path/to/transition.json (defaults to
config/transition_experiment_comprehensive.json; use with a sweep config that
shares the same output.out_dir).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --gpus) GPU_LIST="$2"; shift 2 ;;
    --no-build) NO_BUILD=1; shift 1 ;;
    --no-post) NO_POST=1; shift 1 ;;
    --no-sudo) ELEVATE=0; shift 1 ;;
    --dry-run) DRY_RUN=1; ELEVATE=0; WITH_TRANSITIONS=0; shift 1 ;;
    --no-transitions) WITH_TRANSITIONS=0; shift 1 ;;
    --install-python-deps) INSTALL_PY_DEPS=1; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

cd "$REPO_ROOT"
if [[ "$CONFIG" == /* ]]; then
  CONFIG_ABS="$CONFIG"
else
  CONFIG_ABS="$REPO_ROOT/$CONFIG"
fi
TRANSITION_CFG="${DVFS_NVIDIA_TRANSITION_CONFIG:-config/transition_experiment_comprehensive.json}"
if [[ "$TRANSITION_CFG" != /* ]]; then
  TRANSITION_CFG="$REPO_ROOT/$TRANSITION_CFG"
fi

dvfs_pick_ncu_from_opt_install
if [[ -n "${DVFS_NVIDIA_NCU_PATH:-}" ]]; then
  echo "Using Nsight Compute CLI: $DVFS_NVIDIA_NCU_PATH" >&2
fi

if [[ $NO_BUILD -eq 0 ]]; then
  make
fi

run_inner() {
  export PYTHONPATH="$REPO_ROOT"

  if [[ $INSTALL_PY_DEPS -eq 1 ]]; then
    if ! "$PYTHON_BIN" -c "import pynvml" >/dev/null 2>&1; then
      echo "Installing nvidia-ml-py for: $PYTHON_BIN" >&2
      "$PYTHON_BIN" -m pip install -q nvidia-ml-py
    fi
  elif ! "$PYTHON_BIN" -c "import pynvml" >/dev/null 2>&1; then
    echo "Missing pynvml (NVML). Install dependencies first, e.g.:" >&2
    echo "  $PYTHON_BIN -m pip install -r $REPO_ROOT/requirements.txt" >&2
    echo "Or re-run with --install-python-deps (not recommended for unattended use)." >&2
    exit 1
  fi

  local post_marker
  post_marker="$(mktemp "${TMPDIR:-/tmp}/dvfs_capture_scope.XXXXXX")"
  touch "$post_marker"
  trap 'rm -f "$post_marker"' RETURN

  OUT_ROOT="$("$PYTHON_BIN" -c 'import json,sys; p=sys.argv[1]; j=json.load(open(p,"r")); print(j.get("output",{}).get("out_dir","out"))' "$CONFIG_ABS")"
  OUT_ROOT="$REPO_ROOT/$OUT_ROOT"

  local sweep_extra=()
  if [[ $DRY_RUN -eq 1 ]]; then sweep_extra+=(--dry-run); fi
  if [[ -n "$GPU_LIST" ]]; then sweep_extra+=(--gpus "$GPU_LIST"); fi
  "$PYTHON_BIN" -m dvfs_nvidia.scripts.run_multi_gpu_sweep --config "$CONFIG_ABS" "${sweep_extra[@]}"

  if [[ $WITH_TRANSITIONS -eq 1 ]]; then
    local trans_extra=()
    if [[ -n "$GPU_LIST" ]]; then trans_extra+=(--gpus "$GPU_LIST"); fi
    "$PYTHON_BIN" -m dvfs_nvidia.scripts.run_multi_gpu_transition_experiment --config "$TRANSITION_CFG" "${trans_extra[@]}"

    if [[ -d "$OUT_ROOT" ]]; then
      while IFS= read -r -d '' d; do
        [[ -d "$d" ]] || continue
        "$PYTHON_BIN" -m dvfs_nvidia.scripts.analyze_transitions --out-dir "$d" >/dev/null || true
      done < <(find "$OUT_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'transition_experiment_*' -newer "$post_marker" -print0 2>/dev/null | LC_ALL=C sort -z)
    fi
  fi

  if [[ $NO_POST -eq 0 ]]; then
    if [[ -d "$OUT_ROOT" ]]; then
      while IFS= read -r -d '' d; do
        [[ -d "$d" ]] || continue
        "$PYTHON_BIN" -m dvfs_nvidia.scripts.build_device_perf_table --sweep-dir "$d" >/dev/null || true
        "$PYTHON_BIN" -m dvfs_nvidia.scripts.map_simulator_inputs --sweep-dir "$d" >/dev/null || true
      done < <(find "$OUT_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'sweep_*' -newer "$post_marker" -print0 2>/dev/null | LC_ALL=C sort -z)
    fi
  fi
}

if [[ $ELEVATE -eq 1 ]]; then
  if [[ -z "${SUDO_PASSWORD:-}" ]]; then
    echo "Elevated capture needs SUDO_PASSWORD in the environment, or use --no-sudo / ./run_capture_nopasswd.sh / ./run_capture_in_sudo.sh." >&2
    exit 1
  fi
  OUT_ROOT_REL="$("$PYTHON_BIN" -c 'import json,sys; j=json.load(open(sys.argv[1],"r")); print(j.get("output",{}).get("out_dir","out"))' "$CONFIG_ABS")"

  sudo_args=("$REPO_ROOT/run_capture.sh" "--no-sudo" "--config" "$CONFIG" "--no-build")
  if [[ -n "$GPU_LIST" ]]; then
    sudo_args+=("--gpus" "$GPU_LIST")
  fi
  if [[ $NO_POST -eq 1 ]]; then
    sudo_args+=("--no-post")
  fi
  if [[ $WITH_TRANSITIONS -eq 0 ]]; then
    sudo_args+=("--no-transitions")
  fi
  if [[ $DRY_RUN -eq 1 ]]; then
    sudo_args+=("--dry-run")
  fi
  if [[ $INSTALL_PY_DEPS -eq 1 ]]; then
    sudo_args+=("--install-python-deps")
  fi

  echo "$SUDO_PASSWORD" | sudo -SE -E env PYTHONPATH="$REPO_ROOT" SUDO_PASSWORD="$SUDO_PASSWORD" DVFS_NVIDIA_PYTHON="$PYTHON_BIN" \
    DVFS_NVIDIA_NCU_PATH="${DVFS_NVIDIA_NCU_PATH:-}" \
    DVFS_NVIDIA_TRANSITION_CONFIG="${DVFS_NVIDIA_TRANSITION_CONFIG:-}" \
    HOME="$(mktemp -d)" TMPDIR="$(mktemp -d)" \
    "${sudo_args[@]}"
  echo "$SUDO_PASSWORD" | sudo -SE -E chown -R "$(id -u):$(id -g)" "$REPO_ROOT/$OUT_ROOT_REL" 2>/dev/null || true
else
  run_inner
fi

echo "Done."
