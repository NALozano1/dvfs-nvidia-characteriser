# dvfs_nvidia

NVIDIA GPU DVFS characterization: sweep clocks, run microbenchmarks, capture Nsight Compute + telemetry, write a reproducible output tree.

More detail (script behavior, knobs): `dvfs_nvidia/scripts/README.md`

## Requirements (operator checklist)

- **NVIDIA driver** + `nvidia-smi` in `PATH`
- **CUDA toolkit** + `nvcc` (builds microbench binaries)
- **Python**: 3.9+
- **Nsight Compute (`ncu`)**: required for the default “comprehensive capture” config (profiling). If `ncu` is not available, use a config with profiling disabled.

## Install

```bash
cd dvfs_nvidia
python3 -m pip install -r requirements.txt
make
```

Python package versions are pinned in `requirements.txt`.

## Run (full capture: one command)

This is the intended end-to-end runner (build + multi-GPU sweep + transition experiment + post-process for the directories created in that invocation):

```bash
cd dvfs_nvidia
./run_capture.sh
```

Useful variants:
- **Already root**: `sudo -i` then `./run_capture_in_sudo.sh`
- **NOPASSWD sudo**: `./run_capture_nopasswd.sh`

Common flags (see `./run_capture.sh --help`):
- `--gpus 0,1` (select GPUs)
- `--config config/sweep_comprehensive_capture.json`
- `--dry-run` (no GPU work; validates plumbing)
- `--no-transitions` / `--no-post`

## Runtime + GPU requirements

- **Walltime**: budget **~12–13 hours** for the default full capture on a 2×GPU node (dominated by Nsight Compute).
- **GPUs**:
  - The main sweep can run with **1+ GPUs** (`--gpus ...`).
  - P2P sweep (below) needs **≥2 GPUs**.
- **Exclusivity**: treat the target GPUs as **exclusive** during capture (no other CUDA workloads) for stable clocks/counters and clean NCU reports.

## Permissions (closed environments / least privilege)

Clock locking/reset uses privileged `nvidia-smi` operations. In restricted environments, grant sudo only for these commands (per GPU index):

- **Lock clocks**:
  - `nvidia-smi -i <GPU_INDEX> --lock-gpu-clocks <MHz>,<MHz>`
  - `nvidia-smi -i <GPU_INDEX> --lock-memory-clocks <MHz>,<MHz>` (only if memory locking enabled)
- **Reset clocks**:
  - `nvidia-smi -i <GPU_INDEX> --reset-gpu-clocks`
  - `nvidia-smi -i <GPU_INDEX> --reset-memory-clocks`

Non-privileged queries typically do not need sudo:
- `nvidia-smi -L`
- `nvidia-smi -i <GPU_INDEX> -q -d SUPPORTED_CLOCKS`

Sudoers templates and headless patterns: `HEADLESS_RUN.md`

## Where resets happen (and what to do if a run dies)

- **Automatic cleanup**: `dvfs_nvidia/scripts/sweep.py` performs clock reset in `finally:` (calls `reset_gpu_mem()`).
- **Manual recovery** (if a run is killed hard): run the reset commands above with sudo.

## Outputs

- Outputs go under `out_<name>/` at repo root (default: `out_comprehensive_capture/`).
- Each worker writes its own sweep directory, plus logs and manifests. Key files:
  - `run.log` (append-only)
  - `results.csv` (rewritten periodically if `output.incremental_persist_every != 0`)
  - `manifests/*_progress.json` (checkpoint/progress)
  - `metrics_long.parquet` (incremental) and `metrics_agg.*` (written at sweep end)
  - `ncu-reports/` (if profiling enabled)

Generated outputs (`out_*`, `analysis/**/out/`) are gitignored.

## Optional: coordinated GPU↔GPU P2P sweep

The main multi-GPU sweep isolates workers with `CUDA_VISIBLE_DEVICES=<i>`, so a multi-GPU benchmark like P2P copy will skip. Use the coordinated runner to measure P2P bandwidth vs SM clock:

```bash
cd dvfs_nvidia
PYTHONPATH="$PWD" sudo -E python3 -m dvfs_nvidia.scripts.run_p2p_frequency_sweep \
  --config config/sweep_comprehensive_capture.json \
  --gpus 0,1 \
  --use-sudo-locking
```

## Analysis / plotting (offline)

```bash
cd dvfs_nvidia
python3 tools/analysis/plot_all_outputs.py \
  --repo-root "$PWD" \
  --out-dir analysis/all_plots/out \
  --sweep-dir out_comprehensive_capture/sweep_... \
  --sweep-dir out_comprehensive_capture/sweep_...
```

- Panels land in:
  - `analysis/.../out/panels/png/`
  - `analysis/.../out/panels/pdf/`

To include P2P data, add `--p2p-csv <.../p2p_results.csv>`.
