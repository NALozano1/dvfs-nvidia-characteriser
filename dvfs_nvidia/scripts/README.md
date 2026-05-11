# Scripts

Python entrypoints live here: sweeps, multi-GPU wrappers, transitions, post-process. Repo overview: [`../../README.md`](../../README.md).

## Dependencies

Full list: [`../../requirements.txt`](../../requirements.txt)

```bash
cd /path/to/dvfs_nvidia
python3 -m pip install -r requirements.txt
```

Use the same Python for normal runs as for root/sudo runs. Not in `requirements.txt`: NVIDIA driver (`nvidia-smi`), CUDA/`nvcc` (builds benches). Default comprehensive config uses NCU heavily: **sections on every bench × clock**, and **`all_metrics` once per clock** on the per-frequency probe (see **`per_frequency_only`** in `sweep.py`). Have **`ncu`** on `PATH` or **`DVFS_NVIDIA_NCU_PATH`** set.

## Sudo and `nvidia-smi`

Config key: **`nvidia_smi_locking.use_sudo`**.

| `use_sudo` | What runs |
|------------|-----------|
| `true` | `sudo nvidia-smi …` lock + reset |
| `false` | `nvidia-smi …` without `sudo` — still needs rights to lock/reset (often fails with exit **4** if not) |

How to run the shell wrappers (repo root):

- **`run_capture.sh`** — default; needs **`SUDO_PASSWORD`** in env for `sudo -S`.
- **`run_capture_nopasswd.sh`** — `sudo -n`; needs NOPASSWD for those `nvidia-smi` lines (snippet in [`../../HEADLESS_RUN.md`](../../HEADLESS_RUN.md)).
- **`run_capture_in_sudo.sh`** — you are already root.
- **`run_capture.sh --no-sudo`** — skip sudo in the wrapper; only if locking is off or your user can lock clocks.

Locks with default comprehensive configs roughly need:

```
nvidia-smi -i <i> --lock-gpu-clocks <MHz>,<MHz>
nvidia-smi -i <i> --lock-memory-clocks …
nvidia-smi -i <i> --reset-gpu-clocks
nvidia-smi -i <i> --reset-memory-clocks
```

Do not commit passwords.

## What calls what

| You run | It runs |
|---------|---------|
| [`run_capture.sh`](../../run_capture.sh) | `make`, multi-GPU sweep, multi-GPU transition, post steps |
| `python3 -m dvfs_nvidia.scripts.run_multi_gpu_sweep --config …` | one `sweep` per GPU with `CUDA_VISIBLE_DEVICES` / `DVFS_NVIDIA_GPU_INDEX` |
| `python3 -m dvfs_nvidia.scripts.run_multi_gpu_transition_experiment --config …` | one `run_transition_experiment` per GPU, same env pattern |

Single-GPU: `dvfs_nvidia.scripts.sweep`, `dvfs_nvidia.scripts.run_transition_experiment`.

### Note on `io_p2p` under multi-GPU wrappers

The per-GPU multi-process sweep wrapper sets `CUDA_VISIBLE_DEVICES=<i>`, so each worker only sees **one** GPU.
That means the `io_p2p` microbench will (correctly) emit `status=skipped` / `reason=need_multi_gpu`.

If you want an actual **P2P bandwidth vs SM clock** curve, use the coordinated runner:

```bash
PYTHONPATH="$PWD" python3 -m dvfs_nvidia.scripts.run_p2p_frequency_sweep \
  --config config/sweep_comprehensive_capture.json --gpus 0,1 --use-sudo-locking
```

Light validation sweep knobs:

- `--max-points N`: run only the first `N` SM clock points (max→down)
- `--clock-step-MHz X`: override the configured `gpu_clock_step_MHz`
- `--out-dir NAME`: override `output.out_dir` (useful if the configured output root is root-owned)

All GPUs transitions:

```bash
cd /path/to/dvfs_nvidia
PYTHONPATH="$PWD" python3 -m dvfs_nvidia.scripts.run_multi_gpu_transition_experiment \
  --config config/transition_experiment_comprehensive.json
```

Subset: add `--gpus 0,1`.

**Config file location:** path must look like `<repo>/<folder>/<file>.json` so the code can find repo root (`parent.parent` of the config path). Putting only `/tmp/foo.json` breaks paths.

**Mid-run persists:** **`sweep.py`** rewrites **`results.csv`**, **`metrics_long`**, **`metrics_failures`** on a cadence (**`output.incremental_persist_every`**, benchmarks completed; probes and **`ncu_per_frequency`** flush as soon as that chunk finishes). Check **`manifests/<run_id>_progress.json`** for last checkpoint. **`metrics_agg`** / **`peaks_hints`** still write once at sweep end. **`0`** turns incremental off. Automatic resume not implemented—the progress JSON is for monitoring / manual replay planning.

## Where clocks reset to driver default

Runs `finally:` so resets happen after normal exit or Python exceptions — not after `SIGKILL` / power loss.

**Sweep:** [`sweep.py`](sweep.py)

- **`reset_gpu_mem()`** (~lines 816–822): `--reset-gpu-clocks`, `--reset-memory-clocks`, with or without sudo per **`use_sudo_locking`**.
- End of **`main()`**, **`finally:`** (~1480–1512): logs `cleanup_start …` → calls **`reset_gpu_mem()`** (or wraps it when measuring reset settle).

```816:822:dvfs_nvidia/dvfs_nvidia/scripts/sweep.py
        def reset_gpu_mem() -> None:
            if use_sudo_locking:
                run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)
                run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-memory-clocks"], check=False)
            else:
                nvidia_smi.reset_gpu_clocks(gpu_index=gpu_index)
                nvidia_smi.reset_mem_clocks(gpu_index=gpu_index)
```

**Transition:** [`run_transition_experiment.py`](run_transition_experiment.py)

- **`apply_reset()`** (~229–235): same reset commands as above.
- **`finally:`** (~333–341): **`apply_reset()`** then nvml shutdown.

```229:235:dvfs_nvidia/dvfs_nvidia/scripts/run_transition_experiment.py
    def apply_reset() -> None:
        if use_sudo_locking:
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-memory-clocks"], check=False)
        else:
            nvidia_smi.reset_gpu_clocks(gpu_index=gpu_index)
            nvidia_smi.reset_mem_clocks(gpu_index=gpu_index)
```

Sweep **`run.log`**: lines **`cleanup_start reset_clocks`** and **`cleanup_done (reset attempted, nvml shutdown)`**.

**Stuck clocks after a hard kill:**

```bash
sudo nvidia-smi -i <i> --reset-gpu-clocks
sudo nvidia-smi -i <i> --reset-memory-clocks
```

Repeat per GPU index **`i`**.

## Extra configs / long sessions

[`../../config/archive/README.md`](../../config/archive/README.md) · [`../../HEADLESS_RUN.md`](../../HEADLESS_RUN.md)
