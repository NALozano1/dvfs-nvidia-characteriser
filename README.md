# dvfs_nvidia

Upstream: **[github.com/NALozano1/dvfs-nvidia-characteriser](https://github.com/NALozano1/dvfs-nvidia-characteriser)**

Reproducible NVIDIA GPU DVFS benchmarking/profiling workflow focused on **frequency scaling** (SM clocks; optional memory clock sweep) and **full-metric characterization**.

Scripts, clock reset locations, sudo/`nvidia-smi`: **[`dvfs_nvidia/scripts/README.md`](dvfs_nvidia/scripts/README.md)**. Packages: **[`requirements.txt`](requirements.txt)**.

This repo is designed to:

- Sweep **SM clock** from max→min in **100 MHz steps** (default).
- Keep **memory clock fixed at device default** by default; optionally sweep memory clocks.
- Capture **all Nsight Compute (`ncu`) metrics** that the installed tooling exposes (`ncu --query-metrics`), at **every frequency point**, with **≥5 trials** per metric batch.
- Capture NVML + DCGM telemetry and health counters alongside kernel metrics.
- Detect “knock-on effects” (PCIe link changes, throttling reasons, ECC/Xid, overlap changes, jitter) under DVFS.

## Prereqs

### System requirements

- **NVIDIA driver** with `nvidia-smi` available in `PATH`
- **CUDA Toolkit** with `nvcc` (used to build the microbench binaries under `src/bench/`)
- **Python**: 3.9+ recommended (repo has been exercised with 3.10)

### Profiler tools (default = model-oriented)

The default comprehensive config is tuned so you can **fit an analytical / simulator-style model**: separate *per-benchmark* roofline-style NCU from a *full metric sweep* that only scales with **SM frequency**, not with the number of microbenches.

| Mode | When it runs | Purpose |
|------|----------------|--------|
| **`ncu.exhaustive_sections`** (`true`) | Every benchmark × every locked SM clock (× `trials_per_batch`) | Stable section reports (Speed Of Light, memory, scheduler, …) per kernel and frequency for throughput / binding analysis. |
| **`ncu.all_metrics` + `per_frequency_only`** (`true`/`true`) | Once per locked frequency on **`ncu.per_frequency.benchmark`** (`fp32_fma`) | Builds the wide NCU metric set (batched / conflict-split) **along the DVFS axis** without repeating it for every microbench. |

**`trials_per_batch`** is **5** in the comprehensive config so section-based NCU rows aren’t single-shot noise.

To turn off profiling (e.g. CI / no Nsight install): set **`exhaustive_sections.enabled`** and **`all_metrics.enabled`** to **`false`**, and **`per_frequency.enabled`** to **`false`** in your JSON (or use a small config under `config/archive/`).

**Nsight Systems** (`nsys`) stays off by default (`nsys.enabled: false`).

### Python dependencies

Install from `requirements.txt` before running captures (including when using `sudo`, so the **same** interpreter can import `pynvml`):

```bash
cd dvfs_nvidia
python3 -m pip install -r requirements.txt
```

Optional: `./run_capture.sh --install-python-deps` will attempt a `pip install nvidia-ml-py` when `pynvml` is missing (off by default to avoid silent network installs).

Notes:

- **`pytest`** is listed for validating post-processing scripts locally.

### Nsight Compute path

Linux packages often install multiple versions under `/opt/nvidia/nsight-compute/<version>/ncu`. The runners export **`DVFS_NVIDIA_NCU_PATH`** automatically to the newest `ncu` found there unless you pin it yourself, for example:

```bash
export DVFS_NVIDIA_NCU_PATH=/opt/nvidia/nsight-compute/2025.3.1/ncu
```

## Third-party handoff: minimal tracked layout

Shipping or cloning should include **source and configs**, not sweep artifacts:

| Keep in VCS | Purpose |
|-------------|---------|
| `src/bench/` | CUDA microbenchmark sources |
| `dvfs_nvidia/` | Python package (`scripts`, etc.) |
| `config/sweep_comprehensive_capture.json` | Default sweep for `run_capture.sh` |
| `config/transition_experiment_comprehensive.json` | Transition phase (paired with capture runner) |
| `config/sweep_overkill.json` | Legacy alias of the comprehensive config (rename-compat tests) |
| `config/archive/` | Extra experiment JSON (smoke, NCU validation, startup-noise — see `config/archive/README.md`) |
| `run_capture.sh`, `run_capture_nopasswd.sh`, `run_capture_in_sudo.sh`, `run_elevated.sh`, `run_elevated.example.sh` | Runners |
| `Makefile`, `requirements.txt`, `tests/` | Build, deps, checks |
| `reports/` | Optional ad-hoc report regeneration scripts |

**Do not commit** sweep outputs (parquet/csv/logs/NCU blobs). They appear under **`out_<name>/`** at the repo root (for example **`out_comprehensive_capture/`** for the default config). Patterns like `out_*` are **gitignored**; remove old trees locally before zipping (`rm -rf out_*`), using **`sudo rm -rf out_*`** if prior elevated runs created root-owned files.

Capture logs saved **outside** this directory are intentionally not tracked; relocate or document them separately if needed.

## Quick start (manual sweep CLI)

1) Build benchmarks:

```bash
cd dvfs_nvidia
make
```

2) Run a sweep:

```bash
python3 -m dvfs_nvidia.scripts.sweep --config config/sweep_comprehensive_capture.json
```

Outputs land under **`out_<out_dir>/sweep_<timestamp>_…`** (derived from JSON `output.out_dir`). Typical artifacts include:

- `run.log`: append-only progress (includes **`incremental_persist_*`** lines during long captures)
- `results.csv`: summary rows (rewritten on a cadence when **`output.incremental_persist_every`** is **≠ 0** so crashes still leave usable CSV)
- `manifests/<run_id>_progress.json`: last checkpoint (**`work_done` / totals / row counts**)
- `metrics_long.parquet` (and/or csv): long-form metric store (also rewritten incrementally; **`metrics_agg` is written once at sweep end**)
- `ncu-reports/` (if profiling enabled)

## Single-runner for validation / handoff

Use one entrypoint:

```bash
./run_capture.sh
```

This builds benchmarks, runs the **full comprehensive multi-GPU sweep** (default config: `config/sweep_comprehensive_capture.json`), then (unless disabled) runs the paired transition experiment, and post-processes only sweep/transition directories **created during that invocation** (not every historic `sweep_*` folder).

“Smoke” / light validation sweeps are **separate optional commands** (e.g. for the P2P runner) and are **not** part of `run_capture.sh`.

Elevated variants:

- `./run_capture.sh`: uses **`SUDO_PASSWORD` from the environment** for non-interactive `sudo -S`. **Never commit passwords.**
- `./run_capture_nopasswd.sh`: **`sudo -n`** (NOPASSWD sudo required).
- `./run_capture_in_sudo.sh`: already root (`--no-sudo` only).
- `./run_elevated.sh`: convenience wrapper — same as `./run_capture.sh`.

Flags:

- `--dry-run` / `--no-transitions` / `--no-post` / `--gpus …` / `--config …`
- **`--install-python-deps`**: optional `pip install` when `pynvml` is missing.

**Paired configs / custom output root:** `run_capture.sh` normally reads **`config/sweep_comprehensive_capture.json`** plus **`config/transition_experiment_comprehensive.json`**, which share the same `output.out_dir`. To use different JSON paths (still with matching `output.out_dir`), set:

```bash
export DVFS_NVIDIA_TRANSITION_CONFIG=/path/to/your_transition.json
./run_capture.sh --config /path/to/your_sweep.json
```

Sweep resolves the repo root from the **`--config` path** (`dirname` twice). Paths must therefore look like **`<repo>/<subdir>/<file>.json`** (same layout as **`config/foo.json`**), not an arbitrary lone file outside the repo hierarchy.

Full capture **requires privileged clock locking** in normal configs (`lock_clocks=true`). Without `sudo`, `nvidia-smi --lock-gpu-clocks` fails (typically exit code **4**). Use **`./run_capture.sh`** with **`SUDO_PASSWORD`**, **`./run_capture_nopasswd.sh`** (NOPASSWD), or **`./run_capture_in_sudo.sh`**, unless you deliberately use configs that disable locking.

## Coordinated GPU↔GPU P2P sweep (optional)

The default multi-GPU sweep runs one process per GPU and sets `CUDA_VISIBLE_DEVICES=<i>` so each worker only sees one GPU. As a result, the `io_p2p` microbench will (correctly) self-skip with `reason=need_multi_gpu`.

To measure **actual P2P bandwidth vs SM clock**, use:

```bash
cd dvfs_nvidia
PYTHONPATH="$PWD" sudo -E python3 -m dvfs_nvidia.scripts.run_p2p_frequency_sweep \
  --config config/sweep_comprehensive_capture.json \
  --gpus 0,1 \
  --use-sudo-locking
```

For a light validation sweep:

```bash
PYTHONPATH="$PWD" sudo -E python3 -m dvfs_nvidia.scripts.run_p2p_frequency_sweep \
  --config config/sweep_comprehensive_capture.json \
  --out-dir out_p2p_smoke \
  --gpus 0,1 \
  --max-points 4 \
  --clock-step-MHz 400 \
  --bytes $((64<<20)) --warmup 2 --iters 10 \
  --use-sudo-locking
```

## Analysis / plotting (offline)

Generated analysis artifacts (plots/tables) live under `analysis/**/out/` and are **gitignored**. The scripts are tracked.

“Plot everything we have” for a given run:

```bash
cd dvfs_nvidia
python3 analysis/all_plots_20260509T170535Z/plot_all_outputs.py \
  --repo-root "$PWD" \
  --out-dir analysis/all_plots_20260509T170535Z/out \
  --sweep-dir out_comprehensive_capture/sweep_...GPU-... \
  --sweep-dir out_comprehensive_capture/sweep_...GPU-... \
  --transition-dir out_comprehensive_capture/transition_experiment_... \
  --transition-dir out_comprehensive_capture/transition_experiment_...
```

To include P2P sweep data in the I/O panel, add one or more `--p2p-csv` flags pointing at `p2p_results.csv`:

```bash
python3 analysis/all_plots_20260509T170535Z/plot_all_outputs.py \
  --repo-root "$PWD" \
  --out-dir analysis/all_plots_20260509T170535Z/out \
  --sweep-dir out_comprehensive_capture/sweep_... \
  --sweep-dir out_comprehensive_capture/sweep_... \
  --p2p-csv out_p2p_smoke/p2p_sweep_*/p2p_results.csv
```

Panel figures are copied under:
- `analysis/.../out/panels/png/`
- `analysis/.../out/panels/pdf/`

## Multi-GPU nodes (run all GPUs concurrently)

Design:

- Workers set `CUDA_VISIBLE_DEVICES=<gpu_index>` so benchmarks using device `0` land on the intended GPU.
- `nvidia-smi` usage is scoped with `-i <gpu_index>` for lock/reset/query.
- Each worker writes a distinct output subdirectory (hostname + GPU UUID).

```bash
python3 -m dvfs_nvidia.scripts.run_multi_gpu_sweep --config config/sweep_comprehensive_capture.json
python3 -m dvfs_nvidia.scripts.run_multi_gpu_sweep --config config/sweep_comprehensive_capture.json --gpus 0,1
```

## Safety

This tool locks clocks via `nvidia-smi`. Expect elevated temperatures/power.

- Ensure adequate cooling.
- Run on an otherwise-idle GPU.
- Sweeps attempt to reset clocks on exit (**Reset / cleanup behavior**).

## Reset / cleanup behavior

Clock state is touched during sweeps. Cleanup runs in **`dvfs_nvidia/scripts/sweep.py`** (see `finally:` / `reset_gpu_mem()`):

- `nvidia-smi --reset-gpu-clocks`
- `nvidia-smi --reset-memory-clocks`

If a run dies hard (SIGKILL, power loss), run the same commands manually with `sudo` if needed.

## Configuration pointers

Primary handoff configs live in **`config/`**; supplemental JSON is under **`config/archive/`**.

For field-level documentation, inspect `config/sweep_comprehensive_capture.json` — keys include **`sweep.gpu_clock_step_MHz`**, **`trials_per_batch`**, and NCU toggle blocks.

Rename compatibility:

- Prefer **`config/sweep_comprehensive_capture.json`**; **`config/sweep_overkill.json`** is the legacy filename retained for tooling/tests.

## Comprehensive microbench suite

Additional coverage microbenches (see comprehensive config **`benchmarks.list`**):

- `fp64_fma`, integer throughput proxies, SFU-heavy ops, atomics, shared-memory stride tests, memory-path variants, etc.

## Startup-noise isolation experiment (advanced)

Long-running startup-noise experiments use configs in **`config/archive/`**. After `make` (including `bin/transition_probe` if required by your workflow), run for example:

```bash
cd dvfs_nvidia
PYTHONPATH="$PWD" python3 -m dvfs_nvidia.scripts.startup_noise_experiment \
  --config config/archive/startup_noise_experiment.json
```

Outputs go to the `out_dir` named in that JSON (for example `out_startup_noise_experiment/`). See **`HEADLESS_RUN.md`** for `tmux`/`nohup` patterns with **archive** config paths.

## Optional report scripts

`reports/generate_report_artifacts.py` and related helpers expect local experiment output trees (for example under `out_startup_noise_experiment_full/`). They are not part of the default capture path.
