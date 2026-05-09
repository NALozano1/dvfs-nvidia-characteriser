# Headless / logoff-safe runs

Long DVFS sweeps can run for hours. To keep them running after you disconnect, use one of the options below.

## Option A (recommended): `tmux`

Start a session:

```bash
tmux new -s dvfs
```

Run the startup-noise experiment (configs live under `config/archive/`):

```bash
cd /path/to/dvfs_nvidia
make
PYTHONPATH="$PWD" python3 -m dvfs_nvidia.scripts.startup_noise_experiment \
  --config config/archive/startup_noise_experiment_full.json
```

Detach: press `Ctrl-b` then `d`.

Reattach later:

```bash
tmux attach -t dvfs
```

## Option B: `nohup` + `disown`

```bash
cd /path/to/dvfs_nvidia
make
mkdir -p out_startup_noise_experiment_full
nohup bash -lc 'cd /path/to/dvfs_nvidia && PYTHONPATH="$PWD" python3 -m dvfs_nvidia.scripts.startup_noise_experiment --config config/archive/startup_noise_experiment_full.json' \
  > out_startup_noise_experiment_full/run.log 2>&1 &
disown
```

(`out_startup_noise_experiment_full/` is gitignored once created; create it first or point the log elsewhere.)

## Important: sudo / non-interactive clock locking

If clock locking requires a sudo password prompt, headless runs will stall waiting for input.

You have three practical choices:

1. Run as root (if appropriate for your environment), **or**
2. Configure **NOPASSWD** for the specific `nvidia-smi` subcommands used for clock locking/reset, **or**
3. Run without locking (not recommended for DVFS studies).

For NOPASSWD, add a sudoers rule that allows only the needed commands, e.g. (illustrative only):

```
youruser ALL=(root) NOPASSWD: /usr/bin/nvidia-smi --lock-gpu-clocks *, /usr/bin/nvidia-smi --reset-gpu-clocks, /usr/bin/nvidia-smi --reset-memory-clocks
```

Be careful: sudoers changes affect system security.

For the bundled capture runner, prefer `./run_capture_nopasswd.sh` when NOPASSWD is configured, or export `SUDO_PASSWORD` for `./run_capture.sh` (never log or commit the value).
