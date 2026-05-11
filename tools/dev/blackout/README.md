# GPU frequency-change blackout (ongoing work)

This folder tracks **definitions and measurement approaches** for how long a GPU might be unable to perform useful compute (or how long to wait before trusting post-change behavior) when **scaling frequency** via driver controls (e.g. `nvidia-smi --lock-gpu-clocks`).

It is **not** a substitute for NVIDIA internal documentation; it aligns terminology with the `dvfs_nvidia` experiments and points to concrete next steps.

| Document | Purpose |
|----------|---------|
| [approaches.md](./approaches.md) | Definitions, candidate methods, trade-offs, and mapping to this repo |

Related code:

- `dvfs_nvidia/scripts/clock_transitions.py` — NVML-based settle time (telemetry stability, not blackout).
- `dvfs_nvidia/scripts/measure_reclock_overhead.py` — host-side lock command duration only.
