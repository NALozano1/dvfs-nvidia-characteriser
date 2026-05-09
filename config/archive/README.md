# Archived / advanced configs

Primary handoff configs stay in the parent `config/` directory:

- `sweep_comprehensive_capture.json` — default comprehensive capture (`run_capture.sh`)
- `transition_experiment_comprehensive.json` — transition phase (invoked by `run_capture.sh`)
- `sweep_overkill.json` — legacy filename kept for rename-compatibility tests; matches the comprehensive suite

The JSON files in **this** folder are optional experiments (smoke tests, bounded sweeps, NCU validation, startup-noise study, etc.). Point tools at them explicitly, for example:

```bash
python3 -m dvfs_nvidia.scripts.sweep --config config/archive/sweep_ncu_retry_smoke.json
```
