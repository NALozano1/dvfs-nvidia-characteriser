#!/usr/bin/env python3
"""
Run the transition experiment on all GPUs concurrently on one node.

Design mirrors run_multi_gpu_sweep:
- One process per physical GPU index (0..N-1)
- Each worker sets CUDA_VISIBLE_DEVICES=<gpu_index> so CUDA benchmarks target the intended GPU
- Each worker sets DVFS_NVIDIA_GPU_INDEX=<gpu_index> so nvidia-smi/NVML are scoped with -i

Usage:
  python3 -m dvfs_nvidia.scripts.run_multi_gpu_transition_experiment --config config/transition_experiment_comprehensive.json
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .util import run_cmd, which


def _gpu_count() -> int:
    smi = which("nvidia-smi")
    if not smi:
        raise RuntimeError("nvidia-smi not found")
    out = run_cmd([smi, "-L"], check=True).stdout
    n = 0
    for ln in out.splitlines():
        if ln.strip().startswith("GPU "):
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--gpus", default=None, help="Comma-separated GPU indices to run (default: all)")
    args = ap.parse_args()

    cfg_path = args.config.resolve()
    if not cfg_path.exists():
        raise SystemExit(f"Missing config: {cfg_path}")

    n = _gpu_count()
    gpu_list = list(range(n))
    if args.gpus:
        gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip() != ""]

    procs: list[tuple[int, subprocess.Popen[str]]] = []
    for gi in gpu_list:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        env["DVFS_NVIDIA_GPU_INDEX"] = str(gi)
        cmd = [sys.executable, "-m", "dvfs_nvidia.scripts.run_transition_experiment", "--config", str(cfg_path)]
        p = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs.append((gi, p))
        print(f"launched gpu={gi} pid={p.pid} cmd={' '.join(cmd)}", flush=True)

    rc = 0
    for gi, p in procs:
        assert p.stdout is not None
        for ln in p.stdout:
            sys.stdout.write(f"[gpu={gi}] {ln}")
        r = p.wait()
        if r != 0:
            rc = r if rc == 0 else rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

