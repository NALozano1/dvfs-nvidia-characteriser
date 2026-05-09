#!/usr/bin/env python3
"""
Run a sweep config on all GPUs concurrently on one node.

Design:
- One process per physical GPU index (0..N-1)
- Each worker sets CUDA_VISIBLE_DEVICES=<gpu_index> so the microbench binaries (which use device 0)
  target the intended GPU.
- Each worker keeps device.gpu_index=<gpu_index> so NVML and nvidia-smi calls are scoped with -i.

Usage:
  python3 -m dvfs_nvidia.scripts.run_multi_gpu_sweep --config config/sweep_comprehensive_capture.json
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--dry-run", action="store_true")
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
        # Also pass gpu_index into config via env var override pattern:
        # easiest: set DVFS_NVIDIA_GPU_INDEX and let sweep read it if present.
        env["DVFS_NVIDIA_GPU_INDEX"] = str(gi)
        cmd = [sys.executable, "-m", "dvfs_nvidia.scripts.sweep", "--config", str(cfg_path)]
        if args.dry_run:
            cmd.append("--dry-run")
        p = subprocess.Popen(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        procs.append((gi, p))
        print(f"launched gpu={gi} pid={p.pid} cmd={' '.join(cmd)}", flush=True)

    rc = 0
    for gi, p in procs:
        # Stream per-process output with a prefix to keep logs readable.
        assert p.stdout is not None
        for ln in p.stdout:
            sys.stdout.write(f"[gpu={gi}] {ln}")
        r = p.wait()
        if r != 0:
            rc = r if rc == 0 else rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

