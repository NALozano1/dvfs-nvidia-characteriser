#!/usr/bin/env python3
"""
Measure what we can from userspace about "frequency change overhead".

Important distinction (see module docstring in clock_transitions.py and your CSVs):

  * settle_time_ms  = time until NVML *reports* the target SM clock for K consecutive
                      polls. This is NOT documented as "the GPU cannot run CUDA kernels".

  * This script measures:
      - lock_cmd_ms   = wall time until `nvidia-smi --lock-gpu-clocks` exits (the thread
                        that runs it is blocked for this long).

  To estimate "cannot compute" you need a GPU-resident experiment (not implemented here):
  e.g. a CUDA process that timestamps kernel completions while another process issues locks,
  and look for gaps / launch errors. NVML utilization sampling is too coarse and indirect.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time


def time_lock(smi: str, lo: int, hi: int, use_sudo: bool) -> tuple[int, float, str]:
    cmd = (["sudo", smi] if use_sudo else [smi]) + ["--lock-gpu-clocks", f"{lo},{hi}"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    err = (p.stderr or "").strip()
    return p.returncode, dt_ms, err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smi", default="nvidia-smi")
    ap.add_argument("--from-mhz", type=int, default=210)
    ap.add_argument("--to-mhz", type=int, default=255)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--sudo", action="store_true", help="Run nvidia-smi under sudo (same as experiments)")
    args = ap.parse_args()

    times_a: list[float] = []
    times_b: list[float] = []
    for i in range(args.reps):
        code_a, ms_a, err_a = time_lock(args.smi, args.from_mhz, args.from_mhz, args.sudo)
        code_b, ms_b, err_b = time_lock(args.smi, args.to_mhz, args.to_mhz, args.sudo)
        times_a.append(ms_a)
        times_b.append(ms_b)
        if code_a != 0 or code_b != 0:
            print(f"rep {i}: codes {code_a}/{code_b}", file=sys.stderr)
            if err_a:
                print(err_a[:400], file=sys.stderr)
            if err_b:
                print(err_b[:400], file=sys.stderr)

    def summarize(name: str, xs: list[float]) -> None:
        if not xs:
            return
        print(
            f"{name}: n={len(xs)}  mean_ms={statistics.mean(xs):.2f}  "
            f"stdev_ms={statistics.pstdev(xs):.2f}  min_ms={min(xs):.2f}  max_ms={max(xs):.2f}"
        )

    print("--- Host thread time until `nvidia-smi --lock-gpu-clocks` returns ---")
    summarize(f"lock to {args.from_mhz} MHz", times_a)
    summarize(f"lock to {args.to_mhz} MHz", times_b)
    print()
    print(
        "Interpretation: this is only how long the *lock command* blocks the caller.\n"
        "It is not the same as settle_time_ms (NVML stability) and not a proof of GPU compute blackout."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
