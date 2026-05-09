from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .util import run_cmd


def run_interference_pair(
    *,
    bin_dir: Path,
    compute_bench: str = "fp32_fma",
    latency_bench: str = "launch_latency",
    duration_s: float = 5.0,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Best-effort two-process interference probe:
      - process A: compute-heavy kernel loop (via existing benchmark)
      - process B: measures launch latency

    This does NOT try to be perfect; it gives a repeatable 'jitter under contention' signal.
    """
    env2 = dict(os.environ)
    if env:
        env2.update(env)

    compute_exe = bin_dir / compute_bench
    latency_exe = bin_dir / latency_bench

    # Launch compute process; we just let it run (it will exit after its fixed workload).
    # For longer durations, you can adjust the benchmark iters in config later.
    pA = subprocess.Popen([str(compute_exe), "--warmup", "0", "--iters", str(1 << 22)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env2)
    time.sleep(0.1)

    t0 = time.time()
    samples: list[float] = []
    while time.time() - t0 < duration_s:
        p = run_cmd([str(latency_exe), "--warmup", "0", "--launches", "2000"], check=True, env=env2)
        try:
            out = json.loads(p.stdout.strip())
            if "launch_latency_us" in out:
                samples.append(float(out["launch_latency_us"]))
        except Exception:
            pass

    try:
        pA.terminate()
    except Exception:
        pass
    try:
        pA.wait(timeout=1.0)
    except Exception:
        try:
            pA.kill()
        except Exception:
            pass

    if not samples:
        return {"status": "no_samples"}

    samples_sorted = sorted(samples)
    def pct(pct_: float) -> float:
        if not samples_sorted:
            return float("nan")
        k = int(round((pct_ / 100.0) * (len(samples_sorted) - 1)))
        return float(samples_sorted[max(0, min(k, len(samples_sorted) - 1))])

    return {
        "status": "ok",
        "n": len(samples),
        "latency_p50_us": pct(50),
        "latency_p90_us": pct(90),
        "latency_p99_us": pct(99),
        "latency_min_us": float(samples_sorted[0]),
        "latency_max_us": float(samples_sorted[-1]),
    }

