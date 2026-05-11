#!/usr/bin/env python3
"""
Run a coordinated P2P (GPU<->GPU) bandwidth sweep vs SM clock.

Why this exists:
- The multi-GPU sweep wrapper runs one process per GPU and sets CUDA_VISIBLE_DEVICES=<i>
  so each worker only "sees" one device. That makes the `io_p2p` microbench correctly
  self-skip with reason=need_multi_gpu.
- This script instead runs `bin/io_p2p` with *both* GPUs visible and locks *both* GPUs
  to the same SM clock so you can get an actual p2p_GBs curve.

Output:
  out_<out_dir>/p2p_sweep_<timestamp>_<host>_g0-1/p2p_results.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import nvidia_smi
from .util import ensure_dir, host_metadata, run_cmd, utc_now_compact


def _parse_gpu_list(s: str) -> list[int]:
    out = [int(x.strip()) for x in s.split(",") if x.strip() != ""]
    if len(out) < 2:
        raise ValueError("--gpus must include at least two GPU indices, e.g. 0,1")
    return out


def _compute_sm_sweep(*, supported: list[int], step: int, min_MHz: int | None, max_MHz: int | None) -> list[int]:
    if not supported:
        return []
    sm_min_v = min_MHz if min_MHz is not None else min(supported)
    sm_max_v = max_MHz if max_MHz is not None else max(supported)
    sm_list = sorted(set(int(x) for x in supported), reverse=True)

    sweep: list[int] = []
    cur = sm_max_v
    while cur >= sm_min_v:
        cands = [c for c in sm_list if c <= cur]
        if not cands:
            break
        chosen = cands[0]
        if chosen not in sweep:
            sweep.append(chosen)
        cur = chosen - step
    return sorted(set(sweep), reverse=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--gpus", default="0,1", help="Comma-separated GPU indices to measure P2P between (default: 0,1)")
    ap.add_argument(
        "--use-sudo-locking",
        action="store_true",
        help="Use sudo for nvidia-smi lock/reset commands (required on most systems)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Override config output.out_dir (useful when the configured out_dir is root-owned)",
    )
    ap.add_argument("--max-points", type=int, default=0, help="If >0, only run the first N SM clocks (from max down)")
    ap.add_argument(
        "--clock-step-MHz",
        type=int,
        default=0,
        help="Override sweep.gpu_clock_step_MHz (useful for a light validation sweep)",
    )
    ap.add_argument("--bytes", type=int, default=256 << 20, help="Bytes per transfer (default: 256MiB)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    cfg_path = args.config.resolve()
    cfg = json.loads(cfg_path.read_text())
    repo_root = cfg_path.parent.parent
    out_dir_name = str(args.out_dir) if args.out_dir else str(cfg.get("output", {}).get("out_dir", "out"))
    out_root = ensure_dir(repo_root / out_dir_name)

    gpus = _parse_gpu_list(args.gpus)
    src = gpus[0]
    dst = gpus[1]

    step = int(args.clock_step_MHz) if int(args.clock_step_MHz) > 0 else int(cfg.get("sweep", {}).get("gpu_clock_step_MHz", 200))
    min_MHz = cfg.get("sweep", {}).get("gpu_clock_min_MHz")
    max_MHz = cfg.get("sweep", {}).get("gpu_clock_max_MHz")
    min_MHz = int(min_MHz) if min_MHz is not None else None
    max_MHz = int(max_MHz) if max_MHz is not None else None

    supported_src = nvidia_smi.query_supported_sm_clocks_MHz(gpu_index=src)
    supported_dst = nvidia_smi.query_supported_sm_clocks_MHz(gpu_index=dst)
    supported = sorted(set(supported_src).intersection(supported_dst))
    sm_sweep = _compute_sm_sweep(supported=supported, step=step, min_MHz=min_MHz, max_MHz=max_MHz)
    if not sm_sweep:
        raise SystemExit("No intersecting supported SM clocks between the selected GPUs.")
    if args.max_points and int(args.max_points) > 0:
        sm_sweep = sm_sweep[: int(args.max_points)]

    # Fixed memory clock: pick the maximum supported on both GPUs (intersection for safety).
    mem_src = set(nvidia_smi.query_supported_mem_clocks_MHz(gpu_index=src))
    mem_dst = set(nvidia_smi.query_supported_mem_clocks_MHz(gpu_index=dst))
    mem_common = sorted(mem_src.intersection(mem_dst))
    mem_clock = max(mem_common) if mem_common else 0

    host = host_metadata()
    run_dir = ensure_dir(out_root / f"p2p_sweep_{utc_now_compact()}_{host.get('hostname','host')}_g{src}-{dst}")
    out_csv = run_dir / "p2p_results.csv"

    exe = (repo_root / "bin" / "io_p2p").resolve()
    if not exe.is_file():
        raise SystemExit(f"Missing {exe}. Build first: make -C {repo_root}")

    out_csv.write_text(
        "timestamp_utc,src_gpu,dst_gpu,sm_clock_MHz,mem_clock_MHz,status,reason,p2p_GBs,pcie_src_gen,pcie_src_width,pcie_dst_gen,pcie_dst_width\n"
    )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = f"{src},{dst}"

    def _smi_cmd(args2: list[str]) -> list[str]:
        return (["sudo", "nvidia-smi"] if args.use_sudo_locking else ["nvidia-smi"]) + args2

    try:
        # Lock memory on both first (best-effort).
        if mem_clock:
            for gi in (src, dst):
                try:
                    run_cmd(_smi_cmd(["-i", str(gi), "--lock-memory-clocks", f"{mem_clock},{mem_clock}"]), check=True)
                except Exception:
                    pass

        for sm in sm_sweep:
            # Lock both GPUs to the same SM clock.
            for gi in (src, dst):
                run_cmd(_smi_cmd(["-i", str(gi), "--lock-gpu-clocks", f"{sm},{sm}"]), check=True)

            pcie_src = nvidia_smi.query_pcie_link(gpu_index=src)
            pcie_dst = nvidia_smi.query_pcie_link(gpu_index=dst)

            cmd = [
                str(exe),
                "--src",
                "0",
                "--dst",
                "1",
                "--bytes",
                str(args.bytes),
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
            ]
            p = run_cmd(cmd, env=env, check=False)
            line = (p.stdout or "").strip().splitlines()[-1] if (p.stdout or "").strip() else ""

            status = "error"
            reason = ""
            p2p_gbs = ""
            try:
                j = json.loads(line) if line else {}
                status = str(j.get("status", "error"))
                reason = str(j.get("reason", "")) if j.get("reason") is not None else ""
                if j.get("p2p_GBs") is not None:
                    p2p_gbs = f"{float(j['p2p_GBs']):.6f}"
            except Exception:
                reason = f"bad_json_or_empty stdout_tail={line[:200]!r} stderr_tail={(p.stderr or '')[:200]!r}"

            with out_csv.open("a") as f:
                f.write(
                    f"{host.get('timestamp_utc','')},{src},{dst},{sm},{mem_clock},{status},{reason},{p2p_gbs},{pcie_src.get('pcie_gen_cur')},{pcie_src.get('pcie_width_cur')},{pcie_dst.get('pcie_gen_cur')},{pcie_dst.get('pcie_width_cur')}\n"
                )

    finally:
        # Best-effort reset.
        for gi in (src, dst):
            try:
                run_cmd(_smi_cmd(["-i", str(gi), "--reset-gpu-clocks"]), check=False)
                run_cmd(_smi_cmd(["-i", str(gi), "--reset-memory-clocks"]), check=False)
            except Exception:
                pass

    print(f"Wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

