#!/usr/bin/env python3
"""
Offline post-processing: relate device_perf_by_sm.json + device_props.json to simulator calibration use-cases.

Reads only files under --sweep-dir (no GPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", type=Path, required=True)
    args = ap.parse_args()
    d = args.sweep_dir.resolve()

    perf_path = d / "device_perf_by_sm.json"
    if not perf_path.exists():
        raise SystemExit(f"Missing {perf_path}; run build_device_perf_table.py first")

    perf = _read_json(perf_path)
    dev_props_path = d / "manifests" / "device_props.json"
    dev_props: dict[str, Any] = {}
    if dev_props_path.exists():
        dev_props = _read_json(dev_props_path)

    manifest_paths = sorted((d / "manifests").glob("*.json"))
    manifest_paths = [p for p in manifest_paths if p.name != "device_props.json" and "_reset_" not in p.name]
    manifest: dict[str, Any] = {}
    if manifest_paths:
        manifest = _read_json(manifest_paths[0])

    mapping = {
        "schema_version": 1,
        "sweep_dir": str(d),
        "manifest_used": str(manifest_paths[0]) if manifest_paths else None,
        "structural_inputs": {
            "source": "device_props.json (cuda_device_query + nvidia_smi_query_json + nvml_snapshot)",
            "use_for": [
                "GPGPU-Sim / Accel-Sim structural knobs: SM count, warp size, regs/SM, shared mem, L2 size hints, PCI IDs",
            ],
            "present": bool(dev_props),
        },
        "frequency_throughput_inputs": {
            "source": "device_perf_by_sm.json rows[].bench_out + clock_qc",
            "benchmarks_documentation": {
                "fp32_fma": "FP32 FMA throughput; key: flops_s (FLOP/s)",
                "mem_bw": "Global streaming R+W; key: bw_GBs_est (GB/s)",
                "tensor_gemm": "FP16 half2 FMA-style; key: flops_s (not TC-native)",
                "io_h2d_d2h": "Pinned H2D/D2H; keys: h2d_GBs, d2h_GBs",
                "io_p2p": "Peer copy if multi-GPU; may be skipped",
                "launch_latency": "Empty-kernel launches; key: launch_latency_us (scalar or list from binary); multiproc JSON if present on main-loop rows",
            },
            "clock_qc": "Prefer rows with clock_qc=ok when tuning sim clocks to match hardware locks.",
        },
        "limitations": [
            "Mem clock not swept in this bundle; mem_bw reflects fixed mem domain only.",
            "Per-level L1/L2/DRAM cycle latencies are not inferred; set from docs / prior sim configs.",
        ],
        "row_count": len(perf.get("rows", [])),
    }
    out = d / "simulator_mapping.json"
    out.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
