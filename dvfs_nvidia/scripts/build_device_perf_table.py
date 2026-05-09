#!/usr/bin/env python3
"""
Post-process a sweep run directory: aggregate results.csv into device_perf_by_sm.{json,csv}.

No GPU required. Does not perform simulator mapping (see map_simulator_inputs.py).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_results_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _parse_json_field(s: str | None) -> dict[str, Any]:
    if not s:
        return {}
    try:
        out = json.loads(s)
        return out if isinstance(out, dict) else {}
    except Exception:
        return {}


def _nvml_sm_mhz(nvml: dict[str, Any]) -> int | None:
    v = nvml.get("sm_clock_MHz")
    try:
        return int(v) if v is not None else None
    except Exception:
        return None


def _qc_row(
    *,
    target_sm: int,
    nvml_post: dict[str, Any],
    tolerance_mhz: int,
) -> dict[str, Any]:
    achieved = _nvml_sm_mhz(nvml_post)
    if achieved is None:
        return {"clock_qc": "no_nvml_post", "target_sm_MHz": target_sm, "achieved_sm_MHz": None}
    delta = abs(achieved - target_sm)
    if delta <= tolerance_mhz:
        return {
            "clock_qc": "ok",
            "target_sm_MHz": target_sm,
            "achieved_sm_MHz": achieved,
            "delta_MHz": delta,
        }
    return {
        "clock_qc": "mismatch",
        "target_sm_MHz": target_sm,
        "achieved_sm_MHz": achieved,
        "delta_MHz": delta,
    }


def build_table(
    rows: list[dict[str, str]],
    *,
    clock_tolerance_mhz: int = 25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Returns (flat_rows_one_per_benchmark_per_sm, metadata).
    """
    if not rows:
        return [], {"error": "empty results"}

    run_ids = {r.get("run_id", "") for r in rows}
    mem_vals = {int(float(r["mem_clock_MHz"])) for r in rows if r.get("mem_clock_MHz")}
    meta: dict[str, Any] = {
        "run_ids": sorted(run_ids),
        "mem_clock_MHz_values": sorted(mem_vals),
        "clock_tolerance_mhz": clock_tolerance_mhz,
    }
    if len(mem_vals) == 1:
        meta["fixed_mem_clock_MHz"] = next(iter(mem_vals))

    out_rows: list[dict[str, Any]] = []
    for r in rows:
        target_sm = int(float(r["gpu_clock_MHz"]))
        bench = r.get("benchmark", "")
        nv_post = _parse_json_field(r.get("nvml_post"))
        qc = _qc_row(target_sm=target_sm, nvml_post=nv_post, tolerance_mhz=clock_tolerance_mhz)
        bout = _parse_json_field(r.get("bench_out"))
        out_rows.append(
            {
                "run_id": r.get("run_id"),
                "gpu_uuid": r.get("gpu_uuid"),
                "benchmark": bench,
                "gpu_clock_MHz_target": target_sm,
                "mem_clock_MHz": int(float(r["mem_clock_MHz"])) if r.get("mem_clock_MHz") else None,
                "pcie_gen_cur": r.get("pcie_gen_cur"),
                "pcie_width_cur": r.get("pcie_width_cur"),
                "bench_out": bout,
                **qc,
            }
        )
    return out_rows, meta


def _cell(v: Any) -> str:
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    if v is None:
        return ""
    return str(v)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(v) for k, v in r.items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", type=Path, required=True, help="Sweep output directory with results.csv")
    ap.add_argument("--clock-tolerance-mhz", type=int, default=25)
    args = ap.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    results = sweep_dir / "results.csv"
    if not results.exists():
        raise SystemExit(f"Missing {results}")

    rows = _read_results_csv(results)
    table, meta = build_table(rows, clock_tolerance_mhz=args.clock_tolerance_mhz)

    bundle = {
        "schema_version": 1,
        "source_results_csv": str(results),
        "metadata": meta,
        "rows": table,
    }
    json_path = sweep_dir / "device_perf_by_sm.json"
    json_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    _write_csv(sweep_dir / "device_perf_by_sm.csv", table)
    print(f"Wrote {json_path} and device_perf_by_sm.csv ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
