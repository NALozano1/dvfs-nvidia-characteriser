#!/usr/bin/env python3
"""
Verify a sweep output directory: expected row count and (benchmark × SM clock) coverage.

Usage:
  python3 -m dvfs_nvidia.scripts.verify_sweep_completeness --sweep-dir /path/to/sweep_.../
  python3 -m dvfs_nvidia.scripts.verify_sweep_completeness --sweep-dir /path/ --config config/archive/sweep_gpgpusim_calibration.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None, help="Optional: expected benchmarks list from JSON")
    args = ap.parse_args()
    d = args.sweep_dir.resolve()
    results = d / "results.csv"
    if not results.exists():
        print(f"FAIL: missing {results} (sweep not finished or crashed before persist)")
        return 2

    rows = list(csv.DictReader(results.open(newline="")))
    manifest_dir = d / "manifests"
    expected_benches: list[str] | None = None
    if args.config and args.config.exists():
        cfg = json.loads(args.config.read_text())
        expected_benches = list(cfg.get("benchmarks", {}).get("enabled", []))

    benches_in_cfg = set(expected_benches) if expected_benches else None
    by_sm: dict[int, set[str]] = defaultdict(set)
    mem_vals: set[int] = set()
    for r in rows:
        sm = int(float(r["gpu_clock_MHz"]))
        mem_vals.add(int(float(r["mem_clock_MHz"])))
        by_sm[sm].add(r.get("benchmark", ""))

    sm_list = sorted(by_sm.keys(), reverse=True)
    all_benches = sorted({r.get("benchmark", "") for r in rows})

    print(f"results.csv rows: {len(rows)}")
    print(f"unique SM MHz: {len(sm_list)} -> {sm_list}")
    print(f"mem_clock_MHz values: {sorted(mem_vals)}")
    print(f"benchmarks present: {all_benches}")

    ok = True
    if benches_in_cfg:
        missing_rows: list[str] = []
        for sm in sm_list:
            for b in sorted(benches_in_cfg):
                if b not in by_sm[sm]:
                    missing_rows.append(f"sm={sm} benchmark={b}")
        if missing_rows:
            ok = False
            print("FAIL: missing (sm, benchmark) pairs:")
            for m in missing_rows[:50]:
                print(f"  {m}")
            if len(missing_rows) > 50:
                print(f"  ... and {len(missing_rows) - 50} more")
        else:
            print(f"OK: all {len(benches_in_cfg)} configured benchmarks appear at each of {len(sm_list)} SM points.")

    if expected_benches and len(rows) != len(sm_list) * len(expected_benches) * len(mem_vals):
        exp = len(sm_list) * len(expected_benches) * max(len(mem_vals), 1)
        if len(rows) != exp:
            print(f"WARN: row count {len(rows)} != expected {exp} (sm × bench × mem)")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
