#!/usr/bin/env python3
"""Offline QA: sanity-check sweep results.csv, optional NCU parquets, and manifests.

Does not require a GPU.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Stripped basename -> required numeric or string keys in bench_out (after strip prefix).
BENCH_PRIMARY_METRICS: dict[str, tuple[str, ...]] = {
    "fp32_fma": ("flops_s",),
    "fp64_fma": ("flops_s",),
    "int32_mad": ("ops_s",),
    "int64_ops": ("ops_s",),
    "sfu_ops": ("ops_s",),
    "atomic_bw": ("ops_s",),
    "shmem_bw_stride": ("bw_GBs_est",),
    "mem_bw": ("bw_GBs_est",),
    "mem_read_only": ("bw_GBs_est",),
    "mem_write_only": ("bw_GBs_est",),
    "memcpy_d2d": ("bw_GBs",),
    "tensor_gemm": ("flops_s",),
    "io_h2d_d2h": ("h2d_GBs", "d2h_GBs"),
    "launch_latency": ("launch_latency_us",),
}


def _strip_probe_prefix(name: str) -> str:
    p = "per_freq_probe:"
    if name.startswith(p):
        return name[len(p) :]
    return name


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _parse_json_cell(s: str | None, *, label: str) -> dict[str, Any]:
    raw = (s or "").strip()
    if not raw:
        raise ValueError(f"empty_json:{label}")
    out = json.loads(raw)
    if not isinstance(out, dict):
        raise ValueError(f"not_object:{label}")
    return out


def verify_results_csv(path: Path) -> list[str]:
    errors: list[str] = []
    rows = _read_csv(path)
    if not rows:
        return [f"No rows in {path}"]

    required_cols = (
        "run_id",
        "gpu_uuid",
        "benchmark",
        "gpu_clock_MHz",
        "mem_clock_MHz",
        "nvml_pre",
        "nvml_post",
        "bench_out",
        "transition_on_lock",
        "health_pre",
    )
    for c in required_cols:
        if c not in rows[0]:
            errors.append(f"missing_csv_column:{c}")

    by_freq_bench: dict[tuple[int, int, str], list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        try:
            sm = int(float(r["gpu_clock_MHz"]))
            mem = int(float(r["mem_clock_MHz"]))
        except Exception as e:
            errors.append(f"row{i}:bad_frequency:{e!s}")
            continue
        tag = r.get("benchmark", "")
        bn = _strip_probe_prefix(tag)
        by_freq_bench[(sm, mem, tag)].append(i)

        try:
            bo = _parse_json_cell(r.get("bench_out"), label=f"row{i}.bench_out")
        except ValueError as e:
            errors.append(f"row{i}:{e}")
            continue

        status = bo.get("status")
        if status not in (None, "ok"):
            if bn == "io_p2p" and status == "skipped":
                pass
            elif status == "dry_run":
                # Dry-run sweeps intentionally don't execute benchmarks, so primary metric keys
                # may be absent. Treat as non-fatal for offline QA.
                pass
            else:
                errors.append(f"row{i}:bench_status:{status}:{tag}")

        if bn == "io_p2p":
            if bo.get("status") != "ok":
                continue
            if bo.get("bw_GBs") is None and bo.get("bytes_per_s") is None:
                errors.append(f"row{i}:io_p2p:ok_but_no_bandwidth_key")
            continue

        reqs = BENCH_PRIMARY_METRICS.get(bn)
        if reqs:
            for k in reqs:
                if k not in bo:
                    if status == "dry_run":
                        continue
                    errors.append(f"row{i}:missing_metric:{bn}:{k}")
                    continue
                v = bo[k]
                if isinstance(v, (list, tuple)):
                    continue
                if isinstance(v, (int, float)) and v == v:
                    continue
                errors.append(f"row{i}:bad_metric_value:{bn}:{k}={v!r}")

        try:
            np = _parse_json_cell(r.get("nvml_post"), label=f"row{i}.nvml_post")
        except ValueError as e:
            errors.append(f"row{i}:{e}")
            continue
        if np.get("sm_clock_MHz") is None:
            errors.append(f"row{i}:nvml_post_missing_sm_clock_MHz")

    # Duplicates (same freq + same stripped benchmark base)
    dupes = [(k, v) for k, v in by_freq_bench.items() if len(v) > 1]
    for (sm, mem, bn), idxs in sorted(dupes)[:50]:
        errors.append(f"duplicate_rows:sm={sm} mem={mem} bench={bn} rows={idxs}")
    if len(dupes) > 50:
        errors.append(f"duplicate_rows:total_groups={len(dupes)} (truncated listings)")

    return errors


def verify_parquet_metrics(path: Path, *, pq_mod: Any) -> list[str]:
    if pq_mod is None:
        return []

    if not path.is_file():
        return []

    t = pq_mod.read_table(path, columns=None)
    n = t.num_rows
    if n == 0:
        return [f"{path}:empty_parquet"]

    cols = set(t.column_names)
    if path.name == "metrics_agg.parquet":
        req = {"benchmark", "metric_name", "value_mean"}
    else:
        req = {"benchmark", "metric_name", "metric_value"}
    missing = sorted(req - cols)
    if missing:
        return [f"{path}:missing_cols:{missing}"]

    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", type=Path, required=True)
    args = ap.parse_args()
    d = args.sweep_dir.resolve()
    csv_path = d / "results.csv"
    if not csv_path.is_file():
        print(f"MISSING {csv_path}")
        return 2

    all_err = verify_results_csv(csv_path)

    pq_mod = None
    try:
        import pyarrow.parquet as pq_mod  # noqa: PLC0415
    except ImportError:
        print("(note) pyarrow missing: NCU .parquet files not checked.", file=sys.stderr)

    parquet_errs: list[str] = []
    for p in ("metrics_long.parquet", "metrics_agg.parquet"):
        parquet_errs.extend(verify_parquet_metrics(d / p, pq_mod=pq_mod))

    man = d / "manifests" / "device_props.json"
    if man.is_file():
        try:
            json.loads(man.read_text())
        except Exception as e:
            all_err.append(f"device_props.json:invalid_json:{e}")

    fatal = [*all_err, *parquet_errs]

    if fatal:
        print(f"FOUND {len(fatal)} issue(s) under {d}:")
        for e in fatal[:200]:
            print(f"  {e}")
        if len(fatal) > 200:
            print(f"  ... and {len(fatal) - 200} more")
        return 1

    print(f"OK sweep outputs under {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
