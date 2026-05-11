#!/usr/bin/env python3
"""
Analyze sweep results.csv and produce frequency curves + I/O checks.

Outputs (under --out-dir):
  - curves_long.csv: long-form per-(gpu, sm_clock, benchmark) metrics (parsed from bench_out)
  - summary_by_benchmark.csv: aggregate across GPUs (mean/std) per sm_clock and benchmark
  - plots/*.png: selected curves (compute + memory + I/O)
  - README.md: short textual summary
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRIC_CANDIDATES: dict[str, list[str]] = {
    # compute-ish
    "fp32_fma": ["flops_s"],
    "fp64_fma": ["flops_s"],
    "tensor_gemm": ["flops_s"],
    "int32_mad": ["ops_s"],
    "int64_ops": ["ops_s"],
    "sfu_ops": ["ops_s"],
    "atomic_bw": ["ops_s"],
    # memory-ish
    "mem_bw": ["bw_GBs_est", "bw_GBs", "bytes_per_s"],
    "mem_read_only": ["bw_GBs_est", "bw_GBs", "bytes_per_s"],
    "mem_write_only": ["bw_GBs_est", "bw_GBs", "bytes_per_s"],
    "shmem_bw_stride": ["bw_GBs_est", "bw_GBs", "bytes_per_s"],
    "memcpy_d2d": ["bw_GBs", "bytes_per_s"],
    # I/O
    "io_h2d_d2h": ["h2d_GBs", "d2h_GBs", "h2d_bytes_per_s", "d2h_bytes_per_s"],
    "io_p2p": ["bw_GBs", "bytes_per_s"],
    "launch_latency": ["launch_latency_us"],
}


def _strip_probe_prefix(name: str) -> str:
    for p in ("per_freq_probe:", "per_freq:", "probe:"):
        if name.startswith(p):
            return name[len(p) :]
    return name


def _safe_num(x):
    if x is None:
        return math.nan
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(x)
    except Exception:
        return math.nan


def _extract_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        bo = {}
        try:
            bo = json.loads(r["bench_out"]) if isinstance(r["bench_out"], str) else {}
        except Exception:
            bo = {}
        bn_raw = str(r["benchmark"])
        bn = _strip_probe_prefix(bn_raw)
        metric_keys = METRIC_CANDIDATES.get(bn, [])
        out = {
            "run_id": r.get("run_id"),
            "gpu_uuid": r.get("gpu_uuid"),
            "sweep_pass": r.get("sweep_pass"),
            "benchmark_raw": bn_raw,
            "benchmark": bn,
            "gpu_clock_MHz": int(float(r["gpu_clock_MHz"])),
            "mem_clock_MHz": int(float(r["mem_clock_MHz"])),
            "pcie_gen_cur": r.get("pcie_gen_cur"),
            "pcie_width_cur": r.get("pcie_width_cur"),
            "bench_status": bo.get("status", "ok"),
        }
        # Promote candidate metrics
        for k in metric_keys:
            if k in bo:
                out[k] = _safe_num(bo.get(k))
        # Convenience normalization: bytes/s -> GB/s when present
        if "bytes_per_s" in bo and "bw_GBs" not in out and "bw_GBs_est" not in out:
            out["bw_GBs"] = _safe_num(bo.get("bytes_per_s")) / 1e9
        if "h2d_bytes_per_s" in bo and "h2d_GBs" not in out:
            out["h2d_GBs"] = _safe_num(bo.get("h2d_bytes_per_s")) / 1e9
        if "d2h_bytes_per_s" in bo and "d2h_GBs" not in out:
            out["d2h_GBs"] = _safe_num(bo.get("d2h_bytes_per_s")) / 1e9
        rows.append(out)
    return pd.DataFrame(rows)


def _plot_curve(df: pd.DataFrame, *, benchmark: str, metric: str, out_png: Path) -> None:
    sub = df[(df["benchmark"] == benchmark) & (df[metric].notna())].copy()
    if sub.empty:
        return
    # Aggregate across GPUs if multiple
    agg = (
        sub.groupby(["gpu_clock_MHz"], as_index=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean", "std": "std", "count": "n"})
    )
    x = agg["gpu_clock_MHz"].to_numpy()
    y = agg["mean"].to_numpy()
    yerr = agg["std"].to_numpy()

    plt.figure(figsize=(7.5, 4.0))
    plt.plot(x, y, marker="o", linewidth=1.5)
    if (yerr == yerr).any():
        plt.fill_between(x, y - yerr, y + yerr, alpha=0.2)
    plt.gca().invert_xaxis()  # down-sweep: max->min looks natural left->right if inverted
    plt.grid(True, alpha=0.25)
    plt.title(f"{benchmark}: {metric} vs SM clock")
    plt.xlabel("SM clock (MHz)")
    plt.ylabel(metric)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--sweep-csv",
        type=Path,
        action="append",
        required=True,
        help="Path to sweep results.csv (repeatable for multi-GPU)",
    )
    args = ap.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    for p in args.sweep_csv:
        df = pd.read_csv(p)
        df["__source_csv"] = str(p)
        dfs.append(df)
    raw = pd.concat(dfs, ignore_index=True)

    curves = _extract_metrics(raw)
    curves_path = out_dir / "curves_long.csv"
    curves.to_csv(curves_path, index=False)

    # Summary: per benchmark + clock, aggregate over GPUs
    metric_cols = sorted({c for c in curves.columns if c.endswith("_s") or c.endswith("_GBs") or c.endswith("_us") or c in ("bw_GBs", "bw_GBs_est", "h2d_GBs", "d2h_GBs")})
    group_cols = ["benchmark", "gpu_clock_MHz", "mem_clock_MHz"]
    if metric_cols:
        summary = curves[group_cols + metric_cols].groupby(group_cols, as_index=False).agg(["mean", "std", "count"])
        # Flatten columns
        summary.columns = [
            "_".join([c for c in col if c]).rstrip("_") if isinstance(col, tuple) else str(col) for col in summary.columns
        ]
    else:
        # e.g. dry-run sweeps: no numeric metrics available
        summary = curves[group_cols].drop_duplicates().sort_values(group_cols)
    summary_path = out_dir / "summary_by_benchmark.csv"
    summary.to_csv(summary_path, index=False)

    # Quick plots
    plots = out_dir / "plots"
    if metric_cols:
        for b, ks in METRIC_CANDIDATES.items():
            for k in ks:
                if k in curves.columns:
                    _plot_curve(curves, benchmark=b, metric=k, out_png=plots / f"{b}__{k}.png")

    # Short text summary focused on I/O
    io = curves[curves["benchmark"].isin(["io_h2d_d2h", "io_p2p"])].copy()
    io_text = []
    if not io.empty:
        for b in ["io_h2d_d2h", "io_p2p"]:
            s = io[io["benchmark"] == b]
            if s.empty:
                continue
            # If a benchmark was skipped (e.g., io_p2p under per-GPU CUDA_VISIBLE_DEVICES),
            # avoid reporting bogus NaNs as a "curve".
            ok_s = s[s["bench_status"].isin(["ok", None, "None"])].copy()
            skip_s = s[~s.index.isin(ok_s.index)]

            cols = [c for c in ["bw_GBs", "h2d_GBs", "d2h_GBs", "launch_latency_us"] if c in s.columns]
            io_text.append(f"- {b}: rows={len(s)} clocks={sorted(s['gpu_clock_MHz'].unique(), reverse=True)}")
            if not skip_s.empty:
                # Keep this lightweight: just count skips.
                io_text.append(f"  - skipped_rows={len(skip_s)} (common cause: per-GPU isolation makes p2p unavailable)")
            for c in cols:
                if ok_s.empty or c not in ok_s.columns:
                    continue
                t = ok_s.groupby("gpu_clock_MHz")[c].mean().sort_index(ascending=False)
                if len(t) >= 2 and t.iloc[0] == t.iloc[0] and t.iloc[-1] == t.iloc[-1]:
                    io_text.append(
                        f"  - {c}: mean@max={t.iloc[0]:.3g} mean@min={t.iloc[-1]:.3g} (over available points)"
                    )
    else:
        io_text.append("- No I/O rows found in curves (unexpected).")

    readme = out_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Frequency curve quicklook",
                "",
                f"Inputs: {len(args.sweep_csv)} sweep CSV(s)",
                "",
                "## Files",
                "- `curves_long.csv`: parsed metrics per row",
                "- `summary_by_benchmark.csv`: aggregate mean/std/count across GPUs",
                "- `plots/`: per-benchmark curves",
                "",
                "## I/O quick summary",
                *io_text,
                "",
            ]
        )
        + "\n"
    )
    print(f"Wrote {curves_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote plots under {plots}")
    print(f"Wrote {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

