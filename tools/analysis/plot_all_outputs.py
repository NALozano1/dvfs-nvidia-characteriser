#!/usr/bin/env python3
"""
Generate publication-style plots from existing capture outputs.

Design goals ("academically viable"):
- Deterministic outputs (sorted x-axes, stable filenames)
- Clear labels + units + confidence depiction (mean ± std across GPUs)
- Records provenance (input paths, timestamps, git revision if available)
- Works offline (no GPU required)

Inputs expected:
- One or more sweep directories containing: results.csv, run.log, metrics_failures.csv (optional)
- One or more transition experiment directories containing: transition_agg.csv, transition_summary.csv (optional)

Outputs under --out-dir:
- figures_png/*.png and figures_pdf/*.pdf
- tables/*.csv (aggregates used for plotting)
- REPORT.md (what was plotted and from which inputs)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


def _git_rev(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True).strip()
        return out or None
    except Exception:
        return None


def _read_csv_big(path: Path) -> pd.DataFrame:
    # results.csv contains large JSON cells.
    import csv
    import sys

    try:
        csv.field_size_limit(sys.maxsize)
    except Exception:
        try:
            csv.field_size_limit(2**31 - 1)
        except Exception:
            pass
    return pd.read_csv(path)


def _strip_probe_prefix(name: str) -> str:
    for p in ("per_freq_probe:", "per_freq:", "probe:"):
        if name.startswith(p):
            return name[len(p) :]
    return name


def _safe_float(x) -> float:
    if x is None:
        return math.nan
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(x)
    except Exception:
        return math.nan


@dataclass(frozen=True)
class SweepInput:
    sweep_dir: Path
    results_csv: Path
    failures_csv: Path | None


def _load_sweep_results(sweeps: list[SweepInput]) -> pd.DataFrame:
    frames = []
    for s in sweeps:
        df = _read_csv_big(s.results_csv)
        df["sweep_dir"] = str(s.sweep_dir)
        df["benchmark_base"] = df["benchmark"].astype(str).map(_strip_probe_prefix)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _extract_nvml(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, r in df.iterrows():
        try:
            post = json.loads(r["nvml_post"]) if isinstance(r.get("nvml_post"), str) else {}
        except Exception:
            post = {}
        out.append(
            {
                "gpu_uuid": r.get("gpu_uuid"),
                "gpu_clock_MHz": int(float(r.get("gpu_clock_MHz"))),
                "mem_clock_MHz": int(float(r.get("mem_clock_MHz"))),
                "benchmark_base": r.get("benchmark_base"),
                "temperature_C": _safe_float(post.get("temperature_C")),
                "power_W": _safe_float(post.get("power_W")),
                "utilization_gpu_pct": _safe_float(post.get("utilization_gpu_pct")),
                "utilization_mem_pct": _safe_float(post.get("utilization_mem_pct")),
                "pstate": post.get("pstate"),
                "throttling_reasons": post.get("throttling_reasons"),
                "pcie_gen_cur": r.get("pcie_gen_cur"),
                "pcie_width_cur": r.get("pcie_width_cur"),
            }
        )
    return pd.DataFrame(out)


def _extract_bench_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse bench_out JSON and project common scalar metrics with units.
    """
    rows = []
    for _, r in df.iterrows():
        bo = {}
        try:
            bo = json.loads(r["bench_out"]) if isinstance(r.get("bench_out"), str) else {}
        except Exception:
            bo = {}
        bn = str(r.get("benchmark_base", ""))
        status = bo.get("status", "ok")
        rows.append(
            {
                "gpu_uuid": r.get("gpu_uuid"),
                "gpu_clock_MHz": int(float(r.get("gpu_clock_MHz"))),
                "mem_clock_MHz": int(float(r.get("mem_clock_MHz"))),
                "benchmark": bn,
                "status": status,
                # compute-like
                "flops_s": _safe_float(bo.get("flops_s")),
                "ops_s": _safe_float(bo.get("ops_s")),
                # memory / copy
                "bw_GBs_est": _safe_float(bo.get("bw_GBs_est")),
                "bw_GBs": _safe_float(bo.get("bw_GBs")),
                "bytes_per_s": _safe_float(bo.get("bytes_per_s")),
                # I/O
                "h2d_GBs": _safe_float(bo.get("h2d_GBs")),
                "d2h_GBs": _safe_float(bo.get("d2h_GBs")),
                "h2d_bytes_per_s": _safe_float(bo.get("h2d_bytes_per_s")),
                "d2h_bytes_per_s": _safe_float(bo.get("d2h_bytes_per_s")),
                # latency
                "launch_latency_us": _safe_float(bo.get("launch_latency_us")),
                # p2p microbench uses p2p_GBs when it runs
                "p2p_GBs": _safe_float(bo.get("p2p_GBs")),
                "reason": bo.get("reason", ""),
            }
        )
    out = pd.DataFrame(rows)
    # normalize bytes/s into GB/s when present
    out.loc[out["bw_GBs"].isna() & out["bytes_per_s"].notna(), "bw_GBs"] = out["bytes_per_s"] / 1e9
    out.loc[out["h2d_GBs"].isna() & out["h2d_bytes_per_s"].notna(), "h2d_GBs"] = out["h2d_bytes_per_s"] / 1e9
    out.loc[out["d2h_GBs"].isna() & out["d2h_bytes_per_s"].notna(), "d2h_GBs"] = out["d2h_bytes_per_s"] / 1e9
    return out


def _style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 240,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def _savefig(out_png: Path, out_pdf: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.savefig(out_pdf)
    plt.close()


def _plot_mean_std(
    df: pd.DataFrame, *, title: str, x: str, y: str, out_base: Path, ylabel: str, xlabel: str = "SM clock (MHz)"
) -> None:
    sub = df[df[y].notna()].copy()
    if sub.empty:
        return
    g = sub.groupby(x, as_index=False)[y].agg(["mean", "std", "count"]).reset_index()
    g = g.sort_values(x, ascending=False)
    xv = g[x].to_numpy()
    ym = g["mean"].to_numpy()
    ys = g["std"].to_numpy()

    plt.figure(figsize=(7.6, 4.2))
    plt.plot(xv, ym, marker="o", linewidth=1.6)
    if (ys == ys).any():
        plt.fill_between(xv, ym - ys, ym + ys, alpha=0.2)
    plt.gca().invert_xaxis()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    _savefig(out_base.with_suffix(".png"), out_base.with_suffix(".pdf"))


def _panel_curves(
    series: list[tuple[str, pd.DataFrame, str, str]],
    *,
    out_dir: Path,
    out_name: str,
    title: str,
    x_col: str = "gpu_clock_MHz",
    xlabel: str = "SM clock (MHz)",
    ncols: int = 2,
) -> None:
    """
    Make a multi-panel figure.

    series: list of (panel_title, df, y_col, y_label)
    Each panel shows mean ± std (across GPUs) vs SM clock.
    """
    # Filter out empty panels
    kept: list[tuple[str, pd.DataFrame, str, str]] = []
    for t, df, y, yl in series:
        if y in df.columns and df[df[y].notna()].shape[0] > 0:
            kept.append((t, df, y, yl))
    if not kept:
        return

    n = len(kept)
    ncols = max(1, int(ncols))
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(7.8 * ncols, 3.6 * nrows), squeeze=False)
    fig.suptitle(title, y=1.02)

    for i, (ptitle, df, y, yl) in enumerate(kept):
        ax = axes[i // ncols][i % ncols]
        sub = df[df[y].notna()].copy()
        g = sub.groupby(x_col, as_index=False)[y].agg(["mean", "std", "count"]).reset_index()
        g = g.sort_values(x_col, ascending=False)
        xv = g[x_col].to_numpy()
        ym = g["mean"].to_numpy()
        ys = g["std"].to_numpy()
        ax.plot(xv, ym, marker="o", linewidth=1.4)
        if (ys == ys).any():
            ax.fill_between(xv, ym - ys, ym + ys, alpha=0.2)
        ax.invert_xaxis()
        ax.set_title(ptitle)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.25)

    # Hide unused axes
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    out_png = out_dir / "figures_png" / f"{out_name}.png"
    out_pdf = out_dir / "figures_pdf" / f"{out_name}.pdf"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)


def _plot_failures(failures: pd.DataFrame, *, out_dir: Path) -> Path | None:
    if failures.empty:
        return None
    # Count failures per clock (aggregate over GPUs)
    f = failures.copy()
    f["gpu_clock_MHz"] = f["gpu_clock_MHz"].astype(int)
    g = f.groupby("gpu_clock_MHz", as_index=False).size().rename(columns={"size": "failure_rows"})
    g = g.sort_values("gpu_clock_MHz", ascending=False)
    tbl = out_dir / "tables" / "ncu_metric_failures_by_clock.csv"
    tbl.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(tbl, index=False)

    plt.figure(figsize=(7.6, 4.2))
    plt.plot(g["gpu_clock_MHz"], g["failure_rows"], marker="o", linewidth=1.6)
    plt.gca().invert_xaxis()
    plt.title("NCU metric capture failures vs SM clock")
    plt.xlabel("SM clock (MHz)")
    plt.ylabel("failure rows (count)")
    _savefig(out_dir / "figures_png" / "ncu_failures_by_clock.png", out_dir / "figures_pdf" / "ncu_failures_by_clock.pdf")
    return tbl


def _load_failures(sweeps: list[SweepInput]) -> pd.DataFrame:
    frames = []
    for s in sweeps:
        if s.failures_csv and s.failures_csv.is_file():
            df = pd.read_csv(s.failures_csv)
            df["sweep_dir"] = str(s.sweep_dir)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _load_transition_agg(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df["transition_dir"] = str(p.parent)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _plot_transition_agg(df: pd.DataFrame, *, out_dir: Path) -> list[Path]:
    if df.empty:
        return []
    out_paths: list[Path] = []
    # Plot mean settle time with CI for each (state, direction) across delta_MHz
    for (state, direction), sub in df.groupby(["state", "direction"], dropna=False):
        sub = sub.sort_values("delta_MHz")
        if "mean" not in sub.columns:
            continue
        plt.figure(figsize=(7.6, 4.2))
        plt.errorbar(
            sub["delta_MHz"],
            sub["mean"],
            yerr=sub.get("ci95_halfwidth"),
            marker="o",
            linewidth=1.4,
            capsize=3,
        )
        plt.title(f"Clock transition settle time vs delta (state={state}, dir={direction})")
        plt.xlabel("ΔSM clock (MHz)")
        plt.ylabel("settle time (ms) [mean ± 95% CI]")
        base = out_dir / "figures_png" / f"transition_settle_ms__{state}__{direction}"
        _savefig(base.with_suffix(".png"), (out_dir / "figures_pdf" / base.name).with_suffix(".pdf"))
        out_paths.append(base.with_suffix(".png"))
    return out_paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sweep-dir", type=Path, action="append", default=[], help="Sweep dir(s) containing results.csv")
    ap.add_argument("--transition-dir", type=Path, action="append", default=[], help="Transition dir(s) containing transition_agg.csv")
    ap.add_argument(
        "--p2p-csv",
        type=Path,
        action="append",
        default=[],
        help="Optional: one or more p2p_results.csv files from run_p2p_frequency_sweep.py",
    )
    args = ap.parse_args()

    _style()

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sweeps: list[SweepInput] = []
    for d in args.sweep_dir:
        dd = d.resolve()
        rcsv = dd / "results.csv"
        if not rcsv.is_file():
            raise SystemExit(f"Missing {rcsv}")
        fcsv = dd / "metrics_failures.csv"
        sweeps.append(SweepInput(dd, rcsv, fcsv if fcsv.is_file() else None))

    # Load and project
    raw = _load_sweep_results(sweeps)
    if raw.empty:
        raise SystemExit("No sweep results loaded.")

    nvml = _extract_nvml(raw)
    bench = _extract_bench_metrics(raw)
    failures = _load_failures(sweeps)

    # Tables for reuse
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    nvml.to_csv(out_dir / "tables" / "nvml_post_long.csv", index=False)
    bench.to_csv(out_dir / "tables" / "bench_metrics_long.csv", index=False)

    # Optional P2P results
    p2p_df = pd.DataFrame()
    if args.p2p_csv:
        frames = []
        for p in args.p2p_csv:
            pp = p.resolve()
            if not pp.is_file():
                raise SystemExit(f"Missing --p2p-csv file: {pp}")
            df = pd.read_csv(pp)
            df["p2p_csv"] = str(pp)
            frames.append(df)
        if frames:
            p2p_df = pd.concat(frames, ignore_index=True)
            # normalize types
            if "sm_clock_MHz" in p2p_df.columns:
                p2p_df["gpu_clock_MHz"] = p2p_df["sm_clock_MHz"].astype(int)
            if "p2p_GBs" in p2p_df.columns:
                p2p_df["p2p_GBs"] = pd.to_numeric(p2p_df["p2p_GBs"], errors="coerce")
            p2p_df.to_csv(out_dir / "tables" / "p2p_results_long.csv", index=False)

    # Plot NVML telemetry aggregated over benchmarks at each clock
    for metric, ylabel in [
        ("power_W", "Power (W)"),
        ("temperature_C", "Temperature (°C)"),
        ("utilization_gpu_pct", "GPU utilization (%)"),
        ("utilization_mem_pct", "Mem utilization (%)"),
    ]:
        _plot_mean_std(
            nvml,
            title=f"NVML post-sample {metric} vs SM clock (mean ± std across GPUs/benches)",
            x="gpu_clock_MHz",
            y=metric,
            out_base=out_dir / "figures_png" / f"nvml__{metric}",
            ylabel=ylabel,
        )

    # PCIe stability (mode of gen/width per clock)
    pcie = raw[["gpu_uuid", "gpu_clock_MHz", "pcie_gen_cur", "pcie_width_cur"]].copy()
    pcie["gpu_clock_MHz"] = pcie["gpu_clock_MHz"].astype(int)
    # Plot fraction of rows that are at each gen/width per clock (simple heatmap-ish as stacked bars would be noisy here).
    pcie_tbl = (
        pcie.groupby(["gpu_clock_MHz", "pcie_gen_cur", "pcie_width_cur"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    pcie_tbl.to_csv(out_dir / "tables" / "pcie_link_counts.csv", index=False)

    # Core benchmark curves: pick the most meaningful metric per benchmark.
    ok_bench = bench[bench["status"].isin(["ok", None, "None"])].copy()

    # Single-figure panels (grouped by underlying metric type)
    _panel_curves(
        [
            ("FP32 FMA throughput", ok_bench[ok_bench["benchmark"] == "fp32_fma"], "flops_s", "Throughput (FLOP/s)"),
            ("FP64 FMA throughput", ok_bench[ok_bench["benchmark"] == "fp64_fma"], "flops_s", "Throughput (FLOP/s)"),
            ("Tensor GEMM throughput", ok_bench[ok_bench["benchmark"] == "tensor_gemm"], "flops_s", "Throughput (FLOP/s)"),
            ("Int32 MAD throughput", ok_bench[ok_bench["benchmark"] == "int32_mad"], "ops_s", "Throughput (ops/s)"),
            ("Int64 ops throughput", ok_bench[ok_bench["benchmark"] == "int64_ops"], "ops_s", "Throughput (ops/s)"),
            ("SFU ops throughput", ok_bench[ok_bench["benchmark"] == "sfu_ops"], "ops_s", "Throughput (ops/s)"),
            ("Atomic throughput proxy", ok_bench[ok_bench["benchmark"] == "atomic_bw"], "ops_s", "Throughput (ops/s)"),
        ],
        out_dir=out_dir,
        out_name="panel__compute_throughput_vs_sm_clock",
        title="Compute throughput vs SM clock (mean ± std across GPUs)",
        ncols=2,
    )

    _panel_curves(
        [
            ("Global memory bandwidth (R+W)", ok_bench[ok_bench["benchmark"] == "mem_bw"], "bw_GBs_est", "Bandwidth (GB/s, estimated)"),
            ("Global memory bandwidth (read)", ok_bench[ok_bench["benchmark"] == "mem_read_only"], "bw_GBs_est", "Bandwidth (GB/s, estimated)"),
            ("Global memory bandwidth (write)", ok_bench[ok_bench["benchmark"] == "mem_write_only"], "bw_GBs_est", "Bandwidth (GB/s, estimated)"),
            ("Shared memory bandwidth (stride)", ok_bench[ok_bench["benchmark"] == "shmem_bw_stride"], "bw_GBs_est", "Bandwidth (GB/s, estimated)"),
            ("Device-to-device memcpy", ok_bench[ok_bench["benchmark"] == "memcpy_d2d"], "bw_GBs", "Bandwidth (GB/s)"),
        ],
        out_dir=out_dir,
        out_name="panel__memory_bandwidth_vs_sm_clock",
        title="Memory bandwidth vs SM clock (mean ± std across GPUs)",
        ncols=2,
    )

    _panel_curves(
        [
            ("Host-to-device copy", ok_bench[ok_bench["benchmark"] == "io_h2d_d2h"], "h2d_GBs", "Bandwidth (GB/s)"),
            ("Device-to-host copy", ok_bench[ok_bench["benchmark"] == "io_h2d_d2h"], "d2h_GBs", "Bandwidth (GB/s)"),
            ("GPU-to-GPU P2P copy", p2p_df[p2p_df.get("status", "").astype(str).eq("ok")] if not p2p_df.empty else p2p_df, "p2p_GBs", "Bandwidth (GB/s)"),
        ],
        out_dir=out_dir,
        out_name="panel__host_device_io_vs_sm_clock",
        title="I/O bandwidth vs SM clock (mean ± std across runs)",
        ncols=2,
    )

    _panel_curves(
        [
            ("Kernel launch latency", ok_bench[ok_bench["benchmark"] == "launch_latency"], "launch_latency_us", "Latency (microseconds)"),
        ],
        out_dir=out_dir,
        out_name="panel__latency_vs_sm_clock",
        title="Latency vs SM clock (mean ± std across GPUs)",
        ncols=1,
    )

    # Keep individual per-benchmark figures too (useful for debugging / one-off inclusion)
    primary: dict[str, tuple[str, str, str]] = {
        "fp32_fma": ("flops_s", "FLOP/s", "FP32 FMA throughput"),
        "fp64_fma": ("flops_s", "FLOP/s", "FP64 FMA throughput"),
        "tensor_gemm": ("flops_s", "FLOP/s", "Tensor GEMM throughput"),
        "int32_mad": ("ops_s", "ops/s", "Int32 MAD throughput"),
        "int64_ops": ("ops_s", "ops/s", "Int64 ops throughput"),
        "sfu_ops": ("ops_s", "ops/s", "SFU ops throughput"),
        "atomic_bw": ("ops_s", "ops/s", "Atomic throughput proxy"),
        "mem_bw": ("bw_GBs_est", "GB/s (estimated)", "Global memory bandwidth (R+W)"),
        "mem_read_only": ("bw_GBs_est", "GB/s (estimated)", "Global memory bandwidth (read)"),
        "mem_write_only": ("bw_GBs_est", "GB/s (estimated)", "Global memory bandwidth (write)"),
        "shmem_bw_stride": ("bw_GBs_est", "GB/s (estimated)", "Shared memory bandwidth (stride)"),
        "memcpy_d2d": ("bw_GBs", "GB/s", "Device-to-device memcpy bandwidth"),
        "io_h2d_d2h": ("h2d_GBs", "GB/s", "Host-to-device copy bandwidth"),
        "launch_latency": ("launch_latency_us", "microseconds", "Kernel launch latency"),
    }
    for b, (m, unit, english) in primary.items():
        sub = ok_bench[ok_bench["benchmark"] == b].copy()
        if sub.empty or m not in sub.columns:
            continue
        _plot_mean_std(
            sub,
            title=f"{english} vs SM clock (mean ± std across GPUs)",
            x="gpu_clock_MHz",
            y=m,
            out_base=out_dir / "figures_png" / f"bench__{b}__{m}",
            ylabel=f"{english} ({unit})",
        )

    # NCU metric failures
    _plot_failures(failures, out_dir=out_dir)

    # Transition aggregation plots (if provided)
    trans_aggs = []
    for td in args.transition_dir:
        p = td.resolve() / "transition_agg.csv"
        if p.is_file():
            trans_aggs.append(p)
    trans_df = _load_transition_agg(trans_aggs)
    _plot_transition_agg(trans_df, out_dir=out_dir)

    # Telemetry panel
    _panel_curves(
        [
            ("Power draw", nvml, "power_W", "Power (watts)"),
            ("GPU temperature", nvml, "temperature_C", "Temperature (°C)"),
            ("GPU utilization", nvml, "utilization_gpu_pct", "Utilization (%)"),
            ("Memory utilization", nvml, "utilization_mem_pct", "Utilization (%)"),
        ],
        out_dir=out_dir,
        out_name="panel__telemetry_vs_sm_clock",
        title="Telemetry vs SM clock (NVML post-sample; mean ± std across GPUs/benches)",
        ncols=2,
    )

    # Report
    rev = _git_rev(repo_root)
    report = out_dir / "REPORT.md"
    report.write_text(
        "\n".join(
            [
                "# Plot-all report",
                "",
                "## Provenance",
                f"- repo_root: `{repo_root}`",
                f"- git_rev: `{rev}`" if rev else "- git_rev: (unknown; not a git checkout or git unavailable)",
                f"- sweep_dirs: {len(sweeps)}",
                *[f"  - `{s.sweep_dir}`" for s in sweeps],
                f"- transition_dirs: {len(args.transition_dir)}",
                *[f"  - `{Path(x).resolve()}`" for x in args.transition_dir],
                "",
                "## Outputs",
                "- `figures_png/` + `figures_pdf/`: plots",
                "- `tables/`: aggregate tables used for plotting",
                "",
                "## Notes",
                "- All curves show mean ± std across GPUs for each SM clock (when 2 GPUs provided).",
                "- `io_p2p` is expected to be skipped under per-GPU sweeps due to `CUDA_VISIBLE_DEVICES=<i>` isolation.",
                "",
            ]
        )
        + "\n"
    )

    print(f"Wrote plots + tables under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

