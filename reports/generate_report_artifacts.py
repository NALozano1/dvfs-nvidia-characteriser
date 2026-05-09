#!/usr/bin/env python3
"""Regenerate tables and figures for DVFS experiment analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"
FIGS = OUT / "figures"
FIGS_OK_ONLY = OUT / "figures_ok_only"

# Transition experiment run1/run2: tables 01–03, figures fig01–fig03 (transition), and the
# transition-only panels in figures_ok_only fig01–fig03. Full startup-noise probe paths are
# unchanged. Set True when regenerating the complete report bundle for publication / handoff.
RUN_TRANSITION_ANALYSIS = False

FULL_PROBE = (
    BASE
    / "out_startup_noise_experiment_full"
    / "startup_noise_20260409T171144Z_engs-30575_NVIDIA_RTX_4000_Ada_Generation_GPU-397b8aec-1cb3-52c3-37a1-272601fd4a3f"
    / "probe_summary.csv"
)
TRANS_RUN2 = BASE / "out_transition_experiment_run2" / "transition_summary.csv"
TRANS_RUN1 = BASE / "out_transition_experiment" / "transition_summary.csv"


def band_from_sm(mhz: float) -> str:
    if pd.isna(mhz):
        return "reset"
    if mhz >= 3000:
        return "high_boost (≥3000 MHz)"
    return "below_boost (<3000 MHz)"


def parse_launch_us(ttfk: str) -> float:
    if pd.isna(ttfk) or not ttfk:
        return np.nan
    try:
        return float(json.loads(ttfk)["bench_out"]["launch_latency_us"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return np.nan


def nearest_ok_from_sm_mhz(
    ok_full: pd.DataFrame,
    direction: str,
    delta_mhz: float,
    target_from_sm: float,
) -> float | None:
    sub = ok_full[(ok_full["direction"] == direction) & (ok_full["delta_MHz"] == delta_mhz)]
    if sub.empty:
        return None
    candidates = sub["from_sm_MHz"].dropna().unique()
    if len(candidates) == 0:
        return None
    return float(min(candidates, key=lambda x: abs(float(x) - target_from_sm)))


def gfmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return str(x)


def write_trial_vs_settle_figure_series(
    ok_full: pd.DataFrame,
    out_dir: Path,
    *,
    target_ref_mhz: float = 2000.0,
    title_ok_only_prefix: str = "",
) -> None:
    """Scatter + linear fit for down transitions near target_ref_mhz (nearest ok from_sm per Δ)."""
    direction = "down"
    for delta_mhz in (100.0, 50.0, 25.0):
        from_sm = nearest_ok_from_sm_mhz(ok_full, direction, delta_mhz, target_ref_mhz)
        if from_sm is None:
            continue
        cond = ok_full[
            (ok_full["direction"] == direction)
            & (ok_full["delta_MHz"] == delta_mhz)
            & (ok_full["from_sm_MHz"] == from_sm)
        ]
        if len(cond) <= 3:
            continue
        d_int = int(delta_mhz) if delta_mhz == int(delta_mhz) else delta_mhz
        fname = f"fig06_full_probe_trial_vs_settle_down_d{d_int}_near{int(target_ref_mhz)}_sm{int(from_sm)}.png"
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.scatter(cond["trial_idx"], cond["settle_time_ms"], alpha=0.75, c="#1f77b4")
        z = np.polyfit(cond["trial_idx"], cond["settle_time_ms"], 1)
        xs = sorted(cond["trial_idx"].unique())
        ax.plot(
            xs,
            np.poly1d(z)(xs),
            color="#ff7f0e",
            linestyle="--",
            label=f"linear fit (slope={z[0]:.2f})",
        )
        ax.set_xlabel("trial_idx")
        ax.set_ylabel("settle_time_ms")
        ref_note = (
            f"{title_ok_only_prefix}trial index vs settle time\n"
            f"{direction} Δ{d_int} MHz from {gfmt(from_sm)} MHz "
            f"(nearest ok sweep point to {gfmt(target_ref_mhz)} MHz; n={len(cond)})"
        )
        ax.set_title(ref_note)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.35,
        }
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    setup_style()

    df_full = pd.read_csv(FULL_PROBE)
    first_vs_later: list = []
    t2_ok = pd.DataFrame()

    if RUN_TRANSITION_ANALYSIS:
        t1 = pd.read_csv(TRANS_RUN1)
        t2 = pd.read_csv(TRANS_RUN2)
    else:
        t1 = pd.DataFrame()
        t2 = pd.DataFrame()

    # --- Table: run overview ---
    overview_rows: list[dict] = [
        {
            "dataset": "startup_noise_full",
            "path": str(FULL_PROBE.relative_to(BASE)),
            "rows": len(df_full),
            "notes": "sweep of transitions × trials",
        },
    ]
    if RUN_TRANSITION_ANALYSIS:
        overview_rows = [
            {
                "dataset": "transition_run1",
                "path": str(TRANS_RUN1.relative_to(BASE)),
                "rows": len(t1),
                "notes": "all no_nvml (no clock validation)",
            },
            {
                "dataset": "transition_run2",
                "path": str(TRANS_RUN2.relative_to(BASE)),
                "rows": len(t2),
                "notes": "NVML ok; mix of ok/timeout",
            },
        ] + overview_rows
    pd.DataFrame(overview_rows).to_csv(TABLES / "00_run_overview.csv", index=False)

    if RUN_TRANSITION_ANALYSIS:
        # --- Table: transition_run2 status + launch latency ---
        t2 = t2.copy()
        t2["launch_latency_us"] = t2["ttfk"].apply(parse_launch_us)
        t2["clock_band"] = t2["from_sm_MHz"].apply(band_from_sm)
        run2_status = (
            t2.groupby("status")
            .agg(rows=("transition_id", "count"), launch_us_mean=("launch_latency_us", "mean"))
            .reset_index()
        )
        run2_status.to_csv(TABLES / "01_transition_run2_status.csv", index=False)

        run2_by_band = (
            t2.groupby(["clock_band", "status"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        run2_by_band.to_csv(TABLES / "02_transition_run2_status_by_clock_band.csv", index=False)

        t2_ok = t2[t2["status"] == "ok"].copy()
        t2_ok["settle"] = pd.to_numeric(t2_ok["settle_time_ms"], errors="coerce")
        for direction in ["up", "down"]:
            d = t2_ok[t2_ok["direction"] == direction]
            if d.empty:
                continue
            first = d[d["trial_idx"] == 0]["settle"]
            rest = d[d["trial_idx"] != 0]["settle"]
            first_vs_later.append(
                {
                    "direction": direction,
                    "trial": "first (idx=0)",
                    "n": int(first.count()),
                    "settle_ms_mean": float(first.mean()),
                    "settle_ms_median": float(first.median()),
                }
            )
            first_vs_later.append(
                {
                    "direction": direction,
                    "trial": "later (idx>0)",
                    "n": int(rest.count()),
                    "settle_ms_mean": float(rest.mean()),
                    "settle_ms_median": float(rest.median()),
                }
            )
        pd.DataFrame(first_vs_later).to_csv(TABLES / "03_transition_run2_first_trial_vs_later.csv", index=False)

    # --- Full probe: ok vs timeout by from_sm ---
    df_full = df_full.copy()
    df_full["clock_band"] = df_full["from_sm_MHz"].apply(band_from_sm)
    pivot = (
        df_full.groupby(["direction", "delta_MHz", "from_sm_MHz", "settle_status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    pivot["total"] = pivot.get("ok", 0) + pivot.get("timeout", 0)
    pivot["timeout_rate"] = pivot.get("timeout", 0) / pivot["total"].replace(0, np.nan)
    pivot.sort_values(["direction", "delta_MHz", "from_sm_MHz"]).to_csv(
        TABLES / "04_full_probe_ok_timeout_by_transition.csv", index=False
    )

    only_timeout_from = []
    for f, sub in df_full.groupby("from_sm_MHz"):
        if sub["settle_status"].eq("timeout").all():
            only_timeout_from.append(
                {
                    "from_sm_MHz": f,
                    "rows": len(sub),
                    "directions": ",".join(sorted(sub["direction"].unique())),
                }
            )
    pd.DataFrame(only_timeout_from).sort_values("from_sm_MHz").to_csv(
        TABLES / "05_full_probe_from_sm_always_timeout.csv", index=False
    )

    ok_full = df_full[df_full["settle_status"] == "ok"].copy()
    ok_full["settle"] = pd.to_numeric(ok_full["settle_time_ms"], errors="coerce")
    ok_summary = (
        ok_full.groupby(["direction", "delta_MHz", "clock_band"])
        .agg(
            n=("transition_id", "count"),
            settle_ms_mean=("settle", "mean"),
            settle_ms_median=("settle", "median"),
            settle_ms_std=("settle", "std"),
        )
        .reset_index()
    )
    ok_summary.to_csv(TABLES / "06_full_probe_ok_settle_summary.csv", index=False)

    trial_corr = []
    for keys, g in ok_full.groupby(["direction", "delta_MHz", "clock_band"]):
        if len(g) < 8:
            continue
        direction, delta, cband = keys
        trial_corr.append(
            {
                "direction": direction,
                "delta_MHz": delta,
                "clock_band": cband,
                "n": len(g),
                "corr_trial_settle": g["trial_idx"].corr(g["settle_time_ms"]),
                "corr_trial_first_kernel": g["trial_idx"].corr(g["first_kernel_ms"]),
            }
        )
    pd.DataFrame(trial_corr).to_csv(TABLES / "07_full_probe_trial_index_correlations.csv", index=False)

    # --- Figures ---
    if RUN_TRANSITION_ANALYSIS:
        # Fig 1: run2 status
        fig, ax = plt.subplots(figsize=(6, 3.5))
        vc = t2["status"].value_counts()
        colors = {"ok": "#2ca02c", "timeout": "#d62728"}
        ax.bar(vc.index.astype(str), vc.values, color=[colors.get(x, "#7f7f7f") for x in vc.index])
        ax.set_ylabel("Rows")
        ax.set_title("Transition run2: row counts by status")
        fig.tight_layout()
        fig.savefig(FIGS / "fig01_transition_run2_status_counts.png")
        plt.close(fig)

        # Fig 2: run2 launch latency by status
        fig, ax = plt.subplots(figsize=(6, 3.5))
        parts = t2.dropna(subset=["launch_latency_us"])
        for status, color in [("ok", "#2ca02c"), ("timeout", "#d62728")]:
            sub = parts[parts["status"] == status]["launch_latency_us"]
            if len(sub):
                ax.bar(
                    status,
                    sub.mean(),
                    yerr=sub.std(ddof=1) if len(sub) > 1 else 0,
                    color=color,
                    capsize=4,
                    label=status,
                )
        ax.set_ylabel("Launch latency (µs)")
        ax.set_title("Transition run 2: mean launch latency by status")
        fig.tight_layout()
        fig.savefig(FIGS / "fig02_transition_run2_launch_latency_by_status.png")
        plt.close(fig)

        # Fig 3: first trial vs later
        fig, ax = plt.subplots(figsize=(7, 4))
        fvl = pd.DataFrame(first_vs_later)
        if not fvl.empty:
            directions = list(fvl["direction"].unique())
            x = np.arange(len(directions))
            w = 0.35
            first_means = []
            later_means = []
            for direction in directions:
                sub = fvl[fvl["direction"] == direction]
                first = sub[sub["trial"].str.startswith("first")]
                later = sub[sub["trial"].str.startswith("later")]
                first_means.append(float(first["settle_ms_mean"].values[0]) if len(first) else 0.0)
                later_means.append(float(later["settle_ms_mean"].values[0]) if len(later) else 0.0)
            ax.bar(x - w / 2, first_means, width=w, label="First trial (idx=0)", color="#1f77b4")
            ax.bar(x + w / 2, later_means, width=w, label="Later trials (idx>0)", color="#ff7f0e")
            ax.set_xticks(x)
            ax.set_xticklabels(directions)
            ax.set_ylabel("Mean settle time (ms)")
            ax.set_title("Transition run 2: first trial vs later trials (ok rows)")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS / "fig03_transition_run2_first_vs_later_settle.png")
        plt.close(fig)

    # Fig 4: full probe — timeout rate by from_sm (faceted by direction × delta)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=False)
    axes = axes.ravel()
    idx = 0
    for direction in ["up", "down"]:
        for delta in [50.0, 100.0]:
            ax = axes[idx]
            sub = pivot[(pivot["direction"] == direction) & (pivot["delta_MHz"] == delta)].sort_values(
                "from_sm_MHz"
            )
            x = sub["from_sm_MHz"].values
            y = sub["timeout_rate"].fillna(0).values
            ax.bar(x.astype(int), y, width=35, color=np.where(y > 0, "#d62728", "#2ca02c"), edgecolor="none")
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{direction} Δ{int(delta)} MHz")
            ax.set_ylabel("Timeout rate")
            ax.set_xlabel("from_sm_MHz")
            idx += 1
    fig.suptitle("Full startup-noise sweep: fraction of trials that timed out", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS / "fig04_full_probe_timeout_rate_by_from_sm.png")
    plt.close(fig)

    # Fig 5: ok rows — settle time distribution by direction & delta (below boost only)
    sub_ok = ok_full[ok_full["clock_band"] == "below_boost (<3000 MHz)"]
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = []
    data = []
    for direction in ["up", "down"]:
        for delta in [50.0, 100.0]:
            s = sub_ok[(sub_ok["direction"] == direction) & (sub_ok["delta_MHz"] == delta)]["settle"]
            if len(s):
                data.append(s.values)
                labels.append(f"{direction} Δ{int(delta)}")
    if data:
        ax.boxplot(data, labels=labels, showmeans=True, meanline=True)
        ax.set_ylabel("Settle time (ms)")
        ax.set_title("Full probe (ok, below boost): settle time by direction and step size")
    fig.tight_layout()
    fig.savefig(FIGS / "fig05_full_probe_ok_settle_boxplot_below_boost.png")
    plt.close(fig)

    # Fig 6 series: down Δ100 / Δ50 / Δ25 near 2000 MHz (nearest ok from_sm each)
    write_trial_vs_settle_figure_series(ok_full, FIGS, target_ref_mhz=2000.0, title_ok_only_prefix="")

    # --- Ok-only figures (no timeouts / errors) ---
    FIGS_OK_ONLY.mkdir(parents=True, exist_ok=True)
    _write_ok_only_figures(
        t2,
        t2_ok,
        ok_full,
        first_vs_later,
        include_transition=RUN_TRANSITION_ANALYSIS,
    )

    print(f"Wrote tables to {TABLES}/")
    print(f"Wrote figures to {FIGS}/")
    print(f"Wrote ok-only figures to {FIGS_OK_ONLY}/")


def _write_ok_only_figures(
    t2: pd.DataFrame,
    t2_ok: pd.DataFrame,
    ok_full: pd.DataFrame,
    first_vs_later: list,
    *,
    include_transition: bool,
) -> None:
    """Figures that include only successful (ok) measurements."""

    if include_transition:
        # Fig 1: transition run 2 — ok row counts by direction × ΔMHz
        fig, ax = plt.subplots(figsize=(7, 4))
        if not t2_ok.empty:
            g = (
                t2_ok.groupby(["direction", "delta_MHz"])
                .size()
                .reset_index(name="n")
            )
            labels = [f"{r.direction}\nΔ{int(r.delta_MHz)}" for _, r in g.iterrows()]
            ax.bar(range(len(g)), g["n"], color="#2ca02c")
            ax.set_xticks(range(len(g)))
            ax.set_xticklabels(labels)
            ax.set_ylabel("Successful rows (ok)")
            ax.set_title("Transition run 2 — ok only: count by direction and step")
        fig.tight_layout()
        fig.savefig(FIGS_OK_ONLY / "fig01_transition_run2_ok_counts_by_condition.png")
        plt.close(fig)

        # Fig 2: launch latency — ok only (histogram)
        fig, ax = plt.subplots(figsize=(7, 4))
        lat = t2_ok["launch_latency_us"].dropna()
        if len(lat):
            ax.hist(lat, bins=min(12, max(5, len(lat) // 2)), color="#1f77b4", edgecolor="white")
            ax.axvline(lat.mean(), color="#ff7f0e", linestyle="--", label=f"mean = {lat.mean():.2f} µs")
            ax.set_xlabel("Launch latency (µs)")
            ax.set_ylabel("Count")
            ax.set_title("Transition run 2 — ok only: launch latency distribution")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS_OK_ONLY / "fig02_transition_run2_ok_launch_latency_hist.png")
        plt.close(fig)

        # Fig 3: first trial vs later (already ok-only)
        fig, ax = plt.subplots(figsize=(7, 4))
        fvl = pd.DataFrame(first_vs_later)
        if not fvl.empty:
            directions = list(fvl["direction"].unique())
            x = np.arange(len(directions))
            w = 0.35
            first_means = []
            later_means = []
            for direction in directions:
                sub = fvl[fvl["direction"] == direction]
                first = sub[sub["trial"].str.startswith("first")]
                later = sub[sub["trial"].str.startswith("later")]
                first_means.append(float(first["settle_ms_mean"].values[0]) if len(first) else 0.0)
                later_means.append(float(later["settle_ms_mean"].values[0]) if len(later) else 0.0)
            ax.bar(x - w / 2, first_means, width=w, label="First trial (idx=0)", color="#1f77b4")
            ax.bar(x + w / 2, later_means, width=w, label="Later trials (idx>0)", color="#ff7f0e")
            ax.set_xticks(x)
            ax.set_xticklabels(directions)
            ax.set_ylabel("Mean settle time (ms)")
            ax.set_title("Transition run 2 — ok only: first vs later trials")
            ax.legend()
        fig.tight_layout()
        fig.savefig(FIGS_OK_ONLY / "fig03_transition_run2_ok_first_vs_later_settle.png")
        plt.close(fig)

    # Fig 4: full probe — mean settle time vs from_sm (ok rows only), 4 panels
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=False)
    axes = axes.ravel()
    idx = 0
    for direction in ["up", "down"]:
        for delta in [50.0, 100.0]:
            ax = axes[idx]
            sub = ok_full[(ok_full["direction"] == direction) & (ok_full["delta_MHz"] == delta)]
            agg = (
                sub.groupby("from_sm_MHz", sort=True)["settle_time_ms"]
                .agg(mean="mean", sem="sem")
                .reset_index()
            )
            if len(agg):
                x = agg["from_sm_MHz"].values
                y = agg["mean"].values
                yerr = agg["sem"].fillna(0).values
                ax.bar(x.astype(int), y, width=35, yerr=yerr, capsize=2, color="#1f77b4", ecolor="#333333", alpha=0.85)
            ax.set_title(f"{direction} Δ{int(delta)} MHz (ok only)")
            ax.set_ylabel("Mean settle time (ms)")
            ax.set_xlabel("from_sm_MHz")
            idx += 1
    fig.suptitle("Full startup-noise sweep — ok only: mean settle time by starting SM clock", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGS_OK_ONLY / "fig04_full_probe_ok_mean_settle_by_from_sm.png")
    plt.close(fig)

    # Fig 5: boxplot below boost (ok only — same data as before, explicit title)
    sub_ok = ok_full[ok_full["clock_band"] == "below_boost (<3000 MHz)"]
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = []
    data = []
    for direction in ["up", "down"]:
        for delta in [50.0, 100.0]:
            s = sub_ok[(sub_ok["direction"] == direction) & (sub_ok["delta_MHz"] == delta)]["settle"]
            if len(s):
                data.append(s.values)
                labels.append(f"{direction} Δ{int(delta)}")
    if data:
        ax.boxplot(data, labels=labels, showmeans=True, meanline=True)
        ax.set_ylabel("Settle time (ms)")
        ax.set_title("Full probe — ok only, below boost: settle time by direction and step")
    fig.tight_layout()
    fig.savefig(FIGS_OK_ONLY / "fig05_full_probe_ok_settle_boxplot_below_boost.png")
    plt.close(fig)

    # Fig 6 series (ok only): same as FIGS — down near 2000 MHz reference
    write_trial_vs_settle_figure_series(
        ok_full, FIGS_OK_ONLY, target_ref_mhz=2000.0, title_ok_only_prefix="Ok only — "
    )


if __name__ == "__main__":
    main()
