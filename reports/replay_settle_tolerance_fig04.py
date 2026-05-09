#!/usr/bin/env python3
"""
Replay NVML probe traces with relaxed SM clock tolerances (same 5 consecutive samples).

Important: On the captured RTX traces, NVML only ever reports SM clocks that are either
still at the pre-transition value or exactly on the locked target. Wider ±MHz bands
(10…500) can register “in band” before the exact target if NVML ever reports intermediate
SM clocks; bands still coincide when only exact-target samples satisfy the band.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
OUT_ANALYSIS = Path(__file__).resolve().parent

# Default full startup-noise run (same as generate_report_artifacts)
RUN_DIR = (
    BASE
    / "out_startup_noise_experiment_full"
    / "startup_noise_20260409T171144Z_engs-30575_NVIDIA_RTX_4000_Ada_Generation_GPU-397b8aec-1cb3-52c3-37a1-272601fd4a3f"
)
PROBE_SUMMARY = RUN_DIR / "probe_summary.csv"
PROBE_EVENTS = RUN_DIR / "probe_events_long.csv"

CONSECUTIVE = 5
TOLERANCES_MHZ = [0, 10, 25, 50, 100, 500]
FIG_OUT = OUT_ANALYSIS / "figures_ok_only" / "fig04_full_probe_ok_mean_settle_by_from_sm_tolerance_bands.png"
TABLE_OUT = OUT_ANALYSIS / "tables" / "08_full_probe_replayed_settle_mean_by_tolerance.csv"


def replay_settle_ms(
    sm_mhz: np.ndarray,
    t_ms: np.ndarray,
    target_sm: float,
    tol_mhz: float,
    consecutive: int = CONSECUTIVE,
) -> float | None:
    """First t_ms at which `consecutive` consecutive samples satisfy |sm - target| <= tol."""
    ok_streak = 0
    for sm, t in zip(sm_mhz, t_ms, strict=True):
        if np.isnan(sm):
            ok_streak = 0
            continue
        if abs(float(sm) - float(target_sm)) <= tol_mhz:
            ok_streak += 1
            if ok_streak >= consecutive:
                return float(t)
        else:
            ok_streak = 0
    return None


def main() -> None:
    summary = pd.read_csv(PROBE_SUMMARY)
    events = pd.read_csv(PROBE_EVENTS)

    # Up/down frequency transitions only (need target SM)
    trans = summary[summary["direction"].isin(["up", "down"])].copy()
    trans = trans[trans["to_sm_MHz"].notna()]
    meta = trans[
        ["transition_id", "direction", "delta_MHz", "from_sm_MHz", "to_sm_MHz", "trial_idx", "state"]
    ].drop_duplicates("transition_id")

    tid_to_target = meta.set_index("transition_id")["to_sm_MHz"].to_dict()
    tid_meta = meta.set_index("transition_id")

    rows: list[dict] = []
    for tid, grp in events.groupby("transition_id", sort=False):
        if tid not in tid_to_target:
            continue
        target = float(tid_to_target[tid])
        g = grp.sort_values("t_ms")
        sm = g["sm_clock_MHz"].to_numpy(dtype=float)
        t_ms = g["t_ms"].to_numpy(dtype=float)
        m = tid_meta.loc[tid]
        for tol in TOLERANCES_MHZ:
            st = replay_settle_ms(sm, t_ms, target, float(tol), CONSECUTIVE)
            rows.append(
                {
                    "transition_id": tid,
                    "direction": m["direction"],
                    "delta_MHz": m["delta_MHz"],
                    "from_sm_MHz": m["from_sm_MHz"],
                    "to_sm_MHz": target,
                    "trial_idx": m["trial_idx"],
                    "state": m["state"],
                    "tol_MHz": tol,
                    "replay_settle_ms": st,
                    "replay_ok": st is not None,
                }
            )

    long = pd.DataFrame(rows)

    # Sanity: any sample near target but not exact? (If not, all tol bands collapse.)
    _ids = set(meta["transition_id"].astype(str))
    _ev = events[events["transition_id"].astype(str).isin(_ids)]
    sm = _ev["sm_clock_MHz"].to_numpy(dtype=float)
    tt = _ev["to_sm_MHz"].to_numpy(dtype=float)
    mask = np.isfinite(sm) & np.isfinite(tt)
    max_tol = max(TOLERANCES_MHZ)
    near_miss = mask & (np.abs(sm - tt) <= max_tol) & (np.abs(sm - tt) > 0)
    n_near_miss = int(near_miss.sum())
    print(
        f"NVML samples with 0 < |SM−target| ≤ {max_tol} MHz: {n_near_miss} "
        f"(if 0, only exact-target samples are in band for these traces)"
    )

    # Aggregate: mean replay settle when replay_ok (per fig04 cells)
    agg_rows: list[dict] = []
    for (direction, delta, from_sm, tol), g in long.groupby(
        ["direction", "delta_MHz", "from_sm_MHz", "tol_MHz"], sort=True
    ):
        ok = g[g["replay_ok"]]
        agg_rows.append(
            {
                "direction": direction,
                "delta_MHz": delta,
                "from_sm_MHz": from_sm,
                "tol_MHz": tol,
                "n_trials": len(g),
                "n_replay_ok": int(ok["replay_ok"].sum()),
                "mean_replay_settle_ms": ok["replay_settle_ms"].mean() if len(ok) else np.nan,
                "sem_replay_settle_ms": ok["replay_settle_ms"].sem() if len(ok) > 1 else 0.0,
            }
        )
    agg = pd.DataFrame(agg_rows)
    OUT_ANALYSIS.mkdir(parents=True, exist_ok=True)
    (OUT_ANALYSIS / "tables").mkdir(parents=True, exist_ok=True)
    (OUT_ANALYSIS / "figures_ok_only").mkdir(parents=True, exist_ok=True)
    agg.to_csv(TABLE_OUT, index=False)

    # --- Plot: 4 panels, grouped bars ---
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.35,
        }
    )
    colors = plt.cm.tab10(np.linspace(0, 0.95, len(TOLERANCES_MHZ)))
    tol_labels = [f"±{t} MHz" for t in TOLERANCES_MHZ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=False)
    axes = axes.ravel()
    idx = 0
    for direction in ["up", "down"]:
        for delta in [50.0, 100.0]:
            ax = axes[idx]
            sub = agg[(agg["direction"] == direction) & (agg["delta_MHz"] == delta)]
            if sub.empty:
                idx += 1
                continue
            from_sms = sorted(sub["from_sm_MHz"].dropna().unique())
            n_x = len(from_sms)
            n_tol = len(TOLERANCES_MHZ)
            group_w = 0.82
            bar_w = group_w / n_tol
            x0 = np.arange(n_x, dtype=float)
            for ti, tol in enumerate(TOLERANCES_MHZ):
                heights = []
                yerr = []
                for fs in from_sms:
                    cell = sub[(sub["from_sm_MHz"] == fs) & (sub["tol_MHz"] == tol)]
                    if len(cell) and pd.notna(cell["mean_replay_settle_ms"].values[0]):
                        heights.append(float(cell["mean_replay_settle_ms"].values[0]))
                        yerr.append(float(cell["sem_replay_settle_ms"].values[0]))
                    else:
                        heights.append(np.nan)
                        yerr.append(0.0)
                x = x0 - group_w / 2 + bar_w / 2 + ti * bar_w
                ax.bar(
                    x,
                    heights,
                    width=bar_w * 0.92,
                    yerr=yerr,
                    capsize=1.5,
                    color=colors[ti],
                    edgecolor="0.25",
                    linewidth=0.35,
                )
            ax.set_xticks(x0)
            ax.set_xticklabels([str(int(fs)) for fs in from_sms], rotation=45, ha="right", fontsize=7)
            ax.set_title(f"{direction} Δ{int(delta)} MHz — replayed settle (5 consecutive in band)")
            ax.set_ylabel("Mean replay settle (ms)")
            ax.set_xlabel("from_sm_MHz")
            idx += 1

    leg_patches = [
        mpatches.Patch(color=colors[i], label=tol_labels[i]) for i in range(len(TOLERANCES_MHZ))
    ]
    fig.legend(
        handles=leg_patches,
        bbox_to_anchor=(0.5, 0.89),
        loc="lower center",
        ncol=len(TOLERANCES_MHZ),
        title="|SM_clock − target| ≤ band",
        frameon=True,
    )
    note = (
        "Large ±MHz can include the pre-lock SM if |from_sm−to_sm|≤tol, so “settle” may mean "
        "five consecutive samples still at the old clock. Narrow bands require readings near target."
    )
    tol_set = ", ".join(str(t) for t in TOLERANCES_MHZ)
    src = RUN_DIR.name
    if len(src) > 72:
        src = src[:69] + "…"
    fig.suptitle(
        "Mean milliseconds until NVML reports the SM clock within the band of the target for five polls in a row.\n"
        f"Panels: direction and step size. Bar colors: ±{tol_set} MHz. Data: {src}",
        y=1.0,
        fontsize=10,
    )
    fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.82))
    fig.savefig(FIG_OUT, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)

    print(f"Wrote {FIG_OUT}")
    print(f"Wrote {TABLE_OUT}")


if __name__ == "__main__":
    main()
