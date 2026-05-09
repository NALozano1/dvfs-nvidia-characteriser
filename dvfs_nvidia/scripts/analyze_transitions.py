from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def _read_table(path: Path) -> "pd.DataFrame":
    import pandas as pd  # type: ignore

    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    summary_pq = out_dir / "transition_summary.parquet"
    summary_csv = out_dir / "transition_summary.csv"
    summary_path = summary_pq if summary_pq.exists() else summary_csv
    if not summary_path.exists():
        raise SystemExit(f"Missing transition summary: {summary_path}")

    import pandas as pd  # type: ignore

    df = _read_table(summary_path)
    if df.empty:
        raise SystemExit("Empty transition summary")

    # Normalize types
    for c in ["settle_time_ms", "delta_MHz", "from_sm_MHz", "to_sm_MHz", "trial_idx"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Aggregate: settle_time_ms by (state, direction, delta_MHz)
    grp_cols = [c for c in ["state", "direction", "delta_MHz"] if c in df.columns]
    g = df.dropna(subset=["settle_time_ms"]).groupby(grp_cols)["settle_time_ms"]
    agg = g.agg(["count", "mean", "std", "min", "max"]).reset_index()
    # Normal-approx 95% CI
    agg["ci95_halfwidth"] = 1.96 * (agg["std"] / (agg["count"] ** 0.5))
    agg["ci95_low"] = agg["mean"] - agg["ci95_halfwidth"]
    agg["ci95_high"] = agg["mean"] + agg["ci95_halfwidth"]

    csv_path = out_dir / "transition_agg.csv"
    agg.to_csv(csv_path, index=False)
    pq_path = out_dir / "transition_agg.parquet"
    try:
        agg.to_parquet(pq_path, index=False)
        print(f"Wrote {pq_path} and {csv_path} ({len(agg)} rows)")
    except ImportError:
        print(f"Parquet engine missing; wrote {csv_path} only ({len(agg)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

