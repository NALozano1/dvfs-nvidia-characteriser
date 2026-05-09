from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_results(results_csv: Path) -> list[dict[str, Any]]:
    import csv

    rows: list[dict[str, Any]] = []
    with results_csv.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(dict(row))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        required=True,
        help="One sweep run directory (…/out/sweep_<timestamp>_…/) containing results.csv",
    )
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    results_csv = out_dir / "results.csv"
    if not results_csv.exists():
        raise SystemExit(f"Missing {results_csv}")

    rows = _read_results(results_csv)
    if not rows:
        raise SystemExit("No rows in results.csv")

    import matplotlib.pyplot as plt  # type: ignore

    # Plot benchmark-reported throughput vs SM clock for a few key benches.
    key_benches = {"fp32_fma": "flops_s", "mem_bw": "bw_GBs_est", "tensor_gemm": "flops_s"}

    for bench, key in key_benches.items():
        xs: list[int] = []
        ys: list[float] = []
        for r in rows:
            if r.get("benchmark") != bench:
                continue
            xs.append(int(float(r["gpu_clock_MHz"])))
            try:
                bout = json.loads(r.get("bench_out", "{}"))
                y = float(bout.get(key))
            except Exception:
                continue
            ys.append(y)
        if not xs or not ys:
            continue
        # sort
        pts = sorted(zip(xs, ys), key=lambda t: t[0])
        xs2 = [p[0] for p in pts]
        ys2 = [p[1] for p in pts]
        plt.figure()
        plt.plot(xs2, ys2, marker="o")
        plt.title(f"{bench}: {key} vs SM clock")
        plt.xlabel("SM clock (MHz)")
        plt.ylabel(key)
        plt.grid(True, alpha=0.3)
        fig_path = out_dir / f"plot_{bench}_{key}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")

    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

