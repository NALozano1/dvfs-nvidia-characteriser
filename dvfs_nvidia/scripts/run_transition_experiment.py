from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import clock_transitions, nvidia_smi
from .nvml_telemetry import Nvml
from .util import ensure_dir, host_metadata, make_run_subdir_name, run_cmd, which, write_json

def _open_run_log(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    return (out_dir / "run.log").open("a", buffering=1)


def _log(fp, msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[{ts}Z] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        fp.write(line + "\n")
        fp.flush()
    except Exception:
        pass

def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    import pandas as pd  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _supported_sm(*, gpu_index: int) -> list[int]:
    return nvidia_smi.query_supported_sm_clocks_MHz(gpu_index=gpu_index)


def _choose_pairs(sm_clocks: list[int], delta: int, *, max_pairs: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Return (up_pairs, down_pairs) for a given delta based on supported clocks.
    Exact delta if possible; else nearest <= delta.
    """
    s = sorted(set(sm_clocks))
    up: list[tuple[int, int]] = []
    down: list[tuple[int, int]] = []
    for i, a in enumerate(s):
        # find b where b-a == delta, else largest b where b-a <= delta
        candidates = [b for b in s[i + 1 :] if (b - a) <= delta]
        if not candidates:
            continue
        b = None
        exact = [x for x in candidates if (x - a) == delta]
        if exact:
            b = exact[0]
        else:
            b = candidates[-1]
        if b is None:
            continue
        up.append((a, b))
        down.append((b, a))
    # Dedup and keep a small diverse subset by spreading across range
    def pick_diverse(pairs: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        if len(pairs) <= k:
            return pairs
        idxs = [int(round(i * (len(pairs) - 1) / (k - 1))) for i in range(k)]
        out = []
        for j in idxs:
            out.append(pairs[j])
        # unique preserve order
        seen = set()
        uniq = []
        for p in out:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        return uniq

    return pick_diverse(up, max_pairs), pick_diverse(down, max_pairs)


def _run_bin(bin_dir: Path, name: str, args: list[str], env: dict[str, str]) -> dict[str, Any]:
    p = run_cmd([str(bin_dir / name), *args], check=True, env=env)
    return json.loads(p.stdout.strip())


def _condition_state(state: str, *, bin_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    """
    Best-effort state conditioning using existing benchmarks.
    Returns a small record describing what was done.
    """
    if state == "idle":
        time.sleep(0.2)
        return {"state": "idle", "action": "sleep_200ms"}
    if state == "l2_hot":
        # touch a small-ish working set (heuristic) via mem_bw with small bytes
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "5", "--bytes", str(8 << 20)], env)
        return {"state": "l2_hot", "action": "mem_bw_8MiB", "out": out}
    if state == "l2_thrash":
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "2", "--bytes", str(512 << 20)], env)
        return {"state": "l2_thrash", "action": "mem_bw_512MiB", "out": out}
    if state == "compute_busy":
        out = _run_bin(bin_dir, "fp32_fma", ["--warmup", "0", "--iters", str(1 << 20)], env)
        return {"state": "compute_busy", "action": "fp32_fma", "out": out}
    if state == "mem_busy":
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "5", "--bytes", str(1 << 30)], env)
        return {"state": "mem_busy", "action": "mem_bw_1GiB", "out": out}
    if state == "h2d_inflight":
        # keep it simple: run a copy benchmark right before; true overlap would need background streams/processes
        out = _run_bin(bin_dir, "io_h2d_d2h", ["--warmup", "0", "--iters", "10", "--bytes", str(128 << 20)], env)
        return {"state": "h2d_inflight", "action": "io_h2d_d2h_128MiB", "out": out}
    return {"state": state, "action": "unknown_state"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = _read_json(cfg_path)
    project_root = cfg_path.parent.parent
    base_out_dir = ensure_dir(project_root / cfg["output"]["out_dir"])

    env = os.environ.copy()
    cvd = cfg["device"].get("cuda_visible_devices")
    if cvd is not None and "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)

    gpu_index = int(os.environ.get("DVFS_NVIDIA_GPU_INDEX", cfg["device"].get("gpu_index", 0)))

    run_id = uuid.uuid4().hex

    bin_dir = (project_root / cfg["benchmarks"]["bin_dir"]).resolve()

    nv = None
    try:
        nv = Nvml(gpu_index=gpu_index)
        gpu_uuid = nv.gpu_uuid()
        gpu_name = nv.snapshot().name
    except Exception:
        nv = None
        gpu_uuid = "unknown"
        gpu_name = "unknown_gpu"

    host = host_metadata()
    run_subdir = make_run_subdir_name(hostname=str(host.get("hostname")), gpu_name=gpu_name, gpu_uuid=gpu_uuid, prefix="transition_experiment")
    out_dir = ensure_dir(base_out_dir / run_subdir)
    log_fp = _open_run_log(out_dir)
    write_json(out_dir / "manifests" / f"{run_id}.json", {"run_id": run_id, "host": host, "gpu_uuid": gpu_uuid, "gpu_name": gpu_name, "config": cfg})
    _log(log_fp, f"run_id={run_id} gpu_uuid={gpu_uuid} gpu_name={gpu_name} out_dir={out_dir}")

    te = cfg["transition_experiment"]
    max_pairs = int(te.get("max_pairs_per_delta_direction", 8))
    deltas = [int(x) for x in te["delta_sizes_MHz"]]
    directions = list(te["directions"])
    reps = int(te["repetitions"])
    states = list(te.get("state_axes", ["idle"]))

    sample_period_ms = float(te.get("sample_period_ms", 5.0))
    timeout_ms = float(te.get("timeout_ms", 10_000.0))
    consecutive = int(te.get("consecutive_matches", 5))

    power_cfg = te.get("power_sampling", {}) or {}
    power_enabled = bool(power_cfg.get("enabled", False))
    power_period_default = float(power_cfg.get("period_ms_default", 100.0))
    use_sudo_locking = bool(cfg.get("nvidia_smi_locking", {}).get("use_sudo", False))

    # Determine transitions
    sm = _supported_sm(gpu_index=gpu_index)
    if not sm:
        raise RuntimeError("No supported SM clocks found")

    transitions: list[dict[str, Any]] = []
    for delta in deltas:
        up_pairs, down_pairs = _choose_pairs(sm, delta, max_pairs=max_pairs)
        if "up" in directions:
            for a, b in up_pairs:
                transitions.append({"direction": "up", "delta_MHz": delta, "from_sm_MHz": a, "to_sm_MHz": b})
        if "down" in directions:
            for a, b in down_pairs:
                transitions.append({"direction": "down", "delta_MHz": delta, "from_sm_MHz": a, "to_sm_MHz": b})

    if "reset" in directions:
        # reset transitions use to_sm_MHz = None
        transitions.append({"direction": "reset", "delta_MHz": None, "from_sm_MHz": None, "to_sm_MHz": None})

    events_long: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    total_transitions = len(states) * len(transitions) * reps
    done = 0

    def apply_lock(target: int) -> None:
        if use_sudo_locking:
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--lock-gpu-clocks", f"{target},{target}"], check=True)
        else:
            nvidia_smi.lock_gpu_clocks(target, target, gpu_index=gpu_index)

    def apply_reset() -> None:
        if use_sudo_locking:
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-memory-clocks"], check=False)
        else:
            nvidia_smi.reset_gpu_clocks(gpu_index=gpu_index)
            nvidia_smi.reset_mem_clocks(gpu_index=gpu_index)

    try:
        for state in states:
            for tdef in transitions:
                for trial in range(reps):
                    transition_id = uuid.uuid4().hex
                    done += 1
                    if done == 1 or done % 25 == 0:
                        _log(log_fp, f"progress {done}/{total_transitions}")
                    if args.dry_run:
                        try:
                            print(f"[dry-run] state={state} {tdef} trial={trial}")
                        except BrokenPipeError:
                            return 0
                        continue

                    cond = _condition_state(state, bin_dir=bin_dir, env=env)

                    direction = tdef["direction"]
                    from_sm = tdef.get("from_sm_MHz")
                    to_sm = tdef.get("to_sm_MHz")
                    delta = tdef.get("delta_MHz")

                    # Ensure starting point for up/down: lock to from_sm first.
                    if direction in ("up", "down") and from_sm is not None:
                        apply_lock(int(from_sm))

                    if direction == "reset":
                        apply = apply_reset
                        target = None
                    else:
                        apply = lambda: apply_lock(int(to_sm))  # type: ignore[misc]
                        target = int(to_sm)

                    _log(log_fp, f"transition_start id={transition_id} state={state} dir={direction} delta={delta} from={from_sm} to={to_sm} trial={trial}")
                    tr = clock_transitions.measure_settle_time(
                        nvml=nv,
                        apply_change=apply,
                        target_sm_MHz=target,
                        target_mem_MHz=None,
                        sample_period_ms=sample_period_ms,
                        timeout_ms=timeout_ms,
                        consecutive_matches=consecutive,
                        power_sampling_enabled=power_enabled,
                        power_period_ms=power_period_default,
                        power_gpu_index=gpu_index,
                    )
                    _log(log_fp, f"transition_done id={transition_id} status={tr.status} settle_ms={tr.settle_time_ms}")

                    # Optional time-to-first-kernel
                    ttfk = None
                    if te.get("time_to_first_kernel", {}).get("enabled", False):
                        bname = te["time_to_first_kernel"]["benchmark"]
                        bargs = list(te["time_to_first_kernel"].get("benchmark_args", []))
                        t0 = time.perf_counter()
                        out = _run_bin(bin_dir, bname, bargs, env)
                        t1 = time.perf_counter()
                        ttfk = {
                            "benchmark": bname,
                            "wall_time_ms": (t1 - t0) * 1000.0,
                            "bench_out": out,
                        }

                    summary.append(
                        {
                            "run_id": run_id,
                            "transition_id": transition_id,
                            "gpu_uuid": gpu_uuid,
                            "state": state,
                            "direction": direction,
                            "delta_MHz": delta,
                            "from_sm_MHz": from_sm,
                            "to_sm_MHz": to_sm,
                            "trial_idx": trial,
                            "status": tr.status,
                            "settle_time_ms": tr.settle_time_ms,
                            "notes": tr.notes,
                            "conditioning": json.dumps(cond, sort_keys=True),
                            "ttfk": json.dumps(ttfk, sort_keys=True) if ttfk is not None else None,
                        }
                    )

                    for s in tr.samples:
                        events_long.append(
                            {
                                "run_id": run_id,
                                "transition_id": transition_id,
                                "gpu_uuid": gpu_uuid,
                                "state": state,
                                "direction": direction,
                                "delta_MHz": delta,
                                "from_sm_MHz": from_sm,
                                "to_sm_MHz": to_sm,
                                "trial_idx": trial,
                                **dataclasses.asdict(s),
                            }
                        )
    finally:
        # Best-effort reset
        try:
            apply_reset()
        except Exception:
            pass
        if nv is not None:
            nv.shutdown()
        _log(log_fp, "cleanup_done (reset attempted, nvml shutdown)")
        try:
            log_fp.close()
        except Exception:
            pass

    # Persist
    if args.dry_run:
        return 0

    write_parquet = bool(cfg["output"].get("write_parquet", True))
    if write_parquet:
        try:
            _write_parquet(out_dir / "transition_events_long.parquet", events_long)
            _write_parquet(out_dir / "transition_summary.parquet", summary)
        except ImportError as e:
            # Fall back to CSV when pyarrow/fastparquet is not installed.
            print(f"Parquet engine missing ({e}); falling back to CSV outputs.")
            _write_csv(out_dir / "transition_events_long.csv", events_long)
            _write_csv(out_dir / "transition_summary.csv", summary)
    else:
        _write_csv(out_dir / "transition_events_long.csv", events_long)
        _write_csv(out_dir / "transition_summary.csv", summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

