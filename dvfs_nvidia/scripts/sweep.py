from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

from . import dcgm
from . import multiproc_tests
from . import nvidia_smi
from . import nsys_capture
from . import health_checks
from . import clock_transitions
from . import device_capture
from .nvml_telemetry import Nvml
from .parse_ncu import NcuRow, ncu_rows_to_long_metrics, parse_ncu_csv
from .util import ensure_dir, host_metadata, make_run_subdir_name, new_run_id, run_cmd, safe_filename, write_json, which


def _open_run_log(out_dir: Path) -> Any:
    out_dir.mkdir(parents=True, exist_ok=True)
    return (out_dir / "run.log").open("a", buffering=1)


def _log(log_fp: Any, msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    line = f"[{ts}Z] {msg}"
    print(line, flush=True)
    log_fp.write(line + "\n")
    log_fp.flush()


def _load_config(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _discover_latest_opt_nsight_compute_ncu() -> Path | None:
    """
    Debian/Ubuntu package `nsight-compute-YYYY` installs the CLI under
    /opt/nvidia/nsight-compute/<ver>/ncu while an older transitional `nsight-compute`
    package may keep a stale /usr/bin/ncu -> /usr/lib/nsight-compute/ncu shim.
    Prefer the newest packaged host CLI when the user did not set DVFS_NVIDIA_NCU_PATH.
    """
    base = Path("/opt/nvidia/nsight-compute")
    if not base.is_dir():
        return None
    best_key: tuple[int, ...] | None = None
    best_exe: Path | None = None
    for child in base.iterdir():
        if not child.is_dir():
            continue
        exe = child / "ncu"
        if not (exe.is_file() and os.access(exe, os.X_OK)):
            continue
        digits = [int(x) for x in re.findall(r"\d+", child.name)]
        key = tuple(digits) if digits else (0,)
        if best_key is None or key > best_key:
            best_key = key
            best_exe = exe
    return best_exe


def _resolve_ncu_executable_path(cfg_ncu_path: str) -> str:
    """
    Resolution order:
    1) DVFS_NVIDIA_NCU_PATH env (explicit override)
    2) Config path unless it is the generic PATH token 'ncu' — then try /opt packaged CLI
    3) Config path ('ncu' or an absolute path)

    Explicit absolute paths from JSON are honored as-is.
    """
    ncu_env = os.environ.get("DVFS_NVIDIA_NCU_PATH", "").strip()
    if ncu_env:
        return ncu_env

    hinted = str(cfg_ncu_path or "ncu").strip() or "ncu"
    if hinted == "ncu":
        opt = _discover_latest_opt_nsight_compute_ncu()
        if opt is not None:
            return str(opt)
        return hinted

    # Absolute or relative explicit path — do not silently replace distro shims except 'ncu' above.
    return hinted


def _int_or_none(x: Any) -> int | None:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def _metric_excluded(name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if re.match(pat, name):
            return True
    return False


def _ncu_query_metrics(ncu_path: str) -> list[str]:
    p = run_cmd([ncu_path, "--query-metrics"], check=True)
    metrics: list[str] = []
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        # Most versions print one metric name per line.
        # Some include a description; metric name is first token.
        tok = ln.split()[0]
        if tok and tok not in metrics:
            metrics.append(tok)
    return metrics


def _chunk(lst: list[str], n: int) -> list[list[str]]:
    return [lst[i : i + n] for i in range(0, len(lst), n)]


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def _ci95(vals: list[float]) -> tuple[float | None, float | None]:
    if len(vals) < 2:
        return None, None
    m = statistics.mean(vals)
    s = statistics.stdev(vals)
    # normal approx 95% CI: m ± 1.96 * s / sqrt(n)
    half = 1.96 * s / math.sqrt(len(vals))
    return m - half, m + half


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="") as f:
        import csv

        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_rows_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    import pandas as pd  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    try:
        df.to_parquet(path, index=False)
    except Exception:
        # Missing pyarrow/fastparquet or engine errors should not abort a long sweep.
        _write_rows_csv(path.with_suffix(".csv"), rows)


def _persist_incremental_outputs(
    *,
    out_dir: Path,
    results_path: Path,
    write_parquet: bool,
    results_rows: list[dict[str, Any]],
    metrics_long: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    log_fp: Any,
    run_id: str,
    gpu_uuid: str,
    work_done: int,
    total_work: int,
    reason: str,
) -> None:
    """Rewrite tabular sweep outputs mid-run so crashes still leave partial CSV/Parquet on disk."""
    _log(
        log_fp,
        f"incremental_persist_start reason={reason} work_done={work_done}/{total_work} "
        f"results_rows={len(results_rows)} metrics_long={len(metrics_long)} failures={len(failures)}",
    )
    _write_rows_csv(results_path, results_rows)
    if write_parquet:
        _write_rows_parquet(out_dir / "metrics_long.parquet", metrics_long)
        _write_rows_parquet(out_dir / "metrics_failures.parquet", failures)
    else:
        _write_rows_csv(out_dir / "metrics_long.csv", metrics_long)
        _write_rows_csv(out_dir / "metrics_failures.csv", failures)

    chk = out_dir / "manifests" / f"{run_id}_progress.json"
    write_json(
        chk,
        {
            "run_id": run_id,
            "gpu_uuid": gpu_uuid,
            "reason": reason,
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "work_done": work_done,
            "total_work": total_work,
            "results_rows": len(results_rows),
            "metrics_long_rows": len(metrics_long),
            "failure_rows": len(failures),
        },
    )
    _log(log_fp, f"incremental_persist_done checkpoint={chk} (metrics_agg at sweep end only)")


def _run_benchmark(bin_path: Path, args: list[str], *, env: dict[str, str] | None = None) -> dict[str, Any]:
    p = run_cmd([str(bin_path), *args], check=True, env=env)
    txt = p.stdout.strip()
    try:
        return json.loads(txt)
    except Exception as e:
        raise RuntimeError(f"Benchmark did not emit JSON: {bin_path}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}") from e


def _run_ncu_csv(
    ncu_path: str,
    *,
    exe: Path,
    exe_args: list[str],
    metrics: list[str],
    sections: list[str] | None,
    out_csv_path: Path,
    out_rep_path: Path | None,
    clock_control: str,
    target_processes: str,
    replay_mode: str,
    env: dict[str, str] | None,
) -> str:
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ncu_path,
        "--force-overwrite",
        "--clock-control",
        clock_control,
        "--target-processes",
        target_processes,
        "--replay-mode",
        replay_mode,
    ]
    if sections:
        for s in sections:
            cmd += ["--section", s]
    if metrics:
        cmd += ["--metrics", ",".join(metrics)]
    cmd += [
        "--csv",
        "--log-file",
        str(out_csv_path),
    ]
    if out_rep_path is not None:
        out_rep_path.parent.mkdir(parents=True, exist_ok=True)
        # Nsight Compute uses -o to write .ncu-rep; some versions need a basename.
        cmd += ["-o", str(out_rep_path)]

    cmd += ["--", str(exe), *exe_args]
    p = run_cmd(cmd, check=False, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"ncu failed rc={p.returncode}\ncmd: {' '.join(cmd)}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}")
    return out_csv_path.read_text()


def _transition_energy_J(tr: clock_transitions.TransitionResult) -> float | None:
    """
    Best-effort integrate power samples recorded during a transition.
    Returns None if no usable power samples exist.
    """
    e_J = 0.0
    have = False
    for s in tr.samples:
        if s.power_draw_W is None:
            continue
        dt_ms = s.power_sample_period_ms_effective
        if dt_ms is None or dt_ms <= 0:
            continue
        e_J += float(s.power_draw_W) * (float(dt_ms) / 1000.0)
        have = True
    return e_J if have else None


def _nearest_supported(target: int, supported_sorted: list[int]) -> int | None:
    """
    Return the closest supported clock <= target if possible, else None.
    `supported_sorted` must be sorted ascending.
    """
    if not supported_sorted:
        return None
    # binary search for rightmost <= target
    lo, hi = 0, len(supported_sorted) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        v = supported_sorted[mid]
        if v <= target:
            best = v
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _append_manual_probe_row(
    *,
    results_rows: list[dict[str, Any]],
    run_id: str,
    gpu_uuid: str,
    sweep_pass: str,
    benchmark_name: str,
    sm_clock: int,
    mem_clock: int,
    pcie: dict[str, Any],
    nvml_pre: dict[str, Any],
    nvml_post: dict[str, Any],
    bench_out: dict[str, Any],
    health_pre: dict[str, Any],
    health_post: dict[str, Any],
    health_delta: dict[str, Any],
    dcgm_pre: dict[str, Any],
    dcgm_post: dict[str, Any],
    transition_on_lock: dict[str, Any],
) -> None:
    # Keep the same schema as normal rows, but mark these as per-frequency probes.
    results_rows.append(
        {
            "run_id": run_id,
            "gpu_uuid": gpu_uuid,
            "sweep_pass": sweep_pass,
            "benchmark": benchmark_name,
            "gpu_clock_MHz": sm_clock,
            "mem_clock_MHz": mem_clock,
            "is_per_frequency_probe": True,
            **pcie,
            "nvml_pre": json.dumps(nvml_pre, sort_keys=True),
            "nvml_post": json.dumps(nvml_post, sort_keys=True),
            "bench_out": json.dumps(bench_out, sort_keys=True),
            "health_pre": json.dumps(health_pre, sort_keys=True),
            "health_post": json.dumps(health_post, sort_keys=True),
            "health_delta": json.dumps(health_delta, sort_keys=True),
            "dcgm_pre": json.dumps(dcgm_pre, sort_keys=True),
            "dcgm_post": json.dumps(dcgm_post, sort_keys=True),
            "nsys": json.dumps({}, sort_keys=True),
            "multiproc": json.dumps({}, sort_keys=True),
            "transition_on_lock": json.dumps(transition_on_lock, sort_keys=True),
        }
    )

def _ncu_list_sections(ncu_path: str) -> set[str]:
    """
    Best-effort list of available section IDs/names.
    """
    p = run_cmd([ncu_path, "--list-sections"], check=True)
    out: set[str] = set()
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        tok = ln.split()[0]
        if tok:
            out.add(tok)
    return out


def _capture_all_metrics_for_point(
    *,
    run_id: str,
    trial_idx: int,
    gpu_uuid: str,
    benchmark: str,
    gpu_clock_MHz: int,
    mem_clock_MHz: int,
    ncu_path: str,
    exe: Path,
    exe_args: list[str],
    metric_universe: list[str],
    exclude_regex: list[str],
    initial_batch_size: int,
    min_batch_size: int,
    out_dir: Path,
    save_rep: bool,
    ncu_clock_control: str,
    ncu_target_processes: str,
    ncu_replay_mode: str,
    env: dict[str, str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Returns (metric_rows_long, failures).
    """
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    metrics = [m for m in metric_universe if not _metric_excluded(m, exclude_regex)]
    batches = _chunk(metrics, max(1, initial_batch_size))
    batch_seq = 0

    def run_batch(batch: list[str]) -> None:
        nonlocal metric_rows, failures, batch_seq
        if not batch:
            return
        batch_seq += 1
        tag = safe_filename(
            f"{benchmark}_g{gpu_clock_MHz}_m{mem_clock_MHz}_t{trial_idx}_b{batch_seq}_n{len(batch)}"
        )
        out_csv = out_dir / "ncu-csv" / f"{run_id}_{tag}.csv"
        out_rep = (out_dir / "ncu-reports" / f"{run_id}_{tag}") if save_rep else None
        try:
            csv_text = _run_ncu_csv(
                ncu_path,
                exe=exe,
                exe_args=exe_args,
                metrics=batch,
                sections=None,
                out_csv_path=out_csv,
                out_rep_path=out_rep,
                clock_control=ncu_clock_control,
                target_processes=ncu_target_processes,
                replay_mode=ncu_replay_mode,
                env=env,
            )
        except Exception as e:
            if len(batch) > min_batch_size:
                mid = len(batch) // 2
                run_batch(batch[:mid])
                run_batch(batch[mid:])
                return
            failures.append(
                {
                    "run_id": run_id,
                    "trial_idx": trial_idx,
                    "gpu_uuid": gpu_uuid,
                    "benchmark": benchmark,
                    "gpu_clock_MHz": gpu_clock_MHz,
                    "mem_clock_MHz": mem_clock_MHz,
                    "metric_batch": ",".join(batch),
                    "error": str(e),
                }
            )
            return

        rows = parse_ncu_csv(csv_text)
        long = ncu_rows_to_long_metrics(rows)
        for m in long:
            metric_rows.append(
                {
                    "run_id": run_id,
                    "trial_idx": trial_idx,
                    "gpu_uuid": gpu_uuid,
                    "benchmark": benchmark,
                    "gpu_clock_MHz": gpu_clock_MHz,
                    "mem_clock_MHz": mem_clock_MHz,
                    "kernel_name": m.get("kernel_name"),
                    "metric_name": m.get("metric_name"),
                    "metric_value_raw": m.get("metric_value_raw"),
                    "metric_value": m.get("metric_value"),
                    "source": "ncu",
                }
            )

    for b in batches:
        run_batch(b)

    return metric_rows, failures


def _capture_exhaustive_sections_for_point(
    *,
    run_id: str,
    trial_idx: int,
    gpu_uuid: str,
    benchmark: str,
    gpu_clock_MHz: int,
    mem_clock_MHz: int,
    ncu_path: str,
    exe: Path,
    exe_args: list[str],
    sections: list[str],
    out_dir: Path,
    save_rep: bool,
    ncu_clock_control: str,
    ncu_target_processes: str,
    ncu_replay_mode: str,
    env: dict[str, str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    tag = safe_filename(f"sections_{benchmark}_g{gpu_clock_MHz}_m{mem_clock_MHz}_t{trial_idx}")
    out_csv = out_dir / "ncu-sections-csv" / f"{run_id}_{tag}.csv"
    out_rep = (out_dir / "ncu-sections-reports" / f"{run_id}_{tag}") if save_rep else None
    try:
        csv_text = _run_ncu_csv(
            ncu_path,
            exe=exe,
            exe_args=exe_args,
            metrics=[],
            sections=sections,
            out_csv_path=out_csv,
            out_rep_path=out_rep,
            clock_control=ncu_clock_control,
            target_processes=ncu_target_processes,
            replay_mode=ncu_replay_mode,
            env=env,
        )
    except Exception as e:
        failures.append(
            {
                "run_id": run_id,
                "trial_idx": trial_idx,
                "gpu_uuid": gpu_uuid,
                "benchmark": benchmark,
                "gpu_clock_MHz": gpu_clock_MHz,
                "mem_clock_MHz": mem_clock_MHz,
                "sections": ",".join(sections),
                "error": str(e),
            }
        )
        return metric_rows, failures

    rows = parse_ncu_csv(csv_text)
    long = ncu_rows_to_long_metrics(rows)
    for m in long:
        metric_rows.append(
            {
                "run_id": run_id,
                "trial_idx": trial_idx,
                "gpu_uuid": gpu_uuid,
                "benchmark": benchmark,
                "gpu_clock_MHz": gpu_clock_MHz,
                "mem_clock_MHz": mem_clock_MHz,
                "kernel_name": m.get("kernel_name"),
                "metric_name": m.get("metric_name"),
                "metric_value_raw": m.get("metric_value_raw"),
                "metric_value": m.get("metric_value"),
                "source": "ncu_section",
            }
        )
    return metric_rows, failures


def _aggregate_long_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Group by identifiers excluding trial_idx and value.
    groups: dict[tuple, list[float]] = {}
    reps: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        v = r.get("metric_value")
        if v is None:
            continue
        try:
            vf = float(v)
        except Exception:
            continue
        key = (
            r.get("gpu_uuid"),
            r.get("benchmark"),
            r.get("gpu_clock_MHz"),
            r.get("mem_clock_MHz"),
            r.get("kernel_name"),
            r.get("metric_name"),
            r.get("source"),
        )
        groups.setdefault(key, []).append(vf)
        if key not in reps:
            reps[key] = {k: r.get(k) for k in r.keys() if k != "trial_idx" and k != "metric_value" and k != "metric_value_raw"}
    agg: list[dict[str, Any]] = []
    for key, vals in groups.items():
        mean, std = _mean_std(vals)
        ci_lo, ci_hi = _ci95(vals)
        base = reps[key].copy()
        base.update(
            {
                "n": len(vals),
                "value_mean": mean,
                "value_std": std,
                "value_min": min(vals) if vals else None,
                "value_max": max(vals) if vals else None,
                "value_ci95_low": ci_lo,
                "value_ci95_high": ci_hi,
            }
        )
        agg.append(base)
    return agg


def _extract_peak_hints(metrics_agg: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Create a small derived table of 'peak-like' metrics for convenience.
    We don't assume specific Nsight versions; instead, we filter by name patterns.
    """
    patterns = [
        r".*peak.*flop.*",
        r".*peak.*throughput.*",
        r".*peak.*bandwidth.*",
        r".*speedoflight.*",
    ]
    out: list[dict[str, Any]] = []
    for r in metrics_agg:
        name = str(r.get("metric_name") or "")
        lname = name.lower()
        if any(re.match(p, lname) for p in patterns):
            out.append(r)
    return out


def _resolve_ncu_per_frequency_capture(cfg: dict[str, Any]) -> tuple[list[str], bool]:
    """
    Decide what Nsight Compute should run for ncu.per_frequency.

    Returns (section_names, include_all_metrics). Mirrors the main benchmark NCU
    policy: if all_metrics is enabled, per-frequency probes may capture the full metric
    universe on the probe benchmark (see per_frequency_only for main-loop behavior);
    section list follows exhaustive_sections if enabled, else per_frequency.sections,
    else a small default set so probe-only sweeps still get hardware counters.
    """
    ncu = cfg.get("ncu") or {}
    pf = ncu.get("per_frequency") if isinstance(ncu.get("per_frequency"), dict) else {}
    if not pf or not pf.get("enabled"):
        return [], False

    use_all = bool((ncu.get("all_metrics") or {}).get("enabled"))

    exh = ncu.get("exhaustive_sections") if isinstance(ncu.get("exhaustive_sections"), dict) else {}
    sections: list[str] = []
    if bool(exh.get("enabled")):
        sections = list(exh.get("sections") or [])
    user = list(pf.get("sections") or [])
    if user:
        sections = user
    if not use_all and not sections:
        sections = ["SpeedOfLight", "MemoryWorkloadAnalysis"]
    return sections, use_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = _load_config(str(cfg_path))

    _ncu_am = cfg.get("ncu", {}).get("all_metrics") or {}
    _ncu_am_enabled = bool(_ncu_am.get("enabled"))
    _ncu_am_main = _ncu_am_enabled and not bool(_ncu_am.get("per_frequency_only", False))
    if _ncu_am_enabled and bool(_ncu_am.get("per_frequency_only")):
        pf_en = bool((cfg.get("ncu", {}).get("per_frequency") or {}).get("enabled", False))
        if not pf_en:
            raise RuntimeError(
                "ncu.all_metrics per_frequency_only requires ncu.per_frequency.enabled=true"
            )

    # Treat paths in config as relative to the project root (dvfs_nvidia/).
    # For config files under dvfs_nvidia/config/*.json, project root is parent of "config".
    project_root = cfg_path.parent.parent
    write_parquet = bool(cfg["output"].get("write_parquet", True))

    env = os.environ.copy()
    gpu_index = int(os.environ.get("DVFS_NVIDIA_GPU_INDEX", cfg["device"].get("gpu_index", 0)))
    cvd = cfg["device"].get("cuda_visible_devices")
    if cvd is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)

    # NVML init
    nv = None
    gpu_uuid = "unknown"
    try:
        if cfg["telemetry"]["nvml"]["enabled"]:
            nv = Nvml(gpu_index=gpu_index)
            gpu_uuid = nv.gpu_uuid()
    except Exception:
        nv = None

    ncu_path = _resolve_ncu_executable_path(str(cfg["ncu"].get("path", "ncu")))
    ncu_exe = Path(ncu_path)
    _pf_secs0, _pf_all0 = _resolve_ncu_per_frequency_capture(cfg)
    ncu_needed = (not args.dry_run) and (
        _ncu_am_enabled
        or bool(cfg.get("ncu", {}).get("exhaustive_sections", {}).get("enabled", False))
        or bool(_pf_secs0)
        or bool(_pf_all0)
    )
    if ncu_needed:
        if ncu_exe.is_file() and os.access(ncu_exe, os.X_OK):
            pass
        elif which(ncu_path) is None and ncu_path != "ncu":
            raise RuntimeError(f"ncu not found: {ncu_path}")

    if args.dry_run:
        # Allow running on machines without NVIDIA tooling/GPU access.
        sm_sweep = [0]
        mem_list = [0]
        mem_sweep_enabled = bool(cfg["sweep"]["mem_sweep"]["enabled"])
    else:
        # Discover clock lists
        supported_sm = nvidia_smi.query_supported_sm_clocks_MHz(gpu_index=gpu_index)
        if not supported_sm:
            raise RuntimeError("Could not discover supported SM clocks from nvidia-smi.")
        sm_min = cfg["sweep"].get("gpu_clock_min_MHz")
        sm_max = cfg["sweep"].get("gpu_clock_max_MHz")
        sm_min_v = int(sm_min) if sm_min is not None else min(supported_sm)
        sm_max_v = int(sm_max) if sm_max is not None else max(supported_sm)
        step = int(cfg["sweep"]["gpu_clock_step_MHz"])
        sm_list = [c for c in supported_sm if sm_min_v <= c <= sm_max_v]
        # Enforce step granularity by filtering to a descending sequence
        sm_list = sorted(sm_list, reverse=True)
        sm_sweep: list[int] = []
        cur = sm_max_v
        while cur >= sm_min_v:
            # pick the closest supported clock <= cur
            cands = [c for c in sm_list if c <= cur]
            if not cands:
                break
            chosen = cands[0]
            if chosen not in sm_sweep:
                sm_sweep.append(chosen)
            cur = chosen - step

        # Ensure deterministic ordering (down starts at max).
        sm_sweep = sorted(set(sm_sweep), reverse=True)

        # Sweep passes: by default we run a down-sweep (max->min).
        # Optionally also run an up-sweep (min->max) for hysteresis/transition effects.
        passes_cfg = (cfg.get("sweep", {}).get("passes") or ["down"])
        sweep_passes = [str(x).strip().lower() for x in passes_cfg if str(x).strip() != ""]
        if not sweep_passes:
            sweep_passes = ["down"]

        mem_sweep_enabled = bool(cfg["sweep"]["mem_sweep"]["enabled"])
        supported_mem = nvidia_smi.query_supported_mem_clocks_MHz(gpu_index=gpu_index)
        if mem_sweep_enabled:
            vals = cfg["sweep"]["mem_sweep"].get("mem_clock_values_MHz") or []
            if vals:
                mem_list = [int(x) for x in vals]
            else:
                mem_step = cfg["sweep"]["mem_sweep"].get("mem_clock_step_MHz")
                if mem_step is None:
                    raise RuntimeError("mem_sweep enabled but no mem_clock_values_MHz or mem_clock_step_MHz provided")
                mem_step = int(mem_step)
                if not supported_mem:
                    raise RuntimeError("Could not discover supported memory clocks.")
                mem_min = min(supported_mem)
                mem_max = max(supported_mem)
                mem_list = []
                curm = mem_max
                while curm >= mem_min:
                    cands = [c for c in sorted(supported_mem, reverse=True) if c <= curm]
                    if not cands:
                        break
                    chosen = cands[0]
                    if chosen not in mem_list:
                        mem_list.append(chosen)
                    curm = chosen - mem_step
        else:
            # fixed at default: we still lock mem to current clock if NVML is available, otherwise use max supported.
            # NOTE: NVML can report a low/idle mem clock before locking. For reproducible fixed-mem runs,
            # prefer the maximum supported memory clock when available.
            if supported_mem:
                mem_list = [max(supported_mem)]
            elif nv is not None:
                snap = nv.snapshot()
                mem_list = [int(snap.mem_clock_MHz or 0)]
            else:
                mem_list = [0]

    gpu_name = "unknown_gpu"
    if nv is not None:
        try:
            gpu_name = str(nv.snapshot().name)
        except Exception:
            pass

    host = host_metadata()
    run_id = new_run_id()
    base_out = ensure_dir(project_root / cfg["output"]["out_dir"])
    run_subdir = make_run_subdir_name(
        hostname=str(host.get("hostname")),
        gpu_name=gpu_name,
        gpu_uuid=str(gpu_uuid),
        prefix="sweep",
    )
    out_dir = ensure_dir(base_out / run_subdir)
    log_fp = _open_run_log(out_dir)
    benches = list(cfg["benchmarks"]["enabled"])
    # Account for multiple passes when estimating progress total.
    n_points = len(mem_list) * len(sm_sweep) * (len(sweep_passes) if not args.dry_run else 1)
    n_bench = len(benches)
    total_work = n_points * n_bench if n_bench else n_points
    results_path = out_dir / "results.csv"
    incr_every = int((cfg.get("output") or {}).get("incremental_persist_every", 1))
    try:

        # Metric universe / sections (skip when dry-run so this can run on machines without Nsight)
        metric_universe: list[str] = []
        available_sections: set[str] = set()
        _pf_secs_m, _pf_all_m = _resolve_ncu_per_frequency_capture(cfg)
        ncu_any = (
            _ncu_am_enabled
            or bool(cfg.get("ncu", {}).get("exhaustive_sections", {}).get("enabled", False))
            or bool(_pf_secs_m)
            or bool(_pf_all_m)
        )
        if ncu_any and not args.dry_run:
            if _ncu_am_enabled or _pf_all_m:
                metric_universe = _ncu_query_metrics(ncu_path)
            try:
                available_sections = _ncu_list_sections(ncu_path)
            except Exception:
                available_sections = set()

        manifest = {
            "run_id": run_id,
            "host": host,
            "gpu_uuid": gpu_uuid,
            "gpu_name": gpu_name,
            "out_dir": str(out_dir),
            "config": cfg,
            "metric_universe_count": len(metric_universe),
        }
        write_json(out_dir / "manifests" / f"{run_id}.json", manifest)
        _log(
            log_fp,
            f"run_id={run_id} gpu_uuid={gpu_uuid} gpu_name={gpu_name} out_dir={out_dir} "
            f"dry_run={args.dry_run} sm_points={len(sm_sweep)} mem_points={len(mem_list)} "
            f"benchmarks={n_bench} progress_total={total_work}",
        )
        _log(log_fp, f"manifest_written {out_dir / 'manifests' / f'{run_id}.json'}")

        if not args.dry_run:
            try:
                device_capture.write_device_props_bundle(
                    out_dir=out_dir,
                    run_id=run_id,
                    bin_dir=(project_root / Path(cfg["benchmarks"]["bin_dir"])).resolve(),
                    gpu_index=gpu_index,
                    nv=nv,
                    env=env,
                    log_line=lambda msg: _log(log_fp, msg),
                )
            except Exception as e:
                _log(log_fp, f"device_props_bundle_failed err={e!r}")

        results_rows: list[dict[str, Any]] = []
        metrics_long: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        telemetry_rows: list[dict[str, Any]] = []

        def incremental_flush(reason: str, wd: int) -> None:
            if incr_every <= 0:
                return
            try:
                _persist_incremental_outputs(
                    out_dir=out_dir,
                    results_path=results_path,
                    write_parquet=write_parquet,
                    results_rows=results_rows,
                    metrics_long=metrics_long,
                    failures=failures,
                    log_fp=log_fp,
                    run_id=run_id,
                    gpu_uuid=gpu_uuid,
                    work_done=wd,
                    total_work=total_work,
                    reason=reason,
                )
            except Exception as e:
                _log(log_fp, f"incremental_persist_failed reason={reason} err={e!r}")

        bin_dir = (project_root / Path(cfg["benchmarks"]["bin_dir"])).resolve()

        use_sudo_locking = bool(cfg.get("nvidia_smi_locking", {}).get("use_sudo", False))

        def lock_gpu_mem(sm: int, mem: int) -> None:
            if use_sudo_locking:
                run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--lock-gpu-clocks", f"{sm},{sm}"], check=True)
                if mem > 0:
                    run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--lock-memory-clocks", f"{mem},{mem}"], check=True)
            else:
                nvidia_smi.lock_gpu_clocks(sm, sm, gpu_index=gpu_index)
                if mem > 0:
                    nvidia_smi.lock_mem_clocks(mem, mem, gpu_index=gpu_index)

        def reset_gpu_mem() -> None:
            if use_sudo_locking:
                run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)
                run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-memory-clocks"], check=False)
            else:
                nvidia_smi.reset_gpu_clocks(gpu_index=gpu_index)
                nvidia_smi.reset_mem_clocks(gpu_index=gpu_index)

        mcfg = cfg.get("sweep", {}).get("measure_clock_transition", {}) or {}
        measure_transition = bool(mcfg.get("enabled", False))
        power_cfg = mcfg.get("power_sampling", {}) or {}
        power_enabled = bool(power_cfg.get("enabled", False))
        power_period_ms = float(power_cfg.get("period_ms", 50.0))
        prefix_cfg = mcfg.get("prefix_fix", {}) or {}
        prefix_fix_enabled = bool(prefix_cfg.get("enabled", True))

        def bench_cmd(name: str) -> tuple[Path, list[str]]:
            exe = bin_dir / name
            warm = int(cfg["runs"]["warmup_iters"])
            iters = int(cfg["runs"]["bench_iters"])
            if name == "fp32_fma":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20)]
            if name == "fp64_fma":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20)]
            if name == "int32_mad":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20)]
            if name == "int64_ops":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20)]
            if name == "sfu_ops":
                # default mode=0 (rsqrt); simulator sweep should also include other modes by listing
                # separate benchmark names or using a wrapper config later.
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20), "--mode", "0"]
            if name == "atomic_bw":
                # default global contended; include other variants by separate config later if needed.
                return exe, ["--warmup", str(warm), "--iters", str(1 << 18), "--space", "0", "--contended", "1"]
            if name == "shmem_bw_stride":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20), "--stride", "1"]
            if name == "memcpy_d2d":
                return exe, ["--warmup", "5", "--iters", "50", "--bytes", str(256 << 20)]
            if name == "mem_bw":
                return exe, ["--warmup", str(warm), "--iters", str(10), "--bytes", str(1 << 30)]
            if name == "mem_read_only":
                return exe, ["--warmup", str(warm), "--iters", str(10), "--bytes", str(1 << 30)]
            if name == "mem_write_only":
                return exe, ["--warmup", str(warm), "--iters", str(10), "--bytes", str(1 << 30)]
            if name == "tensor_gemm":
                return exe, ["--warmup", str(warm), "--iters", str(1 << 20)]
            if name == "io_h2d_d2h":
                return exe, ["--warmup", "5", "--iters", "50", "--bytes", str(256 << 20)]
            if name == "io_p2p":
                return exe, ["--warmup", "5", "--iters", "50", "--bytes", str(256 << 20)]
            if name == "launch_latency":
                return exe, ["--warmup", "100", "--launches", "10000"]
            return exe, []

        trials_per_batch = int(cfg["runs"]["trials_per_batch"])

        dcgm_field_map: dict[str, int] = {}
        dcgm_field_ids: list[int] = []
        if cfg["telemetry"]["dcgm"]["enabled"] and dcgm.is_available():
            try:
                dcgm_field_map = dcgm.list_field_ids()
                dcgm_field_ids = dcgm.default_field_ids(dcgm_field_map)
            except Exception:
                dcgm_field_map = {}
                dcgm_field_ids = []

        work_done = 0
        try:
            # Prefix-fix: lock to the initial sweep point once before any measurements.
            # This helps avoid the first DVFS transition paying extra one-time costs
            # (driver wake-ups / initial power state changes) contaminating the first data point.
            prefix_transition: dict[str, Any] = {}
            if (
                (not args.dry_run)
                and prefix_fix_enabled
                and cfg.get("sweep", {}).get("lock_clocks", True)
                and mem_list
                and sm_sweep
            ):
                init_mem = int(mem_list[0])
                init_sm = int(sm_sweep[0])
                _log(log_fp, f"prefix_fix_start sm={init_sm} mem={init_mem} measure={measure_transition}")
                if measure_transition:
                    def apply() -> None:
                        lock_gpu_mem(init_sm, init_mem)

                    tr0 = clock_transitions.measure_settle_time(
                        nvml=nv,
                        apply_change=apply,
                        target_sm_MHz=init_sm if init_sm > 0 else None,
                        target_mem_MHz=init_mem if init_mem > 0 else None,
                        sample_period_ms=float(mcfg.get("sample_period_ms", 5.0)),
                        timeout_ms=float(mcfg.get("timeout_ms", 10_000.0)),
                        consecutive_matches=int(mcfg.get("consecutive_matches", 5)),
                        power_sampling_enabled=power_enabled,
                        power_period_ms=power_period_ms,
                        power_gpu_index=gpu_index,
                    )
                    prefix_transition = {
                        "status": tr0.status,
                        "target_sm_MHz": tr0.target_sm_MHz,
                        "target_mem_MHz": tr0.target_mem_MHz,
                        "settle_time_ms": tr0.settle_time_ms,
                        "energy_J": _transition_energy_J(tr0),
                        "samples": [dataclasses.asdict(s) for s in tr0.samples],
                        "notes": tr0.notes,
                    }
                else:
                    lock_gpu_mem(init_sm, init_mem)
                _log(
                    log_fp,
                    f"prefix_fix_done sm={init_sm} mem={init_mem} status={prefix_transition.get('status')} "
                    f"settle_ms={prefix_transition.get('settle_time_ms')} energy_J={prefix_transition.get('energy_J')}",
                )
                if prefix_transition:
                    write_json(out_dir / "manifests" / f"{run_id}_prefix_transition.json", prefix_transition)

            # Iterate configured sweep passes.
            ran_manual_probe_points: set[tuple[int, int]] = set()
            ran_ncu_pf_points: set[tuple[str, int, int]] = set()
            measured_delta_edges: set[tuple[int, int, int]] = set()  # (from_sm, to_sm, mem_clock)
            for sweep_pass in (["down"] if args.dry_run else sweep_passes):
                # Do not rely on sm_sweep construction order; enforce numeric ordering.
                sm_iter = sorted(sm_sweep, reverse=True) if sweep_pass == "down" else sorted(sm_sweep)
                for mem_clock in mem_list:
                    for sm_clock in sm_iter:
                        if args.dry_run:
                            print(f"[dry-run] would lock clocks sm={sm_clock} mem={mem_clock}")
                        else:
                            _log(log_fp, f"freq_point_start pass={sweep_pass} sm={sm_clock} mem={mem_clock}")
                            if cfg.get("sweep", {}).get("lock_clocks", True):
                                if measure_transition:
                                    def apply() -> None:
                                        lock_gpu_mem(sm_clock, mem_clock)

                                    tr = clock_transitions.measure_settle_time(
                                        nvml=nv,
                                        apply_change=apply,
                                        target_sm_MHz=sm_clock if sm_clock > 0 else None,
                                        target_mem_MHz=mem_clock if mem_clock > 0 else None,
                                        sample_period_ms=float(mcfg.get("sample_period_ms", 5.0)),
                                        timeout_ms=float(mcfg.get("timeout_ms", 10_000.0)),
                                        consecutive_matches=int(mcfg.get("consecutive_matches", 5)),
                                        power_sampling_enabled=power_enabled,
                                        power_period_ms=power_period_ms,
                                        power_gpu_index=gpu_index,
                                    )
                                    # Store a summary; full samples go into results row JSON.
                                    transition_on_lock = {
                                        "status": tr.status,
                                        "target_sm_MHz": tr.target_sm_MHz,
                                        "target_mem_MHz": tr.target_mem_MHz,
                                        "settle_time_ms": tr.settle_time_ms,
                                        "energy_J": _transition_energy_J(tr),
                                        "samples": [dataclasses.asdict(s) for s in tr.samples],
                                        "notes": tr.notes,
                                        "sweep_pass": sweep_pass,
                                    }
                                else:
                                    transition_on_lock = {}
                                    lock_gpu_mem(sm_clock, mem_clock)
                            else:
                                transition_on_lock = {}
                        if args.dry_run:
                            transition_on_lock = {}

                        # NCU once-per-frequency (config + benchmark target); executed after clocks stable below.
                        ncu_pf = cfg.get("ncu", {}).get("per_frequency", {}) or {}
                        ncu_pf_enabled = bool(ncu_pf.get("enabled", False))
                        ncu_pf_only_pass = str(ncu_pf.get("only_pass", "down")).strip().lower()
                        ncu_pf_bench = str(ncu_pf.get("benchmark", benches[0] if benches else "fp32_fma"))
                        ncu_pf_trials = int(ncu_pf.get("trials", 1))

                        if not args.dry_run and cfg.get("sweep", {}).get("lock_clocks", True) and transition_on_lock:
                            _log(
                                log_fp,
                                f"lock_settle sm={sm_clock} mem={mem_clock} status={transition_on_lock.get('status')} "
                                f"settle_ms={transition_on_lock.get('settle_time_ms')}",
                            )

                        # Per-frequency delta transition tests (up/down by specific MHz deltas).
                        # Measure settle time (and energy if enabled) for both directions, returning to base each time.
                        delta_cfg = (mcfg.get("delta_steps", {}) or {}) if isinstance(mcfg, dict) else {}
                        delta_enabled = bool(delta_cfg.get("enabled", False))
                        delta_steps = [int(x) for x in (delta_cfg.get("MHz", []) or [])]
                        delta_dirs = [str(x).strip().lower() for x in (delta_cfg.get("directions", ["up", "down"]) or [])]
                        if delta_enabled and (not args.dry_run) and cfg.get("sweep", {}).get("lock_clocks", True):
                            supported_sm_sorted = sorted(sm_sweep)
                            delta_results: list[dict[str, Any]] = []

                            def settle_to(target_sm: int) -> clock_transitions.TransitionResult:
                                def apply_t() -> None:
                                    lock_gpu_mem(target_sm, mem_clock)

                                return clock_transitions.measure_settle_time(
                                    nvml=nv,
                                    apply_change=apply_t,
                                    target_sm_MHz=target_sm,
                                    target_mem_MHz=mem_clock if mem_clock > 0 else None,
                                    sample_period_ms=float(mcfg.get("sample_period_ms", 5.0)),
                                    timeout_ms=float(mcfg.get("timeout_ms", 10_000.0)),
                                    consecutive_matches=int(mcfg.get("consecutive_matches", 5)),
                                    power_sampling_enabled=power_enabled,
                                    power_period_ms=power_period_ms,
                                    power_gpu_index=gpu_index,
                                )

                            def lock_only(target_sm: int) -> None:
                                lock_gpu_mem(target_sm, mem_clock)

                            base_sm = int(sm_clock)
                            for d in delta_steps:
                                if "up" in delta_dirs:
                                    tgt = _nearest_supported(base_sm + d, supported_sm_sorted)
                                    if tgt is not None and tgt != base_sm:
                                        # Measure edge only once; still perform transitions to keep state consistent.
                                        edge = (base_sm, int(tgt), int(mem_clock))
                                        if edge in measured_delta_edges:
                                            lock_only(int(tgt))
                                            delta_results.append(
                                                {
                                                    "direction": "up",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": base_sm,
                                                    "to_sm_MHz": int(tgt),
                                                    "status": "skipped_duplicate",
                                                    "settle_time_ms": None,
                                                    "energy_J": None,
                                                }
                                            )
                                        else:
                                            tr_up = settle_to(int(tgt))
                                            measured_delta_edges.add(edge)
                                            delta_results.append(
                                                {
                                                    "direction": "up",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": base_sm,
                                                    "to_sm_MHz": int(tgt),
                                                    "status": tr_up.status,
                                                    "settle_time_ms": tr_up.settle_time_ms,
                                                    "energy_J": _transition_energy_J(tr_up),
                                                }
                                            )

                                        # Return to base (measure return edge only once as well).
                                        back_edge = (int(tgt), base_sm, int(mem_clock))
                                        if back_edge in measured_delta_edges:
                                            lock_only(base_sm)
                                            delta_results.append(
                                                {
                                                    "direction": "return",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": int(tgt),
                                                    "to_sm_MHz": base_sm,
                                                    "status": "skipped_duplicate",
                                                    "settle_time_ms": None,
                                                    "energy_J": None,
                                                }
                                            )
                                        else:
                                            tr_back = settle_to(base_sm)
                                            measured_delta_edges.add(back_edge)
                                            delta_results.append(
                                                {
                                                    "direction": "return",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": int(tgt),
                                                    "to_sm_MHz": base_sm,
                                                    "status": tr_back.status,
                                                    "settle_time_ms": tr_back.settle_time_ms,
                                                    "energy_J": _transition_energy_J(tr_back),
                                                }
                                            )
                                if "down" in delta_dirs:
                                    tgt = _nearest_supported(base_sm - d, supported_sm_sorted)
                                    if tgt is not None and tgt != base_sm:
                                        edge = (base_sm, int(tgt), int(mem_clock))
                                        if edge in measured_delta_edges:
                                            lock_only(int(tgt))
                                            delta_results.append(
                                                {
                                                    "direction": "down",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": base_sm,
                                                    "to_sm_MHz": int(tgt),
                                                    "status": "skipped_duplicate",
                                                    "settle_time_ms": None,
                                                    "energy_J": None,
                                                }
                                            )
                                        else:
                                            tr_dn = settle_to(int(tgt))
                                            measured_delta_edges.add(edge)
                                            delta_results.append(
                                                {
                                                    "direction": "down",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": base_sm,
                                                    "to_sm_MHz": int(tgt),
                                                    "status": tr_dn.status,
                                                    "settle_time_ms": tr_dn.settle_time_ms,
                                                    "energy_J": _transition_energy_J(tr_dn),
                                                }
                                            )

                                        back_edge = (int(tgt), base_sm, int(mem_clock))
                                        if back_edge in measured_delta_edges:
                                            lock_only(base_sm)
                                            delta_results.append(
                                                {
                                                    "direction": "return",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": int(tgt),
                                                    "to_sm_MHz": base_sm,
                                                    "status": "skipped_duplicate",
                                                    "settle_time_ms": None,
                                                    "energy_J": None,
                                                }
                                            )
                                        else:
                                            tr_back = settle_to(base_sm)
                                            measured_delta_edges.add(back_edge)
                                            delta_results.append(
                                                {
                                                    "direction": "return",
                                                    "delta_MHz_req": d,
                                                    "from_sm_MHz": int(tgt),
                                                    "to_sm_MHz": base_sm,
                                                    "status": tr_back.status,
                                                    "settle_time_ms": tr_back.settle_time_ms,
                                                    "energy_J": _transition_energy_J(tr_back),
                                                }
                                            )
                            if delta_results:
                                write_json(
                                    out_dir
                                    / "manifests"
                                    / f"{run_id}_delta_transitions_{sweep_pass}_g{base_sm}_m{mem_clock}.json",
                                    {
                                        "sweep_pass": sweep_pass,
                                        "base_sm_MHz": base_sm,
                                        "mem_clock_MHz": mem_clock,
                                        "delta_results": delta_results,
                                    },
                                )

                        # Manual per-frequency probe (optional): run a subset of our benchmarks once
                        # right after the frequency point is stable. This is separate from NCU and
                        # is meant to directly measure IO/BW/etc. with our own microbenches.
                        probe_cfg = cfg.get("sweep", {}).get("manual_per_frequency", {}) or {}
                        probe_enabled = bool(probe_cfg.get("enabled", False))
                        probe_only_pass = str(probe_cfg.get("only_pass", "down")).strip().lower()
                        probe_benches = list(probe_cfg.get("benchmarks", []) or [])
                        probe_skip_duplicates = bool(probe_cfg.get("skip_in_main_benchmarks", False))
                        probe_tag_prefix = str(probe_cfg.get("tag_prefix", "per_freq_probe:"))

                        ran_probe_set = False
                        point_key = (int(sm_clock), int(mem_clock))
                        if (
                            probe_enabled
                            and (not args.dry_run)
                            and probe_benches
                            and (probe_only_pass in ("", "any", sweep_pass))
                            and (point_key not in ran_manual_probe_points)
                        ):
                            _log(
                                log_fp,
                                f"manual_probe_start pass={sweep_pass} sm={sm_clock} mem={mem_clock} benches={probe_benches}",
                            )
                            for pb in probe_benches:
                                exe_p, exe_args_p = bench_cmd(str(pb))
                                nv_pre_p = nv.snapshot().__dict__ if nv is not None else {}
                                pcie_p = nvidia_smi.query_pcie_link(gpu_index=gpu_index)
                                health_pre_p = health_checks.snapshot()
                                dcgm_pre_p = {}
                                if dcgm_field_ids and not args.dry_run:
                                    try:
                                        dcgm_pre_p = dcgm.sample_once(dcgm_field_ids, gpu_id=gpu_index)
                                    except Exception:
                                        dcgm_pre_p = {}

                                bench_out_p = _run_benchmark(exe_p, exe_args_p, env=env)

                                nv_post_p = nv.snapshot().__dict__ if nv is not None else {}
                                health_post_p = health_checks.snapshot()
                                health_delta_p = health_checks.delta(health_pre_p, health_post_p)
                                dcgm_post_p = {}
                                if dcgm_field_ids and not args.dry_run:
                                    try:
                                        dcgm_post_p = dcgm.sample_once(dcgm_field_ids, gpu_id=gpu_index)
                                    except Exception:
                                        dcgm_post_p = {}

                                _append_manual_probe_row(
                                    results_rows=results_rows,
                                    run_id=run_id,
                                    gpu_uuid=gpu_uuid,
                                    sweep_pass=sweep_pass,
                                    benchmark_name=f"{probe_tag_prefix}{pb}",
                                    sm_clock=sm_clock,
                                    mem_clock=mem_clock,
                                    pcie=pcie_p,
                                    nvml_pre=nv_pre_p,
                                    nvml_post=nv_post_p,
                                    bench_out=bench_out_p,
                                    health_pre=health_pre_p,
                                    health_post=health_post_p,
                                    health_delta=health_delta_p,
                                    dcgm_pre=dcgm_pre_p,
                                    dcgm_post=dcgm_post_p,
                                    transition_on_lock=transition_on_lock,
                                )
                            _log(log_fp, f"manual_probe_done pass={sweep_pass} sm={sm_clock} mem={mem_clock}")
                            ran_probe_set = True
                            ran_manual_probe_points.add(point_key)
                            # Manual probes bypass work_done counters; persist immediately so BW rows survive crashes.
                            if incr_every > 0:
                                incremental_flush("manual_probe_complete", work_done)

                        if not benches:
                            work_done += 1
                            if (
                                work_done == 1
                                or work_done == total_work
                                or work_done % 25 == 0
                                or total_work <= 20
                            ):
                                _log(
                                    log_fp,
                                    f"progress {work_done}/{total_work} sm={sm_clock} mem={mem_clock} no_benchmarks",
                                )
                            if incr_every > 0 and (incr_every == 1 or work_done % incr_every == 0):
                                incremental_flush("no_benchmarks_tick", work_done)

                        benches_main = [] if (probe_enabled and probe_skip_duplicates and (not args.dry_run)) else benches

                        pf_sections_plan, pf_use_all_metrics = _resolve_ncu_per_frequency_capture(cfg)
                        if (
                            ncu_pf_enabled
                            and (not args.dry_run)
                            and (pf_sections_plan or pf_use_all_metrics)
                            and (ncu_pf_only_pass in ("", "any", sweep_pass))
                        ):
                            pf_key = (
                                (sweep_pass, int(sm_clock), int(mem_clock))
                                if ncu_pf_only_pass not in ("", "any")
                                else ("any", int(sm_clock), int(mem_clock))
                            )
                            if pf_key not in ran_ncu_pf_points:
                                exe_pf, exe_args_pf = bench_cmd(ncu_pf_bench)
                                btag_pf = f"per_freq:{ncu_pf_bench}"
                                _log(
                                    log_fp,
                                    f"ncu_per_frequency_start pass={sweep_pass} sm={sm_clock} mem={mem_clock} bench={ncu_pf_bench}",
                                )
                                for t in range(ncu_pf_trials):
                                    if pf_use_all_metrics:
                                        mrows, ferr = _capture_all_metrics_for_point(
                                            run_id=run_id,
                                            trial_idx=t,
                                            gpu_uuid=gpu_uuid,
                                            benchmark=btag_pf,
                                            gpu_clock_MHz=sm_clock,
                                            mem_clock_MHz=mem_clock,
                                            ncu_path=ncu_path,
                                            exe=exe_pf,
                                            exe_args=exe_args_pf,
                                            metric_universe=metric_universe,
                                            exclude_regex=list(cfg["ncu"]["all_metrics"].get("exclude_regex", [])),
                                            initial_batch_size=int(cfg["ncu"]["all_metrics"]["initial_batch_size"]),
                                            min_batch_size=int(cfg["ncu"]["all_metrics"]["min_batch_size"]),
                                            out_dir=out_dir,
                                            save_rep=bool(cfg["ncu"].get("save_ncu_rep", True)),
                                            ncu_clock_control=str(cfg["ncu"]["clock_control"]),
                                            ncu_target_processes=str(cfg["ncu"]["target_processes"]),
                                            ncu_replay_mode=str(cfg["ncu"]["replay_mode"]),
                                            env=env,
                                        )
                                        metrics_long.extend(mrows)
                                        failures.extend(ferr)

                                    pf_sec_use = [
                                        s for s in pf_sections_plan if not available_sections or s in available_sections
                                    ]
                                    if pf_sec_use:
                                        srows, sfail = _capture_exhaustive_sections_for_point(
                                            run_id=run_id,
                                            trial_idx=t,
                                            gpu_uuid=gpu_uuid,
                                            benchmark=btag_pf,
                                            gpu_clock_MHz=sm_clock,
                                            mem_clock_MHz=mem_clock,
                                            ncu_path=ncu_path,
                                            exe=exe_pf,
                                            exe_args=exe_args_pf,
                                            sections=pf_sec_use,
                                            out_dir=out_dir,
                                            save_rep=bool(cfg["ncu"].get("save_ncu_rep", True)),
                                            ncu_clock_control=str(cfg["ncu"]["clock_control"]),
                                            ncu_target_processes=str(cfg["ncu"]["target_processes"]),
                                            ncu_replay_mode=str(cfg["ncu"]["replay_mode"]),
                                            env=env,
                                        )
                                        metrics_long.extend(srows)
                                        failures.extend(sfail)

                                ran_ncu_pf_points.add(pf_key)
                                _log(
                                    log_fp,
                                    f"ncu_per_frequency_done pass={sweep_pass} sm={sm_clock} mem={mem_clock} bench={ncu_pf_bench}",
                                )
                                if incr_every > 0:
                                    incremental_flush("ncu_per_frequency", work_done)

                        if not benches_main:
                            continue

                        for b in benches_main:
                            if (
                                probe_skip_duplicates
                                and ran_probe_set
                                and probe_enabled
                                and (not args.dry_run)
                                and (b in probe_benches)
                            ):
                                continue
                            exe, exe_args = bench_cmd(b)

                            # Snapshot pre
                            pre = nv.snapshot().__dict__ if nv is not None else {}
                            pcie = nvidia_smi.query_pcie_link(gpu_index=gpu_index)
                            health_pre = health_checks.snapshot()
                            dcgm_pre = {}
                            if dcgm_field_ids and not args.dry_run:
                                try:
                                    dcgm_pre = dcgm.sample_once(dcgm_field_ids, gpu_id=gpu_index)
                                except Exception:
                                    dcgm_pre = {}

                            # Run benchmark (unprofiled) once to get deterministic output.
                            bench_out = {}
                            if args.dry_run:
                                bench_out = {"benchmark": b, "status": "dry_run"}
                            else:
                                bench_out = _run_benchmark(exe, exe_args, env=env)

                            # Optional nsys capture (timeline/overlap)
                            nsys_out = {}
                            if cfg.get("nsys", {}).get("enabled", False) and not args.dry_run:
                                nsys_out = nsys_capture.capture(
                                    nsys_path=str(cfg["nsys"]["path"]),
                                    out_dir=out_dir / "nsys",
                                    tag=f"{run_id}_{b}_g{sm_clock}_m{mem_clock}",
                                    cmd=[str(exe), *exe_args],
                                    profile_args=list(cfg["nsys"].get("profile_args", [])),
                                    env=env,
                                )

                            # NCU: exhaustive sections and/or all-metrics (sections can run alone).
                            # all_metrics can be restricted to per_frequency probes via per_frequency_only.
                            ncu_runs = not args.dry_run and (
                                _ncu_am_main
                                or cfg["ncu"].get("exhaustive_sections", {}).get("enabled", False)
                            )
                            if ncu_runs:
                                for t in range(trials_per_batch):
                                    if cfg["ncu"].get("exhaustive_sections", {}).get("enabled", False):
                                        requested = list(cfg["ncu"]["exhaustive_sections"].get("sections", []))
                                        sections = [s for s in requested if not available_sections or s in available_sections]
                                        if sections:
                                            srows, sfail = _capture_exhaustive_sections_for_point(
                                                run_id=run_id,
                                                trial_idx=t,
                                                gpu_uuid=gpu_uuid,
                                                benchmark=b,
                                                gpu_clock_MHz=sm_clock,
                                                mem_clock_MHz=mem_clock,
                                                ncu_path=ncu_path,
                                                exe=exe,
                                                exe_args=exe_args,
                                                sections=sections,
                                                out_dir=out_dir,
                                                save_rep=bool(cfg["ncu"].get("save_ncu_rep", True)),
                                                ncu_clock_control=str(cfg["ncu"]["clock_control"]),
                                                ncu_target_processes=str(cfg["ncu"]["target_processes"]),
                                                ncu_replay_mode=str(cfg["ncu"]["replay_mode"]),
                                                env=env,
                                            )
                                            metrics_long.extend(srows)
                                            failures.extend(sfail)

                                    if _ncu_am_main:
                                        mrows, ferr = _capture_all_metrics_for_point(
                                            run_id=run_id,
                                            trial_idx=t,
                                            gpu_uuid=gpu_uuid,
                                            benchmark=b,
                                            gpu_clock_MHz=sm_clock,
                                            mem_clock_MHz=mem_clock,
                                            ncu_path=ncu_path,
                                            exe=exe,
                                            exe_args=exe_args,
                                            metric_universe=metric_universe,
                                            exclude_regex=list(cfg["ncu"]["all_metrics"].get("exclude_regex", [])),
                                            initial_batch_size=int(cfg["ncu"]["all_metrics"]["initial_batch_size"]),
                                            min_batch_size=int(cfg["ncu"]["all_metrics"]["min_batch_size"]),
                                            out_dir=out_dir,
                                            save_rep=bool(cfg["ncu"].get("save_ncu_rep", True)),
                                            ncu_clock_control=str(cfg["ncu"]["clock_control"]),
                                            ncu_target_processes=str(cfg["ncu"]["target_processes"]),
                                            ncu_replay_mode=str(cfg["ncu"]["replay_mode"]),
                                            env=env,
                                        )
                                        metrics_long.extend(mrows)
                                        failures.extend(ferr)

                            post = nv.snapshot().__dict__ if nv is not None else {}
                            health_post = health_checks.snapshot()
                            health_delta = health_checks.delta(health_pre, health_post)
                            dcgm_post = {}
                            if dcgm_field_ids and not args.dry_run:
                                try:
                                    dcgm_post = dcgm.sample_once(dcgm_field_ids, gpu_id=gpu_index)
                                except Exception:
                                    dcgm_post = {}
                            # Best-effort multiprocess interference (headless-first)
                            multiproc_out = {}
                            if not args.dry_run and b == "launch_latency":
                                try:
                                    multiproc_out = multiproc_tests.run_interference_pair(
                                        bin_dir=bin_dir,
                                        env=env,
                                    )
                                except Exception as e:
                                    multiproc_out = {"status": "error", "error": str(e)}

                            results_rows.append(
                                {
                                    "run_id": run_id,
                                    "gpu_uuid": gpu_uuid,
                                    "sweep_pass": sweep_pass,
                                    "benchmark": b,
                                    "gpu_clock_MHz": sm_clock,
                                    "mem_clock_MHz": mem_clock,
                                    **pcie,
                                    "nvml_pre": json.dumps(pre, sort_keys=True),
                                    "nvml_post": json.dumps(post, sort_keys=True),
                                    "bench_out": json.dumps(bench_out, sort_keys=True),
                                    "health_pre": json.dumps(health_pre, sort_keys=True),
                                    "health_post": json.dumps(health_post, sort_keys=True),
                                    "health_delta": json.dumps(health_delta, sort_keys=True),
                                    "dcgm_pre": json.dumps(dcgm_pre, sort_keys=True),
                                    "dcgm_post": json.dumps(dcgm_post, sort_keys=True),
                                    "nsys": json.dumps(nsys_out, sort_keys=True),
                                    "multiproc": json.dumps(multiproc_out, sort_keys=True),
                                    "transition_on_lock": json.dumps(transition_on_lock, sort_keys=True),
                                }
                            )
                            work_done += 1
                            if (
                                work_done == 1
                                or work_done == total_work
                                or work_done % 25 == 0
                                or total_work <= 20
                                or (total_work > 20 and work_done % 5 == 0)
                            ):
                                _log(
                                    log_fp,
                                    f"progress {work_done}/{total_work} benchmark={b} sm={sm_clock} mem={mem_clock}",
                                )
                            if incr_every > 0 and (incr_every == 1 or work_done % incr_every == 0):
                                incremental_flush(f"benchmark={b}", work_done)
        finally:
            _log(
                log_fp,
                "cleanup_start (dry_run: skip clock reset)" if args.dry_run else "cleanup_start reset_clocks",
            )
            if not args.dry_run:
                # Best-effort: also time the reset settle behavior.
                mcfg = cfg.get("sweep", {}).get("measure_clock_transition", {}) or {}
                measure = bool(mcfg.get("enabled", False))
                if measure:
                    def apply_reset() -> None:
                        reset_gpu_mem()

                    tr = clock_transitions.measure_settle_time(
                        nvml=nv,
                        apply_change=apply_reset,
                        target_sm_MHz=None,
                        target_mem_MHz=None,
                        sample_period_ms=float(mcfg.get("sample_period_ms", 5.0)),
                        timeout_ms=float(mcfg.get("timeout_ms", 10_000.0)),
                        consecutive_matches=int(mcfg.get("consecutive_matches", 5)),
                    )
                    write_json(out_dir / "manifests" / f"{run_id}_reset_transition.json", dataclasses.asdict(tr))
                else:
                    reset_gpu_mem()
            if nv is not None:
                nv.shutdown()
            _log(
                log_fp,
                "cleanup_done (reset attempted, nvml shutdown)"
                if not args.dry_run
                else "cleanup_done (dry_run, nvml shutdown)",
            )

        # Persist outputs (full re-write; includes metrics_agg / peaks not written incrementally)
        _log(
            log_fp,
            f"persist_start results_rows={len(results_rows)} metrics_long={len(metrics_long)} failures={len(failures)}",
        )
        _write_rows_csv(results_path, results_rows)

        # Aggregations / derived convenience datasets
        metrics_agg = _aggregate_long_metrics(metrics_long)

        if write_parquet:
            _write_rows_parquet(out_dir / "metrics_long.parquet", metrics_long)
            _write_rows_parquet(out_dir / "metrics_failures.parquet", failures)
            _write_rows_parquet(out_dir / "metrics_agg.parquet", metrics_agg)
            _write_rows_parquet(out_dir / "peaks_hints.parquet", _extract_peak_hints(metrics_agg))
        else:
            _write_rows_csv(out_dir / "metrics_long.csv", metrics_long)
            _write_rows_csv(out_dir / "metrics_failures.csv", failures)
            _write_rows_csv(out_dir / "metrics_agg.csv", metrics_agg)
            _write_rows_csv(out_dir / "peaks_hints.csv", _extract_peak_hints(metrics_agg))

        _log(
            log_fp,
            f"persist_done results={results_path} metrics_long={len(metrics_long)} metrics_agg_rows={len(metrics_agg)}",
        )
        return 0


    finally:
        try:
            log_fp.close()
        except Exception:
            pass

if __name__ == "__main__":
    raise SystemExit(main())

