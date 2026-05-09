from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from . import clock_transitions, nvidia_smi
from .nvml_telemetry import Nvml
from .util import ensure_dir, host_metadata, make_run_subdir_name, run_cmd, write_json


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())

def _open_run_log(out_dir: Path) -> Any:
    out_dir.mkdir(parents=True, exist_ok=True)
    return (out_dir / "run.log").open("a", buffering=1)


def _log(fp: Any, msg: str) -> None:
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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

def _run_bin(bin_dir: Path, name: str, args: list[str], env: dict[str, str]) -> dict[str, Any]:
    p = run_cmd([str(bin_dir / name), *args], check=True, env=env)
    return json.loads(p.stdout.strip())


def _condition_state(state: str, *, bin_dir: Path, env: dict[str, str], cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Best-effort state conditioning using existing benchmarks (same intent as transition experiment).
    """
    c = (cfg.get("startup_noise_experiment", {}).get("conditioning", {}) or {})
    if state == "idle":
        time.sleep(0.2)
        return {"state": "idle", "action": "sleep_200ms"}
    if state == "l2_hot":
        bytes_ = int(c.get("l2_hot_bytes", 8 << 20))
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "5", "--bytes", str(bytes_)], env)
        return {"state": "l2_hot", "action": f"mem_bw_{bytes_}", "out": out}
    if state == "l2_thrash":
        bytes_ = int(c.get("l2_thrash_bytes", 512 << 20))
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "2", "--bytes", str(bytes_)], env)
        return {"state": "l2_thrash", "action": f"mem_bw_{bytes_}", "out": out}
    if state == "compute_busy":
        out = _run_bin(bin_dir, "fp32_fma", ["--warmup", "0", "--iters", str(1 << 20)], env)
        return {"state": "compute_busy", "action": "fp32_fma", "out": out}
    if state == "mem_busy":
        bytes_ = int(c.get("mem_busy_bytes", 1 << 30))
        out = _run_bin(bin_dir, "mem_bw", ["--warmup", "0", "--iters", "5", "--bytes", str(bytes_)], env)
        return {"state": "mem_busy", "action": f"mem_bw_{bytes_}", "out": out}
    if state == "h2d_inflight":
        bytes_ = int(c.get("h2d_bytes", 128 << 20))
        out = _run_bin(bin_dir, "io_h2d_d2h", ["--warmup", "0", "--iters", "10", "--bytes", str(bytes_)], env)
        return {"state": "h2d_inflight", "action": f"io_h2d_d2h_{bytes_}", "out": out}
    return {"state": state, "action": "unknown_state"}



def _choose_pairs(sm_clocks: list[int], delta: int, *, max_pairs: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    s = sorted(set(sm_clocks))
    up: list[tuple[int, int]] = []
    down: list[tuple[int, int]] = []
    for i, a in enumerate(s):
        candidates = [b for b in s[i + 1 :] if (b - a) <= delta]
        if not candidates:
            continue
        exact = [x for x in candidates if (x - a) == delta]
        b = exact[0] if exact else candidates[-1]
        up.append((a, b))
        down.append((b, a))

    def pick(pairs: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
        if len(pairs) <= k:
            return pairs
        idxs = [int(round(i * (len(pairs) - 1) / (k - 1))) for i in range(k)]
        out = []
        for j in idxs:
            out.append(pairs[j])
        seen = set()
        uniq = []
        for p in out:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        return uniq

    return pick(up, max_pairs), pick(down, max_pairs)


class ProbeWorker:
    def __init__(self, exe: Path, env: dict[str, str]):
        self._p = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        if self._p.stdin is None or self._p.stdout is None:
            raise RuntimeError("Failed to open worker pipes")

    def cmd(self, obj: dict[str, Any]) -> dict[str, Any]:
        assert self._p.stdin is not None and self._p.stdout is not None
        self._p.stdin.write(json.dumps(obj) + "\n")
        self._p.stdin.flush()
        line = self._p.stdout.readline()
        if not line:
            err = ""
            if self._p.stderr is not None:
                err = self._p.stderr.read()[-4000:]
            raise RuntimeError(f"Worker exited unexpectedly. stderr tail:\n{err}")
        return json.loads(line)

    def close(self) -> None:
        try:
            self.cmd({"cmd": "exit"})
        except Exception:
            pass
        try:
            self._p.terminate()
        except Exception:
            pass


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
    if cvd is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cvd)

    run_id = uuid.uuid4().hex

    bin_dir = (project_root / cfg["benchmarks"]["bin_dir"]).resolve()
    worker_exe = bin_dir / "transition_probe"

    nv = Nvml(gpu_index=int(cfg["device"].get("gpu_index", 0)))
    gpu_uuid = nv.gpu_uuid()
    gpu_name = nv.snapshot().name

    host = host_metadata()
    run_subdir = make_run_subdir_name(hostname=str(host.get("hostname")), gpu_name=gpu_name, gpu_uuid=gpu_uuid, prefix="startup_noise")
    out_dir = ensure_dir(base_out_dir / run_subdir)
    log_fp = _open_run_log(out_dir)
    write_json(out_dir / "manifests" / f"{run_id}.json", {"run_id": run_id, "host": host, "gpu_uuid": gpu_uuid, "gpu_name": gpu_name, "config": cfg})
    _log(log_fp, f"run_id={run_id} gpu_uuid={gpu_uuid} gpu_name={gpu_name} out_dir={out_dir}")

    exp = cfg["startup_noise_experiment"]
    deltas = [int(x) for x in exp["delta_sizes_MHz"]]
    directions = list(exp["directions"])
    reps = int(exp["repetitions"])
    max_pairs = int(exp.get("max_pairs_per_delta_direction", 2))
    states = list(exp.get("state_axes", ["idle"]))

    nvml_period = float(exp.get("nvml_sample_period_ms", 5.0))
    nvml_timeout = float(exp.get("nvml_timeout_ms", 10_000.0))
    nvml_matches = int(exp.get("nvml_consecutive_matches", 5))

    power_cfg = exp.get("power_sampling", {}) or {}
    power_enabled = bool(power_cfg.get("enabled", False))
    power_period = float(power_cfg.get("period_ms", 100.0))
    gpu_index = int(cfg["device"].get("gpu_index", 0))

    probe_cfg = exp.get("probe", {}) or {}
    warmup_iters = int(probe_cfg.get("warmup_iters", 200))
    first_kernel_iters = int(probe_cfg.get("first_kernel_iters", 2000))

    gpu_index = int(cfg["device"].get("gpu_index", 0))
    use_sudo_locking = bool(cfg.get("nvidia_smi_locking", {}).get("use_sudo", False))

    def lock_sm(x: int) -> None:
        if use_sudo_locking:
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--lock-gpu-clocks", f"{x},{x}"], check=True)
        else:
            nvidia_smi.lock_gpu_clocks(x, x, gpu_index=gpu_index)

    def reset() -> None:
        if use_sudo_locking:
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)
            run_cmd(["sudo", "nvidia-smi", "-i", str(gpu_index), "--reset-memory-clocks"], check=False)
        else:
            nvidia_smi.reset_gpu_clocks(gpu_index=gpu_index)
            nvidia_smi.reset_mem_clocks(gpu_index=gpu_index)

    sm = _supported_sm(gpu_index=gpu_index)
    transitions: list[dict[str, Any]] = []
    for d in deltas:
        up_pairs, down_pairs = _choose_pairs(sm, d, max_pairs=max_pairs)
        if "up" in directions:
            for a, b in up_pairs:
                transitions.append({"direction": "up", "delta_MHz": d, "from_sm_MHz": a, "to_sm_MHz": b})
        if "down" in directions:
            for a, b in down_pairs:
                transitions.append({"direction": "down", "delta_MHz": d, "from_sm_MHz": a, "to_sm_MHz": b})
    if "reset" in directions:
        transitions.append({"direction": "reset", "delta_MHz": None, "from_sm_MHz": None, "to_sm_MHz": None})

    if args.dry_run:
        for st in states:
            for t in transitions:
                for i in range(reps):
                    print("[dry-run]", st, t, "trial", i)
        _log(log_fp, "dry-run completed")
        return 0

    worker = ProbeWorker(worker_exe, env=env)
    worker.cmd({"cmd": "warmup", "iters": warmup_iters})
    _log(log_fp, f"worker_started exe={worker_exe} warmup_iters={warmup_iters}")

    summary_rows: list[dict[str, Any]] = []
    events_long: list[dict[str, Any]] = []

    total_transitions = len(states) * len(transitions) * reps
    done = 0
    try:
        for st in states:
            for tdef in transitions:
                for trial in range(reps):
                    transition_id = uuid.uuid4().hex
                    done += 1
                    if done == 1 or done % 25 == 0:
                        _log(log_fp, f"progress {done}/{total_transitions}")

                    conditioning = _condition_state(st, bin_dir=bin_dir, env=env, cfg=cfg)

                    direction = tdef["direction"]
                    from_sm = tdef.get("from_sm_MHz")
                    to_sm = tdef.get("to_sm_MHz")
                    delta = tdef.get("delta_MHz")

                    _log(
                        log_fp,
                        f"transition_start id={transition_id} state={st} dir={direction} delta={delta} from={from_sm} to={to_sm} trial={trial}",
                    )
                    if direction in ("up", "down") and from_sm is not None:
                        lock_sm(int(from_sm))

                    if direction == "reset":
                        apply = reset
                        target = None
                    else:
                        apply = lambda: lock_sm(int(to_sm))  # type: ignore[misc]
                        target = int(to_sm)

                    tr = clock_transitions.measure_settle_time(
                        nvml=nv,
                        apply_change=apply,
                        target_sm_MHz=target,
                        target_mem_MHz=None,
                        sample_period_ms=nvml_period,
                        timeout_ms=nvml_timeout,
                        consecutive_matches=nvml_matches,
                        power_sampling_enabled=power_enabled,
                        power_period_ms=power_period,
                        power_gpu_index=gpu_index,
                    )

                    # Probe timings (in-process, no startup noise)
                    single = worker.cmd({"cmd": "single_launch", "n": 1})
                    first = worker.cmd({"cmd": "first_kernel", "iters": first_kernel_iters})
                    _log(
                        log_fp,
                        f"transition_done id={transition_id} settle_status={tr.status} settle_ms={tr.settle_time_ms} single_us={single.get('single_launch_us')} first_ms={first.get('first_kernel_ms')}",
                    )

                    summary_rows.append(
                        {
                            "run_id": run_id,
                            "transition_id": transition_id,
                            "gpu_uuid": gpu_uuid,
                            "state": st,
                            "direction": direction,
                            "delta_MHz": delta,
                            "from_sm_MHz": from_sm,
                            "to_sm_MHz": to_sm,
                            "trial_idx": trial,
                            "settle_status": tr.status,
                            "settle_time_ms": tr.settle_time_ms,
                            "single_launch_us": single.get("single_launch_us"),
                            "first_kernel_ms": first.get("first_kernel_ms"),
                            "notes": tr.notes,
                            "conditioning": json.dumps(conditioning, sort_keys=True),
                        }
                    )

                    for s in tr.samples:
                        events_long.append(
                            {
                                "run_id": run_id,
                                "transition_id": transition_id,
                                "gpu_uuid": gpu_uuid,
                                "state": st,
                                "direction": direction,
                                "delta_MHz": delta,
                                "from_sm_MHz": from_sm,
                                "to_sm_MHz": to_sm,
                                "trial_idx": trial,
                                **dataclasses.asdict(s),
                            }
                        )
    finally:
        try:
            reset()
        except Exception:
            pass
        worker.close()
        nv.shutdown()
        _log(log_fp, "cleanup_done (reset attempted, worker closed, nvml shutdown)")
        try:
            log_fp.close()
        except Exception:
            pass

    _write_csv(out_dir / "probe_summary.csv", summary_rows)
    _write_csv(out_dir / "probe_events_long.csv", events_long)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

