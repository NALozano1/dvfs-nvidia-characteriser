"""
Collect static GPU / driver information once per sweep run for offline sim prep.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .nvml_telemetry import Nvml
from .util import run_cmd, which, write_json


def _nvml_dict(nv: Nvml | None) -> dict[str, Any]:
    if nv is None:
        return {"status": "nvml_unavailable"}
    try:
        d = nv.snapshot().__dict__
        d["status"] = "ok"
        return d
    except Exception as e:
        return {"status": "error", "error": str(e)}


def _cuda_device_query_json(bin_dir: Path, env: dict[str, str] | None) -> dict[str, Any]:
    exe = bin_dir / "device_query"
    if not exe.is_file() or not os.access(exe, os.X_OK):
        return {"status": "skipped", "reason": "bin/device_query missing; run `make device_query`"}
    p = run_cmd([str(exe)], check=False, env=env)
    if p.returncode != 0:
        return {"status": "error", "returncode": p.returncode, "stderr": (p.stderr or "")[:8000]}
    line = (p.stdout or "").strip().splitlines()[-1] if p.stdout else ""
    try:
        obj: dict[str, Any] = json.loads(line)
        if not isinstance(obj, dict):
            return {"status": "error", "error": "device_query did not emit a JSON object"}
        obj["_capture_status"] = "ok"
        return obj
    except Exception as e:
        return {"status": "error", "error": str(e), "stdout_tail": line[:2000]}


def _nvidia_smi_json(gpu_index: int) -> dict[str, Any]:
    smi = which("nvidia-smi")
    if not smi:
        return {"status": "skipped", "reason": "nvidia-smi not in PATH"}
    # Some driver builds return rc=255 for -json; fall back to plain -q text.
    p = run_cmd([smi, "-q", "-json", "-i", str(gpu_index)], check=False, timeout_s=120.0)
    if p.returncode == 0:
        try:
            return {"status": "ok", "format": "json", "payload": json.loads(p.stdout)}
        except Exception as e:
            return {"status": "error", "format": "json", "error": str(e), "stdout_head": (p.stdout or "")[:2000]}

    p2 = run_cmd([smi, "-q", "-i", str(gpu_index)], check=False, timeout_s=120.0)
    if p2.returncode != 0:
        return {
            "status": "error",
            "format": "text",
            "returncode": p2.returncode,
            "stderr": (p2.stderr or "")[:4000],
        }
    return {"status": "ok", "format": "text", "text": (p2.stdout or "")[:200000]}


def write_device_props_bundle(
    *,
    out_dir: Path,
    run_id: str,
    bin_dir: Path,
    gpu_index: int,
    nv: Nvml | None,
    env: dict[str, str] | None,
    log_line: Any,
) -> dict[str, Any]:
    """
    Writes manifests/device_props.json. log_line is a callable(str) -> None (e.g. sweep _log partial).
    Returns the bundle for optional inclusion in manifest.
    """
    bundle: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_index": gpu_index,
        "cuda_device_query": _cuda_device_query_json(bin_dir, env),
        "nvidia_smi_query_json": _nvidia_smi_json(gpu_index),
        "nvml_snapshot": _nvml_dict(nv),
    }
    path = out_dir / "manifests" / "device_props.json"
    write_json(path, bundle)
    try:
        log_line(f"device_props_written {path}")
    except Exception:
        pass
    return bundle
