from __future__ import annotations

import re
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Any

from .util import CommandError, run_cmd, which


@dataclass(frozen=True)
class DcgmSample:
    timestamp_s: float
    fields: dict[str, float]


def dcgmi_path() -> str | None:
    return which("dcgmi")


def is_available() -> bool:
    return dcgmi_path() is not None


def list_field_ids() -> dict[str, int]:
    """
    Best-effort: parse `dcgmi dmon -l` output.
    Returns mapping from field name -> field id.
    """
    p = dcgmi_path()
    if p is None:
        return {}
    out = run_cmd([p, "dmon", "-l"], check=True).stdout
    # Typical lines: "  1001  DCGM_FI_DEV_SM_CLOCK"
    m: dict[str, int] = {}
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        mm = re.match(r"^(\d+)\s+([A-Za-z0-9_]+)\s*$", ln)
        if mm:
            m[mm.group(2)] = int(mm.group(1))
    return m


def default_field_ids(field_map: dict[str, int]) -> list[int]:
    """
    Choose a broad-but-safe set of DCGM fields if available on this system.
    The caller can log the mapping and field ids for reproducibility.
    """
    preferred_names = [
        # clocks
        "DCGM_FI_DEV_SM_CLOCK",
        "DCGM_FI_DEV_MEM_CLOCK",
        # utilization
        "DCGM_FI_DEV_GPU_UTIL",
        "DCGM_FI_DEV_MEM_COPY_UTIL",
        # power/thermal
        "DCGM_FI_DEV_POWER_USAGE",
        "DCGM_FI_DEV_GPU_TEMP",
        # pcie
        "DCGM_FI_DEV_PCIE_RX_THROUGHPUT",
        "DCGM_FI_DEV_PCIE_TX_THROUGHPUT",
        # ecc (if supported)
        "DCGM_FI_DEV_ECC_SBE_AGG_TOTAL",
        "DCGM_FI_DEV_ECC_DBE_AGG_TOTAL",
        "DCGM_FI_DEV_ECC_SBE_VOL_TOTAL",
        "DCGM_FI_DEV_ECC_DBE_VOL_TOTAL",
    ]
    ids: list[int] = []
    for n in preferred_names:
        if n in field_map:
            ids.append(field_map[n])
    return ids


def sample_once(field_ids: list[int], *, gpu_id: int = 0) -> dict[str, float]:
    """
    Best-effort snapshot using `dcgmi dmon -e <ids> -c 1`.
    This is intentionally simple; the sweep runner will repeat and aggregate.
    """
    p = dcgmi_path()
    if p is None:
        return {}
    args = [p, "dmon", "-i", str(gpu_id), "-e", ",".join(str(x) for x in field_ids), "-c", "1", "-d", "1000"]
    out = run_cmd(args, check=True).stdout
    # dcgmi dmon output is a table; parse the last data line with numeric columns.
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    data_lines = [ln for ln in lines if re.search(r"\d", ln)]
    if not data_lines:
        return {}
    last = data_lines[-1]
    parts = re.split(r"\s+", last)
    # Heuristic: first column is GPU id, remaining are values per requested field.
    if len(parts) < 2:
        return {}
    vals = parts[1:]
    out_map: dict[str, float] = {}
    for i, v in enumerate(vals):
        try:
            out_map[str(field_ids[i])] = float(v)
        except Exception:
            continue
    return out_map


class DcgmMonitor:
    """
    Optional continuous monitor using `dcgmi dmon`. Used for a run window.
    """

    def __init__(self, field_ids: list[int], *, gpu_id: int = 0, interval_ms: int = 200):
        self._p = dcgmi_path()
        if self._p is None:
            raise RuntimeError("dcgmi not found")
        self._field_ids = field_ids
        self._gpu_id = gpu_id
        self._interval_ms = interval_ms
        self._proc: subprocess.Popen[str] | None = None
        self._buf: list[str] = []

    def start(self) -> None:
        cmd = [
            self._p,
            "dmon",
            "-i",
            str(self._gpu_id),
            "-e",
            ",".join(str(x) for x in self._field_ids),
            "-d",
            str(self._interval_ms),
        ]
        self._proc = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        finally:
            self._proc = None

    def collect_samples(self, max_lines: int = 10000) -> list[str]:
        if self._proc is None or self._proc.stdout is None:
            return []
        lines: list[str] = []
        while len(lines) < max_lines:
            ln = self._proc.stdout.readline()
            if not ln:
                break
            lines.append(ln.rstrip("\n"))
        return lines

