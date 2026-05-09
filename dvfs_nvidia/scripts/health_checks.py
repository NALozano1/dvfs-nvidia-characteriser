from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .util import run_cmd


def _parse_nvidia_smi_q(output: str) -> dict[str, Any]:
    """
    Best-effort parse of `nvidia-smi -q` text for a handful of stability signals.
    This is intentionally loose because the output varies by driver/model.
    """
    out: dict[str, Any] = {}

    # ECC aggregate counts (if present)
    # Example headings vary; we look for "Volatile" / "Aggregate" and "Single Bit"/"Double Bit".
    ecc_corr = re.findall(r"Single Bit\s*:\s*(\d+)", output)
    ecc_uncorr = re.findall(r"Double Bit\s*:\s*(\d+)", output)
    if ecc_corr:
        out["ecc_single_bit_counts"] = [int(x) for x in ecc_corr]
    if ecc_uncorr:
        out["ecc_double_bit_counts"] = [int(x) for x in ecc_uncorr]

    # Throttle reasons often appear elsewhere; NVML is a better source, but we keep this for redundancy.
    m = re.search(r"Clocks Throttle Reasons\s*:\s*", output)
    if m:
        out["has_throttle_reasons_section"] = True

    return out


def snapshot(gpu_index: int = 0) -> dict[str, Any]:
    """
    Collect a best-effort health snapshot.
    """
    snap: dict[str, Any] = {}
    try:
        q = run_cmd(["nvidia-smi", "-q"], check=True).stdout
        snap["nvidia_smi_q"] = _parse_nvidia_smi_q(q)
    except Exception as e:
        snap["nvidia_smi_q_error"] = str(e)
    return snap


def delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """
    Best-effort delta computation for numeric counters.
    """
    d: dict[str, Any] = {}

    b1 = before.get("nvidia_smi_q", {}).get("ecc_single_bit_counts")
    a1 = after.get("nvidia_smi_q", {}).get("ecc_single_bit_counts")
    if isinstance(b1, list) and isinstance(a1, list) and len(b1) == len(a1):
        d["ecc_single_bit_delta"] = [ai - bi for bi, ai in zip(b1, a1)]

    b2 = before.get("nvidia_smi_q", {}).get("ecc_double_bit_counts")
    a2 = after.get("nvidia_smi_q", {}).get("ecc_double_bit_counts")
    if isinstance(b2, list) and isinstance(a2, list) and len(b2) == len(a2):
        d["ecc_double_bit_delta"] = [ai - bi for bi, ai in zip(b2, a2)]

    return d

