from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .util import run_cmd, which


@dataclass(frozen=True)
class ClockRange:
    min_MHz: int
    max_MHz: int


def require_nvidia_smi(path: str = "nvidia-smi") -> str:
    p = which(path) if path != "nvidia-smi" else which("nvidia-smi")
    if p is None:
        raise RuntimeError("nvidia-smi not found in PATH.")
    return p


def lock_gpu_clocks(min_MHz: int, max_MHz: int, *, gpu_index: int = 0, smi: str = "nvidia-smi") -> None:
    require_nvidia_smi(smi)
    run_cmd([smi, "-i", str(gpu_index), "--lock-gpu-clocks", f"{min_MHz},{max_MHz}"], check=True)


def lock_mem_clocks(min_MHz: int, max_MHz: int, *, gpu_index: int = 0, smi: str = "nvidia-smi") -> None:
    require_nvidia_smi(smi)
    run_cmd([smi, "-i", str(gpu_index), "--lock-memory-clocks", f"{min_MHz},{max_MHz}"], check=True)


def reset_gpu_clocks(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> None:
    require_nvidia_smi(smi)
    run_cmd([smi, "-i", str(gpu_index), "--reset-gpu-clocks"], check=False)


def reset_mem_clocks(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> None:
    require_nvidia_smi(smi)
    run_cmd([smi, "-i", str(gpu_index), "--reset-memory-clocks"], check=False)


def query_supported_sm_clocks_MHz(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> list[int]:
    """
    Returns a sorted list of supported SM clocks for the current device.
    This parses `nvidia-smi -q -d SUPPORTED_CLOCKS`.
    """
    require_nvidia_smi(smi)
    out = run_cmd([smi, "-i", str(gpu_index), "-q", "-d", "SUPPORTED_CLOCKS"], check=True).stdout
    # Look for lines like: "Graphics : 2100 MHz"
    clocks: set[int] = set()
    for line in out.splitlines():
        m = re.search(r"Graphics\s*:\s*(\d+)\s*MHz", line)
        if m:
            clocks.add(int(m.group(1)))
    return sorted(clocks)


def query_supported_mem_clocks_MHz(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> list[int]:
    require_nvidia_smi(smi)
    out = run_cmd([smi, "-i", str(gpu_index), "-q", "-d", "SUPPORTED_CLOCKS"], check=True).stdout
    # Lines like: "Memory : 1215 MHz"
    clocks: set[int] = set()
    for line in out.splitlines():
        m = re.search(r"Memory\s*:\s*(\d+)\s*MHz", line)
        if m:
            clocks.add(int(m.group(1)))
    return sorted(clocks)


def query_pcie_link(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> dict[str, Any]:
    require_nvidia_smi(smi)
    out = run_cmd(
        [smi, "-i", str(gpu_index), "--query-gpu=pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits"]
    ).stdout.strip()
    parts = [p.strip() for p in (out or "").split(",")] if out else []
    def _maybe_int(s: str | None) -> int | None:
        if s is None:
            return None
        try:
            return int(str(s).strip())
        except Exception:
            return None

    gen = _maybe_int(parts[0]) if parts else None
    width = _maybe_int(parts[1]) if len(parts) > 1 else None
    return {"pcie_gen_cur": gen, "pcie_width_cur": width}


def query_power_draw_W(*, gpu_index: int = 0, smi: str = "nvidia-smi") -> float | None:
    """
    Instantaneous power draw in Watts via nvidia-smi.
    Note: polling nvidia-smi has overhead and limited internal update cadence.
    """
    require_nvidia_smi(smi)
    out = run_cmd(
        [smi, "-i", str(gpu_index), "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        check=True,
    ).stdout.strip()
    try:
        return float(out)
    except Exception:
        return None

