from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


try:
    import pynvml  # type: ignore
except Exception:  # pragma: no cover
    pynvml = None


@dataclass
class NvmlSnapshot:
    gpu_uuid: str
    name: str
    temperature_C: int | None
    power_W: float | None
    sm_clock_MHz: int | None
    mem_clock_MHz: int | None
    pstate: str | None
    utilization_gpu_pct: int | None
    utilization_mem_pct: int | None
    throttling_reasons: int | None
    timestamp_s: float


def _maybe_int(x: Any) -> int | None:
    try:
        return int(x)
    except Exception:
        return None


def _maybe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


class Nvml:
    def __init__(self, gpu_index: int = 0):
        if pynvml is None:
            raise RuntimeError("pynvml not available. Install nvidia-ml-py.")
        pynvml.nvmlInit()
        self._idx = gpu_index
        self._h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)

    def shutdown(self) -> None:
        if pynvml is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def gpu_uuid(self) -> str:
        return str(pynvml.nvmlDeviceGetUUID(self._h))

    def snapshot(self) -> NvmlSnapshot:
        ts = time.time()
        name = str(pynvml.nvmlDeviceGetName(self._h))
        uuid = str(pynvml.nvmlDeviceGetUUID(self._h))

        temp = None
        try:
            temp = _maybe_int(pynvml.nvmlDeviceGetTemperature(self._h, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass

        power_W = None
        try:
            mw = pynvml.nvmlDeviceGetPowerUsage(self._h)  # milliwatts
            power_W = _maybe_float(mw) / 1000.0 if mw is not None else None
        except Exception:
            pass

        sm = None
        mem = None
        try:
            sm = _maybe_int(pynvml.nvmlDeviceGetClockInfo(self._h, pynvml.NVML_CLOCK_SM))
            mem = _maybe_int(pynvml.nvmlDeviceGetClockInfo(self._h, pynvml.NVML_CLOCK_MEM))
        except Exception:
            pass

        pstate = None
        try:
            pstate = str(pynvml.nvmlDeviceGetPerformanceState(self._h))
        except Exception:
            pass

        util_gpu = None
        util_mem = None
        try:
            u = pynvml.nvmlDeviceGetUtilizationRates(self._h)
            util_gpu = _maybe_int(u.gpu)
            util_mem = _maybe_int(u.memory)
        except Exception:
            pass

        throttle = None
        try:
            throttle = _maybe_int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self._h))
        except Exception:
            pass

        return NvmlSnapshot(
            gpu_uuid=uuid,
            name=name,
            temperature_C=temp,
            power_W=power_W,
            sm_clock_MHz=sm,
            mem_clock_MHz=mem,
            pstate=pstate,
            utilization_gpu_pct=util_gpu,
            utilization_mem_pct=util_mem,
            throttling_reasons=throttle,
            timestamp_s=ts,
        )

