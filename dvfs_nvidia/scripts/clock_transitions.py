from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from .nvml_telemetry import Nvml
from . import nvidia_smi


@dataclass(frozen=True)
class TransitionSample:
    t_ms: float
    sm_clock_MHz: int | None
    mem_clock_MHz: int | None
    pstate: str | None
    throttling_reasons: int | None
    power_draw_W: float | None = None
    power_sample_period_ms_effective: float | None = None


@dataclass(frozen=True)
class TransitionResult:
    status: str  # ok|timeout|no_nvml
    target_sm_MHz: int | None
    target_mem_MHz: int | None
    settle_time_ms: float | None
    samples: list[TransitionSample]
    notes: str | None = None


def measure_settle_time(
    *,
    nvml: Nvml | None,
    apply_change: Callable[[], None],
    target_sm_MHz: int | None,
    target_mem_MHz: int | None,
    sample_period_ms: float = 5.0,
    timeout_ms: float = 10_000.0,
    consecutive_matches: int = 5,
    power_sampling_enabled: bool = False,
    power_period_ms: float = 100.0,
    power_gpu_index: int = 0,
) -> TransitionResult:
    """
    Measure how long it takes for NVML-reported clocks to settle after `apply_change()`.

    This measures *observable* clock settling only. It cannot reveal internal GPU microcode steps
    such as cache flush operations; those are not exposed via public APIs.
    """
    if nvml is None:
        apply_change()
        return TransitionResult(
            status="no_nvml",
            target_sm_MHz=target_sm_MHz,
            target_mem_MHz=target_mem_MHz,
            settle_time_ms=None,
            samples=[],
            notes="NVML unavailable; cannot sample clocks.",
        )

    t0 = time.perf_counter()
    apply_change()

    samples: list[TransitionSample] = []
    ok_streak = 0
    settle_time_ms: float | None = None
    last_power_t: float | None = None
    last_power_ms: float | None = None

    while True:
        now = time.perf_counter()
        t_ms = (now - t0) * 1000.0
        snap = nvml.snapshot()
        power_W = None
        effective_ms = None
        if power_sampling_enabled:
            if last_power_t is None or (now - last_power_t) * 1000.0 >= max(0.0, power_period_ms):
                power_W = nvidia_smi.query_power_draw_W(gpu_index=power_gpu_index)
                effective_ms = None if last_power_ms is None else (t_ms - last_power_ms)
                last_power_t = now
                last_power_ms = t_ms
        samples.append(
            TransitionSample(
                t_ms=t_ms,
                sm_clock_MHz=snap.sm_clock_MHz,
                mem_clock_MHz=snap.mem_clock_MHz,
                pstate=snap.pstate,
                throttling_reasons=snap.throttling_reasons,
                power_draw_W=power_W,
                power_sample_period_ms_effective=effective_ms,
            )
        )

        sm_ok = True if target_sm_MHz is None else (snap.sm_clock_MHz == target_sm_MHz)
        mem_ok = True if target_mem_MHz is None else (snap.mem_clock_MHz == target_mem_MHz)
        if sm_ok and mem_ok:
            ok_streak += 1
            if ok_streak >= consecutive_matches:
                settle_time_ms = t_ms
                return TransitionResult(
                    status="ok",
                    target_sm_MHz=target_sm_MHz,
                    target_mem_MHz=target_mem_MHz,
                    settle_time_ms=settle_time_ms,
                    samples=samples,
                )
        else:
            ok_streak = 0

        if t_ms >= timeout_ms:
            return TransitionResult(
                status="timeout",
                target_sm_MHz=target_sm_MHz,
                target_mem_MHz=target_mem_MHz,
                settle_time_ms=None,
                samples=samples,
                notes="Timed out waiting for clocks to settle to targets.",
            )

        time.sleep(max(0.0, sample_period_ms / 1000.0))

