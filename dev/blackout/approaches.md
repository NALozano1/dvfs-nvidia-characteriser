# Approaches to determining “compute blackout” during GPU frequency scaling

This note lists **distinct operational definitions** of blackout and **how each could be measured**, with trade-offs. Pick one definition before building tooling; they are **not interchangeable**.

---

## 1. Why “blackout” is ambiguous

“Blackout” could mean any of:

| Meaning | Rough question |
|--------|------------------|
| **A. Host cannot issue the next lock** | How long does `nvidia-smi --lock-gpu-clocks` block the calling process? |
| **B. Telemetry says clocks not at target** | How long until NVML reports stable target SM clock (your existing `settle_time_ms`)? |
| **C. CUDA work is stalled or not executed** | Are kernel launches delayed, dropped, or run at uncertain clocks during the transition? |
| **D. Throughput is zero or unusable** | Does utilization / IPC / kernel completion rate hit zero (or a threshold) for some window? |

Only **C** (and sometimes **D**) match the colloquial “device locked out from compute.” **A** and **B** are easier to measure but **do not prove** C.

---

## 2. Approach: host lock command duration

**Definition:** Wall-clock time from invoking `nvidia-smi --lock-gpu-clocks` until the **subprocess exits** (success or failure).

**What it captures:** Scheduler + driver entry latency for accepting the lock request; the calling thread is blocked for this interval.

**What it does not capture:** How long the GPU takes to finish slewing clocks, whether SMs stop accepting work, or NVML agreement with target.

**How to measure:** Wrap `run_cmd([nvidia-smi, ...])` with `time.perf_counter()`; see `scripts/measure_reclock_overhead.py`.

**Typical scale:** Often tens of milliseconds on a healthy system (varies with driver and permission path).

---

## 3. Approach: NVML “settle time” (existing harness)

**Definition:** Time from the start of `measure_settle_time()` until **K consecutive** NVML samples (with spacing `sample_period_ms`) report SM (and optionally memory) clocks equal to targets.

**What it captures:** **Observable clock stability** under your polling rule—useful for “when can I trust the reported frequency?”

**What it does not capture:** Mandatory GPU idle; CUDA may still run during much of this window. This is **not** a blackout metric unless you equate “stable NVML read” with “safe to compute” by policy (a modeling choice, not a hardware guarantee).

**How to measure:** Already implemented in `clock_transitions.measure_settle_time`; exported as `settle_time_ms` in CSVs.

**Typical scale:** Often ~100–200 ms in your sweeps (first transitions can be larger).

---

## 4. Approach: gap in CUDA kernel completion timestamps

**Definition:** While a frequency change is triggered, the **elapsed time between successive completions** of a repeating workload exceeds a baseline (or a timeout occurs).

**What it captures:** Direct evidence that **something** delayed GPU-side progress—closer to a blackout or “effective stall” for that workload.

**Design sketch:**

1. **GPU-resident loop:** A CUDA process launches a tiny kernel repeatedly (or a short chain) and records completion times (events + `cudaEventSynchronize`, or CPU timestamps after sync).
2. **Trigger:** Another thread or process issues `nvidia-smi --lock-gpu-clocks` (or NVML clock API if used) between iterations.
3. **Analysis:** Compare inter-completion gaps during the lock window vs a steady-state baseline; flag gaps above a threshold (e.g. 99th percentile of idle jitter).

**Caveats:** Must control for **CPU scheduling**, **single vs multi-stream**, and **persistence** of the CUDA context. Cross-process lock (separate `nvidia-smi`) matches your real control path.

**Status in repo:** Not implemented; strongest candidate if the research question is “can compute not complete for X ms?”

---

## 5. Approach: launch latency spike around the transition

**Definition:** Increase in **time per launch** (or time to first completion) for a minimal kernel, measured immediately before vs after the lock request.

**What it captures:** Scheduler/driver overhead or queueing effects; sensitive but **not** the same as zero throughput unless launches fail.

**How to measure:** Extend `transition_probe` or `launch_latency` to bracket `nvidia-smi` with timed launches; compare distributions (not only means).

**Caveats:** Confounded by thermal state, boost behavior, and whether clocks have settled per NVML.

---

## 6. Approach: NVML utilization / power / clock traces

**Definition:** Infer “no compute” from **GPU utilization percentage** or **power** dropping during the transition window.

**What it captures:** Coarse activity level; **utilization is sampled slowly** (often ~1 Hz or similar in NVML) and may **miss** short stalls. A 5 ms blackout might be invisible.

**How to measure:** High-frequency polling loop (respect NVML limits), aligned in time with lock issuance; correlate with settle traces in `*_events_long.csv`.

**Caveats:** Utilization ≠ “no useful compute”; memory copy or system work can keep utilization nonzero.

---

## 7. Approach: vendor profilers and accounting modes

**Definition:** Use **Nsight Systems**, **Nsight Compute**, **DCGM** field groups, or **GPU accounting** (where available) to see **stall reasons**, **SM idle**, or **context switch** events around the lock.

**What it captures:** Richer causality if the tool exposes events aligned to power/clock changes on your SKU.

**Caveats:** Setup cost; some signals are datacenter-only or driver-specific.

---

## 8. Comparison (summary)

| Approach | Closer to “blackout”? | Ease | Notes |
|----------|------------------------|------|--------|
| Lock subprocess duration | No (host only) | Easy | `measure_reclock_overhead.py` |
| NVML settle time | No (telemetry) | Done | `settle_time_ms` |
| CUDA completion gaps | **Yes (operational)** | Medium | Needs new experiment |
| Launch latency spike | Partial | Medium | Confounded by clocks |
| NVML utilization | Weak | Easy–medium | Often too coarse |
| Nsight / DCGM | Strong if available | Hard | Best for deep dives |

---

## 9. Recommended path for this project

1. **Keep** reporting **settle_time_ms** and **lock command duration** as separate quantities with **explicit labels** (never call them “blackout” without qualification).
2. **Add** a small **CUDA gap experiment** (section 4) as the first serious blackout proxy, with a fixed definition document in this folder when the prototype lands.
3. **Optionally** correlate NVML event traces from existing runs with **wall-clock time of lock** (if logged) to see whether settle duration aligns with gaps in reported clocks—not blackout, but tightens the story.

---

## 10. Glossary (short)

- **Lock request:** User/driver action to set a target (e.g. `nvidia-smi --lock-gpu-clocks`).
- **Settle (this repo):** NVML reads target for K consecutive polls.
- **Blackout (recommended usage):** Interval during which **GPU-side progress** on a reference workload is absent or exceeds a threshold—**must be defined per experiment**.

---

*Last updated: ongoing; revise as prototypes land.*
