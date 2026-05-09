"""Tests for device capture post-processing (no GPU)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from dvfs_nvidia.scripts.build_device_perf_table import build_table


def test_build_table_clock_qc_ok(tmp_path: Path) -> None:
    nv = {"sm_clock_MHz": 2100, "mem_clock_MHz": 9000}
    rows = [
        {
            "run_id": "r1",
            "gpu_uuid": "u1",
            "benchmark": "fp32_fma",
            "gpu_clock_MHz": "2100",
            "mem_clock_MHz": "9000",
            "nvml_post": json.dumps(nv),
            "bench_out": json.dumps({"benchmark": "fp32_fma", "flops_s": 1e12}),
        }
    ]
    table, meta = build_table(rows, clock_tolerance_mhz=25)
    assert len(table) == 1
    assert table[0]["clock_qc"] == "ok"
    assert table[0]["achieved_sm_MHz"] == 2100
    assert meta["fixed_mem_clock_MHz"] == 9000


def test_build_table_clock_mismatch(tmp_path: Path) -> None:
    rows = [
        {
            "run_id": "r1",
            "gpu_uuid": "u1",
            "benchmark": "fp32_fma",
            "gpu_clock_MHz": "2100",
            "mem_clock_MHz": "9000",
            "nvml_post": json.dumps({"sm_clock_MHz": 1800}),
            "bench_out": "{}",
        }
    ]
    table, _ = build_table(rows, clock_tolerance_mhz=25)
    assert table[0]["clock_qc"] == "mismatch"


def test_end_to_end_csv_scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "run.json").write_text(json.dumps({"run_id": "x"}) + "\n")
    (tmp_path / "manifests" / "device_props.json").write_text(json.dumps({"schema_version": 1}) + "\n")

    results = tmp_path / "results.csv"
    with results.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "run_id",
                "gpu_uuid",
                "benchmark",
                "gpu_clock_MHz",
                "mem_clock_MHz",
                "pcie_gen_cur",
                "pcie_width_cur",
                "nvml_pre",
                "nvml_post",
                "bench_out",
                "health_pre",
                "health_post",
                "health_delta",
                "dcgm_pre",
                "dcgm_post",
                "nsys",
                "multiproc",
                "transition_on_lock",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "run_id": "x",
                "gpu_uuid": "u",
                "benchmark": "mem_bw",
                "gpu_clock_MHz": "1500",
                "mem_clock_MHz": "8000",
                "pcie_gen_cur": "4",
                "pcie_width_cur": "16",
                "nvml_pre": "{}",
                "nvml_post": json.dumps({"sm_clock_MHz": 1500}),
                "bench_out": json.dumps({"bw_GBs_est": 500.0}),
                "health_pre": "{}",
                "health_post": "{}",
                "health_delta": "{}",
                "dcgm_pre": "{}",
                "dcgm_post": "{}",
                "nsys": "{}",
                "multiproc": "{}",
                "transition_on_lock": "{}",
            }
        )
        w.writerow(
            {
                "run_id": "x",
                "gpu_uuid": "u",
                "benchmark": "int32_mad",
                "gpu_clock_MHz": "1500",
                "mem_clock_MHz": "8000",
                "pcie_gen_cur": "4",
                "pcie_width_cur": "16",
                "nvml_pre": "{}",
                "nvml_post": json.dumps({"sm_clock_MHz": 1500}),
                "bench_out": json.dumps({"ops_s": 1.23e12}),
                "health_pre": "{}",
                "health_post": "{}",
                "health_delta": "{}",
                "dcgm_pre": "{}",
                "dcgm_post": "{}",
                "nsys": "{}",
                "multiproc": "{}",
                "transition_on_lock": "{}",
            }
        )

    monkeypatch.setattr(sys, "argv", ["build_device_perf_table.py", "--sweep-dir", str(tmp_path)])
    from dvfs_nvidia.scripts.build_device_perf_table import main as build_main

    assert build_main() == 0
    assert (tmp_path / "device_perf_by_sm.json").is_file()

    monkeypatch.setattr(sys, "argv", ["map_simulator_inputs.py", "--sweep-dir", str(tmp_path)])
    from dvfs_nvidia.scripts.map_simulator_inputs import main as map_main

    assert map_main() == 0
    assert (tmp_path / "simulator_mapping.json").is_file()
