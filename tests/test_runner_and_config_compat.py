from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dvfs_nvidia.scripts.sweep import _resolve_ncu_executable_path, _resolve_ncu_per_frequency_capture


def test_resolve_ncu_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DVFS_NVIDIA_NCU_PATH", "/opt/nvidia/nsight-compute/2026.1.1/ncu")
    assert _resolve_ncu_executable_path("ncu") == "/opt/nvidia/nsight-compute/2026.1.1/ncu"


def test_resolve_ncu_explicit_config_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DVFS_NVIDIA_NCU_PATH", raising=False)
    assert _resolve_ncu_executable_path("/usr/bin/ncu") == "/usr/bin/ncu"


def test_ncu_pf_resolve_sections_default() -> None:
    cfg = {
        "ncu": {
            "all_metrics": {"enabled": False},
            "exhaustive_sections": {"enabled": False},
            "per_frequency": {"enabled": True},
        }
    }
    sec, use_all = _resolve_ncu_per_frequency_capture(cfg)
    assert use_all is False
    assert "SpeedOfLight" in sec


def test_ncu_pf_resolve_all_metrics() -> None:
    cfg = {
        "ncu": {
            "all_metrics": {"enabled": True},
            "per_frequency": {"enabled": True},
        }
    }
    sec, use_all = _resolve_ncu_per_frequency_capture(cfg)
    assert use_all is True


def test_config_rename_compatibility() -> None:
    repo = Path(__file__).resolve().parents[1]
    new_cfg = repo / "config" / "sweep_comprehensive_capture.json"
    old_cfg = repo / "config" / "sweep_overkill.json"

    assert new_cfg.exists()
    assert old_cfg.exists()

    new = json.loads(new_cfg.read_text())
    old = json.loads(old_cfg.read_text())

    # Old filename is deprecated but should still behave the same.
    assert old["output"]["out_dir"] == new["output"]["out_dir"] == "out_comprehensive_capture"
    assert old["benchmarks"]["enabled"] == new["benchmarks"]["enabled"]
    assert old["sweep"]["gpu_clock_step_MHz"] == new["sweep"]["gpu_clock_step_MHz"]


def test_multi_gpu_launcher_sets_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Import lazily so monkeypatch applies to module attributes.
    from dvfs_nvidia.scripts import run_multi_gpu_sweep as mg

    # Fake config file required by CLI
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"output": {"out_dir": "out_comprehensive_capture"}, "device": {}, "benchmarks": {"bin_dir": "bin"}}))

    monkeypatch.setattr(mg, "_gpu_count", lambda: 2)

    launches: list[dict[str, Any]] = []

    class _FakePopen:
        def __init__(self, cmd, env, text, stdout, stderr):  # noqa: ANN001
            launches.append({"cmd": cmd, "env": env})
            self.pid = 12345 + int(env["CUDA_VISIBLE_DEVICES"])
            self.stdout = io.StringIO("hello\n")

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(mg.subprocess, "Popen", _FakePopen)

    argv0 = sys.argv[:]
    try:
        sys.argv = ["run_multi_gpu_sweep.py", "--config", str(cfg), "--dry-run"]
        assert mg.main() == 0
    finally:
        sys.argv = argv0

    assert len(launches) == 2
    assert launches[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert launches[0]["env"]["DVFS_NVIDIA_GPU_INDEX"] == "0"
    assert launches[1]["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert launches[1]["env"]["DVFS_NVIDIA_GPU_INDEX"] == "1"

