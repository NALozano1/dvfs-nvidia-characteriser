from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import platform
import re
import shlex
import subprocess
import uuid
from pathlib import Path
from typing import Any, Iterable


class CommandError(RuntimeError):
    def __init__(self, cmd: list[str], returncode: int, stdout: str, stderr: str):
        super().__init__(f"Command failed rc={returncode}: {shlex.join(cmd)}")
        self.cmd = cmd
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def which(cmd: str) -> str | None:
    from shutil import which as _which

    return _which(cmd)


def run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    check: bool = True,
    timeout_s: float | None = None,
) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        timeout=timeout_s,
    )
    if check and p.returncode != 0:
        raise CommandError(cmd, p.returncode, p.stdout, p.stderr)
    return p


def utc_now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat()


def utc_now_compact() -> str:
    # Example: 20260409T162233Z
    return _dt.datetime.now(tz=_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_run_id() -> str:
    return uuid.uuid4().hex


def ensure_dir(p: str | Path) -> Path:
    pp = Path(p)
    pp.mkdir(parents=True, exist_ok=True)
    return pp


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def safe_filename(s: str) -> str:
    s2 = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return s2[:180] if len(s2) > 180 else s2


def make_run_subdir_name(*, hostname: str, gpu_name: str, gpu_uuid: str, prefix: str | None = None) -> str:
    base = f"{utc_now_compact()}_{hostname}_{gpu_name}_{gpu_uuid}"
    if prefix:
        base = f"{prefix}_{base}"
    return safe_filename(base)


def host_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now_iso(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cwd": os.getcwd(),
    }


@dataclasses.dataclass(frozen=True)
class TrialKey:
    gpu_uuid: str
    benchmark: str
    gpu_clock_MHz: int
    mem_clock_MHz: int
    trial_idx: int

