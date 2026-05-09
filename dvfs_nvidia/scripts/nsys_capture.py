from __future__ import annotations

from pathlib import Path
from typing import Any

from .util import run_cmd, safe_filename, which


def capture(
    *,
    nsys_path: str,
    out_dir: Path,
    tag: str,
    cmd: list[str],
    profile_args: list[str],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Capture an Nsight Systems trace. Best-effort: if nsys isn't available, return status=skipped.
    """
    if which(nsys_path) is None and nsys_path != "nsys":
        return {"status": "skipped", "reason": "nsys_not_found"}
    if which("nsys") is None and nsys_path == "nsys":
        return {"status": "skipped", "reason": "nsys_not_found"}

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / safe_filename(tag)
    full_cmd = [nsys_path, *profile_args, "-o", str(base), "--", *cmd]
    p = run_cmd(full_cmd, check=False, env=env)
    return {
        "status": "ok" if p.returncode == 0 else "error",
        "returncode": p.returncode,
        "cmd": full_cmd,
        "stdout": p.stdout[-4000:],
        "stderr": p.stderr[-4000:],
        "outputs": {
            "qdrep": str(base) + ".qdrep",
            "sqlite": str(base) + ".sqlite",
        },
    }

