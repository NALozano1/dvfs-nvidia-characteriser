from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .sweep import _resolve_ncu_executable_path
from .util import which


def _ncu_resolved_exists(ncu: str) -> bool:
    p = Path(ncu)
    if p.is_file() and os.access(p, os.X_OK):
        return True
    return which(ncu) is not None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())

    missing: list[str] = []
    ncu_path = _resolve_ncu_executable_path(str(cfg["ncu"].get("path", "ncu")))
    for tool in ["nvidia-smi", ncu_path]:
        if tool == "nvidia-smi":
            if which(tool) is None:
                missing.append(tool)
        elif not _ncu_resolved_exists(tool):
            missing.append(tool)

    # nvcc is needed for building benches; validate it separately
    if which("nvcc") is None:
        missing.append("nvcc")

    if missing:
        print("Missing tools:", ", ".join(sorted(set(missing))))
        return 2

    print("OK: required tools found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

