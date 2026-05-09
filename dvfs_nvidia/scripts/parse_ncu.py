from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class NcuRow:
    kernel_name: str | None
    values: dict[str, str]


def _clean_header(h: str) -> str:
    return h.strip().strip('"')


def parse_ncu_csv(text: str) -> list[NcuRow]:
    """
    Parses `ncu --csv` output into rows.

    Nsight Compute CSV output varies across versions; this parser is intentionally permissive.
    It looks for the header line containing "Kernel Name" and uses it as the CSV header.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    # Find the first line that looks like a header row.
    header_idx = None
    for i, ln in enumerate(lines):
        if "Kernel Name" in ln or "Kernel" in ln and "Name" in ln:
            header_idx = i
            break
    if header_idx is None:
        # Fallback: attempt to parse everything as a CSV with first line header.
        header_idx = 0

    csv_text = "\n".join(lines[header_idx:]) + "\n"
    reader = csv.DictReader(io.StringIO(csv_text))
    out: list[NcuRow] = []
    for row in reader:
        if not row:
            continue
        cleaned = {(_clean_header(k) if k else ""): (v.strip() if isinstance(v, str) else str(v)) for k, v in row.items()}
        kernel = None
        for key in ("Kernel Name", "Kernel"):
            if key in cleaned and cleaned[key]:
                kernel = cleaned[key]
                break
        out.append(NcuRow(kernel_name=kernel, values=cleaned))
    return out


_NUM_RE = re.compile(r"^\s*(-?\d+(\.\d+)?([eE]-?\d+)?)\s*$")


def to_float_maybe(s: str) -> float | None:
    if s is None:
        return None
    if not isinstance(s, str):
        try:
            return float(s)  # type: ignore[arg-type]
        except Exception:
            return None
    if _NUM_RE.match(s):
        try:
            return float(s)
        except Exception:
            return None
    return None


def ncu_rows_to_long_metrics(
    rows: list[NcuRow],
    *,
    drop_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Convert parsed NCU rows into long-form metric entries:
      {kernel_name, metric_name, metric_value_raw, metric_value_float}
    """
    drop = drop_keys or set()
    long: list[dict[str, Any]] = []
    for r in rows:
        for k, v in r.values.items():
            if not k or k in drop:
                continue
            if k in ("ID", "Process ID", "Process Name", "Context", "Stream", "Grid Size", "Block Size"):
                continue
            if k in ("Kernel Name", "Kernel"):
                continue
            long.append(
                {
                    "kernel_name": r.kernel_name,
                    "metric_name": k,
                    "metric_value_raw": v,
                    "metric_value": to_float_maybe(v) if isinstance(v, str) else None,
                }
            )
    return long

