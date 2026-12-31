"""Golden dataset loading and validation.

A golden set is the contract: human-labeled cases the system must keep
getting right across prompt, model, and code changes. Loading validates
strictly so a malformed case fails loudly instead of silently skewing
metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .classifier import CATEGORIES, SEVERITIES


@dataclass
class Case:
    case_id: str
    input: str
    expected_category: str
    expected_severity: str
    notes: str = ""


def load_dataset(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            case = Case(
                case_id=row["id"],
                input=row["input"],
                expected_category=row["expected_category"],
                expected_severity=row["expected_severity"],
                notes=row.get("notes", ""),
            )
            if case.case_id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate case id {case.case_id!r}")
            seen.add(case.case_id)
            if case.expected_category not in CATEGORIES:
                raise ValueError(f"{path}:{lineno}: bad category {case.expected_category!r}")
            if case.expected_severity not in SEVERITIES:
                raise ValueError(f"{path}:{lineno}: bad severity {case.expected_severity!r}")
            if not case.input.strip():
                raise ValueError(f"{path}:{lineno}: empty input")
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no cases found")
    return cases
