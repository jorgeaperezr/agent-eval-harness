"""Markdown + JSON report rendering."""

from __future__ import annotations

import json

from .scoring import EvalReport


def _matrix_table(matrix: dict[str, dict[str, int]]) -> list[str]:
    labels = list(matrix)
    lines = [
        "| expected \\ predicted | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    for expected in labels:
        row = " | ".join(str(matrix[expected][predicted]) for predicted in labels)
        lines.append(f"| **{expected}** | {row} |")
    return lines


def render_markdown(report: EvalReport, gates: list[tuple[str, bool, float]] | None = None) -> str:
    lines = [
        f"# Evaluation report — {report.system_name}",
        "",
        f"- Cases: **{report.total}**  ·  Judge: `{report.judge_name}`",
        f"- Exact match (category + severity): **{report.exact_match_rate:.1%}**",
        f"- Category accuracy: **{report.category_accuracy:.1%}**",
        f"- Severity accuracy: **{report.severity_accuracy:.1%}** "
        f"(within one level: {report.severity_within_one_rate:.1%})",
        f"- Mean judge score: **{report.mean_judge_score:.2f}**",
        f"- Dangerous undercalls (expected P1/P2, predicted 2+ levels low): "
        f"**{len(report.dangerous_undercalls)}**",
        "",
        "## Severity confusion matrix",
        "",
        *_matrix_table(report.confusion_matrix("severity")),
        "",
        "## Category confusion matrix",
        "",
        *_matrix_table(report.confusion_matrix("category")),
        "",
        "## Per-severity metrics",
        "",
        "| severity | precision | recall | F1 | support |",
        "|---|---|---|---|---|",
    ]
    for label, m in report.per_class_metrics("severity").items():
        lines.append(f"| {label} | {m['precision']:.2f} | {m['recall']:.2f} | "
                     f"{m['f1']:.2f} | {m['support']} |")
    if gates:
        lines += ["", "## Regression gates", ""]
        for gate, passed, value in gates:
            lines.append(f"- {'✅' if passed else '❌'} `{gate}` (actual: {value})")
    failures = report.failures()
    lines += ["", f"## Failures ({len(failures)})", ""]
    if not failures:
        lines.append("None — every golden case passed.")
    for r in failures:
        lines.append(
            f"- `{r.case.case_id}` expected {r.case.expected_category}/{r.case.expected_severity}, "
            f"got {r.prediction.category}/{r.prediction.severity} — {r.case.input!r}"
        )
    lines.append("")
    return "\n".join(lines)


def render_json(report: EvalReport, gates: list[tuple[str, bool, float]] | None = None) -> str:
    payload = {
        "system": report.system_name,
        "judge": report.judge_name,
        "total": report.total,
        "exact_match_rate": report.exact_match_rate,
        "category_accuracy": report.category_accuracy,
        "severity_accuracy": report.severity_accuracy,
        "severity_within_one_rate": report.severity_within_one_rate,
        "mean_judge_score": report.mean_judge_score,
        "dangerous_undercalls": [r.case.case_id for r in report.dangerous_undercalls],
        "severity_confusion_matrix": report.confusion_matrix("severity"),
        "category_confusion_matrix": report.confusion_matrix("category"),
        "per_severity_metrics": report.per_class_metrics("severity"),
        "gates": [{"gate": g, "passed": p, "actual": v} for g, p, v in (gates or [])],
        "failures": [
            {
                "case_id": r.case.case_id,
                "input": r.case.input,
                "expected": [r.case.expected_category, r.case.expected_severity],
                "predicted": [r.prediction.category, r.prediction.severity],
                "rationale": r.prediction.rationale,
                "judge_score": r.judge_score,
            }
            for r in report.failures()
        ],
    }
    return json.dumps(payload, indent=2)
