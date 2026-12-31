"""CLI: run the golden set, print a report, enforce regression gates.

Examples:
    python -m agent_eval run
    python -m agent_eval run --dataset data/golden_incidents.jsonl \
        --out report.md --json report.json \
        --gate severity_accuracy>=0.8 --gate dangerous_undercalls==0

Exit code is non-zero when any gate fails, so this drops straight into CI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .classifier import RuleClassifier
from .dataset import load_dataset
from .judge import MockJudge
from .report import render_json, render_markdown
from .scoring import check_gates, evaluate

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "data" / "golden_incidents.jsonl"
DEFAULT_GATES = ["severity_accuracy>=0.75", "dangerous_undercalls==0"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-eval",
                                     description="Evaluate an incident classifier on a golden set")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run evaluation")
    run.add_argument("--dataset", default=str(DEFAULT_DATASET))
    run.add_argument("--out", help="write Markdown report to this path")
    run.add_argument("--json", help="write JSON report to this path")
    run.add_argument("--gate", action="append", default=None,
                     help="regression gate, e.g. severity_accuracy>=0.85 (repeatable)")
    run.add_argument("--no-default-gates", action="store_true")
    args = parser.parse_args(argv)

    cases = load_dataset(args.dataset)
    report = evaluate(RuleClassifier(), cases, MockJudge())
    gates = args.gate if args.gate is not None else ([] if args.no_default_gates else DEFAULT_GATES)
    outcomes = check_gates(report, gates)

    markdown = render_markdown(report, outcomes)
    print(markdown)
    if args.out:
        Path(args.out).write_text(markdown, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(render_json(report, outcomes), encoding="utf-8")
    return 0 if all(passed for _, passed, _ in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
