"""Scoring: exact match, severity accuracy, confusion matrix, gates.

Severity errors are not symmetric. Under-calling a P1 (safety) is far
worse than over-calling a P4, so the report tracks dangerous
under-classification separately and gates can fail on it alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .classifier import CATEGORIES, SEVERITIES, Prediction
from .dataset import Case
from .judge import Judge, MockJudge


@dataclass
class CaseResult:
    case: Case
    prediction: Prediction
    category_correct: bool
    severity_correct: bool
    severity_distance: int  # predicted index - expected index; >0 = under-called
    judge_score: float
    judge_grounded: bool


@dataclass
class EvalReport:
    system_name: str
    judge_name: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def exact_match_rate(self) -> float:
        return _rate(r.category_correct and r.severity_correct for r in self.results)

    @property
    def category_accuracy(self) -> float:
        return _rate(r.category_correct for r in self.results)

    @property
    def severity_accuracy(self) -> float:
        return _rate(r.severity_correct for r in self.results)

    @property
    def severity_within_one_rate(self) -> float:
        return _rate(abs(r.severity_distance) <= 1 for r in self.results)

    @property
    def dangerous_undercalls(self) -> list[CaseResult]:
        """Expected P1/P2 predicted two or more levels too low."""
        return [
            r for r in self.results
            if r.case.expected_severity in ("P1", "P2") and r.severity_distance >= 2
        ]

    @property
    def mean_judge_score(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.judge_score for r in self.results) / len(self.results), 3)

    def confusion_matrix(self, field_name: str = "severity") -> dict[str, dict[str, int]]:
        labels = SEVERITIES if field_name == "severity" else CATEGORIES
        matrix = {expected: {predicted: 0 for predicted in labels} for expected in labels}
        for r in self.results:
            expected = getattr(r.case, f"expected_{field_name}")
            predicted = getattr(r.prediction, field_name)
            matrix[expected][predicted] += 1
        return matrix

    def per_class_metrics(self, field_name: str = "severity") -> dict[str, dict[str, float]]:
        matrix = self.confusion_matrix(field_name)
        labels = list(matrix)
        metrics = {}
        for label in labels:
            tp = matrix[label][label]
            fp = sum(matrix[other][label] for other in labels if other != label)
            fn = sum(matrix[label][other] for other in labels if other != label)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            metrics[label] = {
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
                "support": tp + fn,
            }
        return metrics

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not (r.category_correct and r.severity_correct)]


def _rate(flags) -> float:
    flags = list(flags)
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def evaluate(system, cases: list[Case], judge: Judge | None = None) -> EvalReport:
    judge = judge or MockJudge()
    report = EvalReport(system_name=getattr(system, "name", type(system).__name__),
                        judge_name=judge.name)
    for case in cases:
        prediction = system.predict(case.input)
        verdict = judge.judge(case.input, prediction.category,
                              prediction.severity, prediction.rationale)
        report.results.append(CaseResult(
            case=case,
            prediction=prediction,
            category_correct=prediction.category == case.expected_category,
            severity_correct=prediction.severity == case.expected_severity,
            severity_distance=SEVERITIES.index(prediction.severity)
            - SEVERITIES.index(case.expected_severity),
            judge_score=verdict.score,
            judge_grounded=verdict.grounded,
        ))
    return report


# --- Regression gates ---------------------------------------------------------
# Gate spec examples: "severity_accuracy>=0.85", "dangerous_undercalls==0",
# "exact_match_rate>=0.7", "mean_judge_score>=0.6"

_GATE_METRICS = {
    "exact_match_rate": lambda r: r.exact_match_rate,
    "category_accuracy": lambda r: r.category_accuracy,
    "severity_accuracy": lambda r: r.severity_accuracy,
    "severity_within_one_rate": lambda r: r.severity_within_one_rate,
    "mean_judge_score": lambda r: r.mean_judge_score,
    "dangerous_undercalls": lambda r: len(r.dangerous_undercalls),
}


def check_gates(report: EvalReport, gates: list[str]) -> list[tuple[str, bool, float]]:
    outcomes = []
    for gate in gates:
        for op in (">=", "<=", "=="):
            if op in gate:
                name, _, raw = gate.partition(op)
                break
        else:
            raise ValueError(f"Gate {gate!r} needs one of >=, <=, ==")
        name = name.strip()
        if name not in _GATE_METRICS:
            raise ValueError(f"Unknown gate metric {name!r}. Known: {sorted(_GATE_METRICS)}")
        threshold = float(raw)
        value = _GATE_METRICS[name](report)
        passed = {">=": value >= threshold, "<=": value <= threshold,
                  "==": value == threshold}[op]
        outcomes.append((gate, passed, value))
    return outcomes
