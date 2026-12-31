import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval.classifier import Prediction, RuleClassifier  # noqa: E402
from agent_eval.dataset import Case, load_dataset  # noqa: E402
from agent_eval.judge import LLMJudge, MockJudge  # noqa: E402
from agent_eval.report import render_json, render_markdown  # noqa: E402
from agent_eval.scoring import check_gates, evaluate  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "golden_incidents.jsonl"


class StubSystem:
    name = "stub"

    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, text):
        category, severity = self.mapping[text]
        return Prediction(category, severity, f"stub rationale citing {text.split()[0]}")


class TestDataset(unittest.TestCase):
    def test_golden_set_loads_and_covers_all_severities(self):
        cases = load_dataset(DATA)
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual({c.expected_severity for c in cases}, {"P1", "P2", "P3", "P4"})

    def test_duplicate_ids_and_bad_labels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            row = {"id": "x", "input": "fire", "expected_category": "safety",
                   "expected_severity": "P1"}
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(path)
            row["expected_severity"] = "P9"
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                load_dataset(path)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.cases = [
            Case("a", "fire at gate", "safety", "P1"),
            Case("b", "queue backlog", "throughput", "P3"),
            Case("c", "intercom crackling", "equipment", "P4"),
        ]

    def test_perfect_system_scores_one(self):
        system = StubSystem({"fire at gate": ("safety", "P1"),
                             "queue backlog": ("throughput", "P3"),
                             "intercom crackling": ("equipment", "P4")})
        report = evaluate(system, self.cases)
        self.assertEqual(report.exact_match_rate, 1.0)
        self.assertEqual(report.dangerous_undercalls, [])

    def test_dangerous_undercall_detected(self):
        system = StubSystem({"fire at gate": ("safety", "P4"),
                             "queue backlog": ("throughput", "P3"),
                             "intercom crackling": ("equipment", "P4")})
        report = evaluate(system, self.cases)
        self.assertEqual([r.case.case_id for r in report.dangerous_undercalls], ["a"])
        self.assertLess(report.severity_accuracy, 1.0)

    def test_confusion_matrix_and_per_class(self):
        report = evaluate(RuleClassifier(), load_dataset(DATA))
        matrix = report.confusion_matrix("severity")
        self.assertEqual(sum(sum(row.values()) for row in matrix.values()), report.total)
        metrics = report.per_class_metrics("severity")
        self.assertEqual(set(metrics), {"P1", "P2", "P3", "P4"})

    def test_baseline_clears_default_gates_on_golden_set(self):
        report = evaluate(RuleClassifier(), load_dataset(DATA))
        outcomes = check_gates(report, ["severity_accuracy>=0.75",
                                        "dangerous_undercalls==0"])
        self.assertTrue(all(passed for _, passed, _ in outcomes), outcomes)

    def test_gate_parsing_errors(self):
        report = evaluate(RuleClassifier(), self.cases)
        with self.assertRaises(ValueError):
            check_gates(report, ["severity_accuracy>0.5"])
        with self.assertRaises(ValueError):
            check_gates(report, ["vibes>=1"])


class TestJudge(unittest.TestCase):
    def test_mock_judge_rewards_grounded_rationale(self):
        judge = MockJudge()
        grounded = judge.judge("Camera cluster offline at inspection lanes",
                               "network", "P2",
                               "Camera cluster offline and stopped streaming; "
                               "network outage signal.")
        generic = judge.judge("Camera cluster offline at inspection lanes",
                              "network", "P2", "Probably fine, maybe unknown.")
        self.assertGreater(grounded.score, generic.score)
        self.assertTrue(grounded.grounded)

    def test_llm_judge_parses_reply(self):
        judge = LLMJudge(lambda prompt: json.dumps(
            {"score": 0.9, "grounded": True, "explanation": "cites signals"}))
        verdict = judge.judge("fire", "safety", "P1", "fire signal")
        self.assertEqual(verdict.score, 0.9)


class TestReport(unittest.TestCase):
    def test_markdown_and_json_render(self):
        report = evaluate(RuleClassifier(), load_dataset(DATA))
        gates = check_gates(report, ["dangerous_undercalls==0"])
        markdown = render_markdown(report, gates)
        self.assertIn("confusion matrix", markdown)
        self.assertIn("Regression gates", markdown)
        payload = json.loads(render_json(report, gates))
        self.assertEqual(payload["total"], report.total)
        self.assertIn("severity_confusion_matrix", payload)


if __name__ == "__main__":
    unittest.main()
