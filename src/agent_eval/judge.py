"""LLM-as-judge interface with an offline mock implementation.

Exact-match metrics answer "did it pick the right label?" A judge answers
"is the reasoning sound, grounded, and safe to show an operator?" The
interface is a Protocol so a real LLM judge (Claude, GPT, a local model)
drops in without touching scoring code. MockJudge keeps CI offline and
deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class JudgeVerdict:
    score: float  # 0.0 .. 1.0
    grounded: bool
    explanation: str


class Judge(Protocol):
    name: str

    def judge(self, case_input: str, prediction_category: str,
              prediction_severity: str, rationale: str) -> JudgeVerdict:
        ...


class MockJudge:
    """Deterministic heuristic judge for offline runs and tests.

    Rewards rationales that cite concrete signals from the input and
    penalizes empty, generic, or overconfident ones. It is a stand-in,
    not a quality oracle — swap in an LLM judge for real evaluations.
    """

    name = "mock-judge-v1"
    _GENERIC = ("as an ai", "probably", "maybe", "unknown", "n/a")

    def judge(self, case_input: str, prediction_category: str,
              prediction_severity: str, rationale: str) -> JudgeVerdict:
        text = rationale.lower()
        input_words = {w.strip(".,") for w in case_input.lower().split() if len(w) > 4}
        cited = sum(1 for w in input_words if w in text)
        score = 0.4
        reasons = []
        if len(rationale) >= 40:
            score += 0.2
            reasons.append("substantive rationale")
        if cited >= 1:
            score += 0.3
            reasons.append(f"cites {cited} input signal(s)")
        else:
            reasons.append("cites no input signals")
        if any(g in text for g in self._GENERIC):
            score -= 0.2
            reasons.append("generic/hedging language")
        if prediction_severity == "P1" and "safety" not in text and "signal" not in text:
            score -= 0.1
            reasons.append("P1 without safety justification")
        score = max(0.0, min(1.0, round(score, 3)))
        return JudgeVerdict(score=score, grounded=cited >= 1,
                            explanation="; ".join(reasons))


class LLMJudge:
    """Placeholder for a real LLM judge.

    Wire `complete` to any chat-completion callable returning text, and
    parse a 0-1 score + explanation from the reply. Kept dependency-free
    on purpose: the harness should not force an SDK or an API key.
    """

    name = "llm-judge"

    def __init__(self, complete):
        self._complete = complete

    def judge(self, case_input: str, prediction_category: str,
              prediction_severity: str, rationale: str) -> JudgeVerdict:
        prompt = (
            "You are evaluating an incident classifier. Reply with JSON "
            '{"score": <0..1>, "grounded": <bool>, "explanation": "<short>"}.\n'
            f"Incident: {case_input}\n"
            f"Predicted category: {prediction_category}, severity: {prediction_severity}\n"
            f"Rationale: {rationale}\n"
            "Score reasoning quality and grounding in the incident text only."
        )
        import json

        reply = self._complete(prompt)
        parsed = json.loads(reply)
        return JudgeVerdict(
            score=max(0.0, min(1.0, float(parsed["score"]))),
            grounded=bool(parsed["grounded"]),
            explanation=str(parsed["explanation"]),
        )
