"""Baseline incident classifier under evaluation.

A small deterministic rule classifier so the harness runs end-to-end
offline. In real use this slot holds whatever system is being evaluated:
an LLM prompt, a VLM pipeline, a fine-tuned model, or a vendor API.
The harness only requires the `predict(text) -> Prediction` shape.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Prediction:
    category: str
    severity: str
    rationale: str


CATEGORIES = ("safety", "equipment", "network", "software", "throughput")
SEVERITIES = ("P1", "P2", "P3", "P4")

_CATEGORY_TERMS = {
    "safety": ("injury", "injured", "near-miss", "near miss", "pedestrian", "fire",
               "smoke", "collision", "hazard", "medical", "trapped"),
    "equipment": ("barrier", "arm", "intercom", "printer", "kiosk", "sensor",
                  "motor", "gate motor", "turnstile", "scale"),
    "network": ("offline", "switch", "network", "streaming", "connectivity",
                "packet", "latency", "dns", "vpn"),
    "software": ("ocr", "misread", "model", "dashboard", "software", "deploy",
                 "confidence", "api", "database", "login"),
    "throughput": ("queue", "backlog", "wait time", "congestion", "throughput",
                   "trucks waiting", "bottleneck", "traffic", "rerouted", "delays"),
}

_SEVERITY_RULES = (
    ("P1", ("injury", "injured", "near-miss", "near miss", "fire", "collision",
            "trapped", "medical", "pedestrian struck")),
    ("P2", ("offline", "outage", "not responding", "stopped streaming", "all gates",
            "power loss", "site-wide", "lane closed", "barrier arm", "tunnel down",
            "cannot reach")),
    ("P3", ("queue", "backlog", "misread", "slow", "intermittent", "degraded",
            "confidence", "rerouted", "lagging", "bottleneck", "congestion",
            "hazard", "login failures")),
)


class RuleClassifier:
    """Keyword baseline. Deliberately imperfect — the harness should catch it."""

    name = "rule-baseline-v1"

    def predict(self, text: str) -> Prediction:
        lowered = text.lower()
        scores = {
            category: sum(term in lowered for term in terms)
            for category, terms in _CATEGORY_TERMS.items()
        }
        category = max(scores, key=lambda c: scores[c]) if max(scores.values()) else "software"
        severity = "P4"
        matched: list[str] = []
        for level, terms in _SEVERITY_RULES:
            hits = [t for t in terms if t in lowered]
            if hits:
                severity, matched = level, hits
                break
        rationale = (
            f"Category '{category}' from keyword score {scores[category]}; "
            f"severity {severity} from signals: {', '.join(matched) or 'none (default)'}."
        )
        return Prediction(category=category, severity=severity, rationale=rationale)
