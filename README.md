# Agent Eval Harness

A small, dependency-free evaluation harness for LLM/agent classifiers — built
around one production lesson: **you cannot ship agent behavior you cannot
regression-test.** Every prompt tweak, model swap, or rule change runs against
a human-labeled golden set, and CI fails if quality drops.

Portfolio project (Dec 2026), distilled from deploying agentic AI into
real-world operations. The example task is incident classification
(category + severity P1–P4); the harness itself is task-shaped, not task-bound.
All dataset cases are synthetic.

## Quick start

```bash
git clone https://github.com/jorgeaperezr/agent-eval-harness
cd agent-eval-harness

# Run the golden set with default regression gates (exit code = gate result)
PYTHONPATH=src python3 -m agent_eval run

# Write reports, set your own gates
PYTHONPATH=src python3 -m agent_eval run \
  --out report.md --json report.json \
  --gate severity_accuracy>=0.85 \
  --gate dangerous_undercalls==0 \
  --gate mean_judge_score>=0.6

# Tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Current baseline on the bundled 24-case golden set: **91.7% exact match,
100% severity accuracy, 0 dangerous undercalls**, mean judge score 0.82.
The two remaining failures are honest category ambiguities (kept in the set
on purpose — a golden set with no hard cases measures nothing).

## Methodology

### 1. Golden sets are contracts
`data/golden_incidents.jsonl` holds human-labeled cases with notes explaining
*why* each label is what it is ("Near-miss is always P1 even without injury").
Labels encode policy, not just pattern-matching. Rules that keep a golden set honest:

- **Every production miss becomes a case.** The set grows from real failures,
  not from imagination.
- **Hard cases stay.** Ambiguous cases are labeled with the policy decision and
  a note; deleting them to raise the score is cheating.
- **Strict loading.** Duplicate IDs, bad labels, and empty inputs fail loudly —
  a silently skewed metric is worse than no metric.

### 2. Severity errors are asymmetric
Accuracy alone hides the failure that matters. Under-calling a P1 safety
incident as P4 is catastrophic; over-calling a P4 as P3 costs one triage.
So the report tracks, separately:

- exact match (category + severity), category accuracy, severity accuracy
- severity within-one-level rate
- **dangerous undercalls** — expected P1/P2 predicted 2+ levels too low
- severity and category confusion matrices, per-class precision/recall/F1

### 3. LLM-as-judge for reasoning quality
Exact match cannot tell whether the *rationale* is grounded or confabulated.
The `Judge` protocol scores rationale quality (0–1) and grounding.
`MockJudge` is deterministic and offline so CI never needs an API key;
`LLMJudge` accepts any chat-completion callable to plug in a real model.
Judge scores complement label metrics — they never replace them, because
judges drift and can be gamed by fluent nonsense.

### 4. Regression gates in CI
Gates are explicit thresholds with a non-zero exit code on failure:

```bash
python -m agent_eval run --gate severity_accuracy>=0.85 --gate dangerous_undercalls==0
```

Gate on the metrics that represent harm first (`dangerous_undercalls==0`),
then on overall quality. A change that trades a safety miss for two cosmetic
wins should fail the build.

### 5. Guardrails around the eval itself
- The system under evaluation only needs `predict(text) -> Prediction`;
  prompts, models, and vendors swap without touching scoring code.
- The bundled `RuleClassifier` baseline is deliberately simple: if your LLM
  pipeline cannot beat keyword rules on the golden set, it is not ready.
- Reports render to Markdown (for humans/PRs) and JSON (for dashboards and
  trend tracking over time).

## Architecture

```mermaid
flowchart LR
    Golden["golden set<br/>JSONL, policy-labeled"] --> Runner["evaluate()"]
    System["system under test<br/>predict(text)"] --> Runner
    Judge["Judge protocol<br/>MockJudge offline · LLMJudge pluggable"] --> Runner
    Runner --> Scoring["scoring<br/>exact match · confusion matrices<br/>dangerous undercalls"]
    Scoring --> Report["report.md / report.json"]
    Scoring --> Gates["regression gates<br/>CI exit code"]
```

## Evaluating your own system

```python
from agent_eval.classifier import Prediction
from agent_eval.dataset import load_dataset
from agent_eval.scoring import evaluate, check_gates
from agent_eval.report import render_markdown

class MyAgent:
    name = "my-agent-v3"
    def predict(self, text: str) -> Prediction:
        result = call_my_model(text)  # your LLM / VLM / API
        return Prediction(result.category, result.severity, result.rationale)

report = evaluate(MyAgent(), load_dataset("data/golden_incidents.jsonl"))
print(render_markdown(report, check_gates(report, ["dangerous_undercalls==0"])))
```

## Roadmap

- [ ] Dataset versioning + score-over-time trend file
- [ ] Stratified sampling and per-site/per-category slice reports
- [ ] Judge calibration set (human vs judge agreement tracking)
- [ ] Adversarial/edge-case generation reviewed into the golden set

## License

MIT — see [LICENSE](LICENSE).
