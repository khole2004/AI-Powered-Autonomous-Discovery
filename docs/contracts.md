# Shared Data Contracts

All cross-module data flows MUST conform to the Pydantic models defined in `src/orchestrator/contracts.py`. Module 1 owns this document; propose changes via Pull Request after notifying the team.

---

## 1. `RetrievedChunk` (Module 2 -> Module 1)

```json
{
  "chunk_id": "arxiv:2610.01234#c7",
  "paper_id": "arxiv:2610.01234",
  "title": "Paper title",
  "source": "arxiv",
  "peer_reviewed": false,
  "published": "2026-10-02",
  "text": "chunk text ...",
  "score": 0.83,
  "url": "https://arxiv.org/abs/2610.01234"
}
```

- `source`: `"arxiv"` or `"pubmed"` (or `"chart_summary"` for Module 4 figure chunks).
- `peer_reviewed`: `true` for PubMed; `true` for ArXiv only when `journal_ref` exists.
- `score`: similarity score in `[0.0, 1.0]`.

**Module 2 interface signature:**
`retrieve(query: str, k: int = 5, filters: dict | None = None) -> list[RetrievedChunk]`

---

## 2. `Hypothesis` (Module 1)

```json
{
  "hypothesis_id": "h-001",
  "statement": "Method A improves accuracy over Method B on small datasets.",
  "rationale": "Based on findings in [arxiv:2610.01234#c7] and [pubmed:987654#c2].",
  "supporting_chunks": ["arxiv:2610.01234#c7"],
  "experiment_plan": "Compare A and B over 10 seeds on dataset X."
}
```

---

## 3. `CodeJob` (Module 1 -> Module 3)

```json
{
  "job_id": "j-001",
  "hypothesis_id": "h-001",
  "code": "import numpy as np ...",
  "timeout_s": 120,
  "requirements": ["scikit-learn"]
}
```

**Module 3 interface signature:**
`run_code(job: CodeJob) -> ExecutionResult` (or `run_code(code: str, timeout_s: int = 120)` wrapped into `ExecutionResult`).

---

## 4. `ExecutionResult` (Module 3 -> Module 1 & Module 4)

```json
{
  "job_id": "j-001",
  "status": "success",
  "stdout": "...",
  "stderr": "",
  "exit_code": 0,
  "duration_s": 12.4,
  "attempts": 2,
  "metrics": {
    "group_a": [0.81, 0.83, 0.82, 0.84, 0.80],
    "group_b": [0.78, 0.79, 0.77, 0.78, 0.79]
  },
  "artifacts": ["outputs/j-001/plot.png", "outputs/j-001/metrics.json"]
}
```

- `status`: `"success" | "error" | "timeout"`
- `attempts`: number of self-debug attempts used inside Module 3.
- `metrics`: dictionary of named numeric lists (values across multiple seeds/runs) for Module 4 statistical tests.

---

## 5. `CriticReport` (Module 4 -> Module 1 & Module 5)

```json
{
  "job_id": "j-001",
  "test": "welch_t_test",
  "p_value": 0.012,
  "ci_95": [0.004, 0.031],
  "effect_size": 0.9,
  "verdict": "accept",
  "explanation": "Difference is significant with a large effect size."
}
```

- `verdict`: `"accept" | "reject" | "need_more_runs"`
- **Adapter note for Module 4 (`module4-critic-report-v0`):** Module 4's provisional schema emits `no_issues_detected`, `issues_found`, `concerns`, `incomplete`, or `inconclusive`. `src/orchestrator/adapters.py` maps those cleanly onto the official `accept` / `reject` / `need_more_runs` verdicts until Module 4 aligns directly.

---

## 6. `LogEvent` (All Modules -> `logs/run_<id>.jsonl` -> Module 5)

```json
{
  "event_id": "e-0042",
  "parent_id": "e-0041",
  "timestamp": "2026-11-14T10:22:31Z",
  "agent": "code_executor",
  "action": "run_code",
  "input_summary": "...",
  "output_summary": "...",
  "citations": ["arxiv:2610.01234#c7"],
  "tokens_in": 1200,
  "tokens_out": 400,
  "cost_usd": 0.004,
  "duration_s": 12.4
}
```

- Stored as one JSON object per line in `logs/run_<run_id>.jsonl`.
- `parent_id` chains events into a logic tree for Module 5's Streamlit dashboard.
