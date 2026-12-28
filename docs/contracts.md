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

**How Module 2 implements it** (`src/rag/retriever.py`, wired in by `RETRIEVER=local`):

- `score = (cosine_similarity + 1) / 2`, so it is always in `[0.0, 1.0]`. It is a ranking value only, not a probability or a measure of truth.
- Results are ordered by highest `score` first; ties are broken by `paper_id`, then the numeric chunk index (`#c2` before `#c10`), then `chunk_id`. The same query always gives the same order.
- `filters` keys (all optional, combined with AND; any listed value matches within one key):
  `peer_reviewed` (`true`/`false`, strict booleans only), `sources` (list of `arxiv`/`pubmed`/`chart_summary`), `paper_ids` (list), `sections` (list). Unknown keys and empty lists are rejected with an error rather than silently matching nothing.
- With the current `FakeEmbedder`, matching is **keyword-like (word hashing), not semantic**. A real embedding model is pending (Task 12).

**Citation format** used in prompts and checked by Module 1: the chunk id in square brackets, copied exactly, e.g. `[arxiv:2610.01234#c7]`; several ids go in one bracket separated by semicolons, `[id1; id2]`.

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

## 5. `CriticReport` (Module 4 output -> Module 1)

```json
{
  "job_id": "j-001",
  "test": "two_sample_t",
  "p_value": 0.237568,
  "p_value_operator": "=",
  "ci_95": null,
  "effect_size": 0.3795,
  "verdict": "reject",
  "explanation": "Problems were found in 2 of 5 result(s): f1_score, model_b_vs_baseline. Primary result: comparison:model_b_vs_baseline (Module 4 verdict: issues_found); 5 result(s) reviewed, 3 comparison(s).",
  "primary_target": "comparison:model_b_vs_baseline",
  "results": [
    {"target": "metric:accuracy", "kind": "metric", "ci_lower": 0.87, "ci_upper": 0.95, "ci_level": 0.95, "verdict": "no_issues_detected", "...": "..."},
    {"target": "comparison:ablation_chi2", "kind": "comparison", "test": "chi2", "p_value": 9.7e-05, "p_value_operator": "=", "p_value_source": "recomputed", "reported_p_value": 0.001, "reported_p_value_operator": "<", "verdict": "no_issues_detected", "...": "..."}
  ]
}
```

- **Consumers:** only Module 1 today, in `workflow.py` (routing on `verdict`, checkpoints) and the synthesize function. **Module 5 does not consume this class:** it currently reads Module 4's own JSON critic report through the `module5-handoff-v1` handoff file.
- `verdict`: `"accept" | "reject" | "need_more_runs"`
- `p_value_operator` (optional, default `"="`): `"=" | "<" | "<=" | ">" | ">="`. A p-value reported only as a bound (for example `p < 0.001`) keeps its operator.
- `ci_95`: filled only when the interval's reported level is exactly 0.95. Module 4 attaches intervals only to metric entries, never to comparisons.
- `primary_target` (optional): the Module 4 entry that the top-level `test`, `p_value`, `ci_95` and `effect_size` describe. Comparisons are preferred over metrics; among them, the first whose verdict equals Module 4's overall verdict, else the first.
- `results` (optional, default `[]`): every Module 4 entry, copied without calculation (`CriticEntryResult`: interval with its own level, recomputed and reported p-values with operators, effect size, Module 4 verdict).
- **Adapter note for Module 4 (`module4-critic-report-v0`):** Module 4's provisional schema emits `no_issues_detected`, `issues_found`, `concerns`, `incomplete`, or `inconclusive`. `map_module4_report_to_critic_report` in `src/orchestrator/adapters.py` maps those onto `accept` / `reject` / `need_more_runs`. The mapper is not yet connected to the workflow (`default_mock_critic` is still used).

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

---

## 7. RAG grounding state keys (Module 1 internal, read-only for other modules)

These keys are added to `PipelineState` and saved in checkpoints. They are **additive**: no existing contract above changes, and `LogEvent` keeps exactly the fields in §6.

| Key | Written by | Contents |
| --- | --- | --- |
| `literature_context` | Literature Reviewer | `budget` (word/chunk limits used), `words_used`, `retrieved` (count), `selected` (chunk ids shown to the LLM, the only ids it may cite), `dropped` (chunk id + reason, e.g. over budget or per-paper limit) |
| `literature_grounding` | Literature Reviewer | Grounding report on the literature summary |
| `hypothesis_grounding` | Hypothesis Generator | Grounding report on the latest hypothesis, or `{"status": "skipped", "reason": ...}` when there were no retrieved chunks |

A grounding report has `status`, `issues` (each with `severity`, `code`, `message`), `counts` and `note`.

- `status`: `"ok"` (no errors, no warnings), `"warnings"`, or `"errors"`.
- **Errors** (citation validity): `unknown_citation` (an id not in `selected`), `malformed_citation`, `unknown_supporting_chunk`.
- **Warnings** (quality hints only): `uncited_claim`, `weak_support` (low word overlap with the cited chunk), `unsupported_numbers`, `unused_chunk`, `no_claims`, `not_in_supporting_chunks`.
- `note`: always states that the check covers citation validity and word overlap only. **`"ok"` never means a claim is factually correct** or that the cited chunk really supports it.

**What happens on errors**

- Literature summary: the errors are recorded in `literature_grounding` and appended to `errors`; the run continues.
- Hypothesis: the Hypothesis Generator raises `GroundingValidationError` (a `ValueError` with `.report` and `.summary`). There are no automatic retries. The CLI prints a JSON error with `stage: "hypothesis_grounding"`, the citation errors and a `resume` command, and exits with code 1.
