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
  "requirements": ["scikit-learn"],
  "paper_id": "pubmed:39120411"
}
```

**Module 3 interface signature:**
`run_code(job: CodeJob) -> ExecutionResult` (or `run_code(code: str, timeout_s: int = 120)` wrapped into `ExecutionResult`).

- `paper_id` (optional, default `null`): traceability only. The Code Executor sets it to the `paper_id` of the hypothesis's **first supporting chunk** (looked up in `retrieved_chunks`); when that chunk is not found it stays `null`.
- `adapters.code_job_to_module3_input(job)` gives the dict for Module 3's `run_job.py`, with `paper_id` **left out** when it is `null`. Module 3 then uses its own default (`paper_id = job_id`).
- Module 3 (`run_job.py`, commit `9861532`) reads `job_id`, `paper_id`, `hypothesis_id`, `timeout_s`, `code` (and `job_type`, `seeds`), ignores other keys, and echoes `paper_id` / `hypothesis_id` back. `paper_id` is only used in its logs, never in file paths.
- After the run, ids echoed back by Module 3 are compared with the job's (`job_id`, `hypothesis_id`, and `paper_id` when one was sent). A mismatch is appended to `errors`; it does not stop the run.
- **Open item:** sending `paper_id` still needs confirmation from the Module 3 owner.
- `job_type` and `seeds` (optional, default `null`, left out of the Module 3 input when `null`): Module 3 collects per-run metrics only for `job_type: "ml_experiment"` (or code defining `run_experiment(seed)`), running the code once per seed. With `SANDBOX=module3` the Code Executor sets `job_type: "ml_experiment"` and `seeds` from `MODULE3_SEEDS` (initial set `[42, 43, 44]`, configurable); a `need_more_runs` retry adds as many new consecutive seeds. `seeds` must be unique whole numbers. In mock mode both stay `null`.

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

- `status`: `"success" | "partial" | "error" | "timeout"`
- `exit_code`: an int, or `null` exactly when Module 3 reports `null` (for example a sandbox timeout, or an experiment job where no run finished). Still required.
- `attempts`: number of self-debug attempts used inside Module 3.
- `metrics`: a dictionary. Named numeric lists (values across seeds/runs) sit beside Module 3's own structures (`summary`, `runs`, `comparison_metadata`, `total_runs`, `successful_runs`, `sample_sizes`, `hypothesis_id`, `resource_usage`), so values are `Any`, not only `list[float]`. Read one metric with `adapters.metric_values(result, "accuracy")`: it returns the list only if every item is a finite number (not a bool), else `[]`.
- Optional fields from Module 3's real output: `paper_id`, `hypothesis_id`, `total_reward`, `resource_usage` (`peak_memory_bytes` int >= 0, `peak_cpu_percent` number >= 0 and not capped at 100, `resource_monitoring_available` bool; unknown keys kept) and `history` (one record per run).
- **Unknown fields are kept** (`extra="allow"`), never silently dropped.
- **Round trip:** `adapters.execution_result_from_module3(dict_or_path)` reads Module 3's file unchanged. `adapters.execution_result_to_module3_dict(result)` gives it back using only the fields that were actually given (`exclude_unset`), so no defaults such as an empty `history` are added. This matters because Module 4 rejects run lists that disagree. The Code Executor stores the result in the state in this form.
- **`partial` is not reviewable yet:** Module 4's `STATUS_MAP` has no `partial` (it would answer `invalid_input`). The workflow treats `partial` like a failed run (bounded code retry) and records a note in `errors`. This stays until Module 4 explicitly supports it.
- Real example: `tests/fixtures/module3/j005_rev2_execution_result.json` (Module 3 job j-005, 2026-12-15 revision, byte-identical to commit `9861532`).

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
  "module4_verdict": "issues_found",
  "module4_outcome": "reviewed",
  "results": [
    {"target": "metric:accuracy", "kind": "metric", "ci_lower": 0.87, "ci_upper": 0.95, "ci_level": 0.95, "verdict": "no_issues_detected", "...": "..."},
    {"target": "comparison:ablation_chi2", "kind": "comparison", "test": "chi2", "p_value": 9.7e-05, "p_value_operator": "=", "p_value_source": "recomputed", "reported_p_value": 0.001, "reported_p_value_operator": "<", "verdict": "no_issues_detected", "...": "..."}
  ]
}
```

- **Consumers:** only the orchestrator today, in `workflow.py` (routing, checkpoints) and the synthesize function. **Module 5 does not consume this class:** it currently reads Module 4's own JSON critic report through the `module5-handoff-v1` handoff file.
- **Three verdicts, kept apart:**
  - `verdict` is the **routing verdict** the workflow acts on: `"accept" | "reject" | "need_more_runs" | "review_failed"`.
  - `module4_verdict` (optional) is **Module 4's own verdict word, unchanged** (for example `inconclusive`). `module4_outcome` (optional) is Module 4's outcome (`reviewed`, `experiment_failed`, `invalid_input`, `internal_error`).
  - The **reporting verdict** is `module4_verdict` when present, else `verdict` (property `CriticReport.reporting_verdict`). Show this one to people.
- `review_failed` means the review itself could not be done. It says nothing about the hypothesis (see §8).
- `p_value_operator` (optional, default `"="`): `"=" | "<" | "<=" | ">" | ">="`. A p-value reported only as a bound (for example `p < 0.001`) keeps its operator.
- `ci_95`: filled only when the interval's reported level is exactly 0.95. Module 4 attaches intervals only to metric entries, never to comparisons.
- `primary_target` (optional): the Module 4 entry that the top-level `test`, `p_value`, `ci_95` and `effect_size` describe. Comparisons are preferred over metrics; among them, the first whose verdict equals Module 4's overall verdict, else the first.
- `results` (optional, default `[]`): every Module 4 entry, copied without calculation (`CriticEntryResult`: interval with its own level, recomputed and reported p-values with operators, effect size, Module 4 verdict).
- **Adapter note for Module 4 (`module4-critic-report-v0`):** `map_module4_report_to_critic_report` in `src/orchestrator/adapters.py` is the only mapping table:

  | Module 4 | Routing `verdict` | `module4_verdict` |
  | --- | --- | --- |
  | reviewed / `no_issues_detected` | `accept` | `no_issues_detected` |
  | reviewed / `issues_found` | `reject` | `issues_found` |
  | reviewed / `concerns` | `need_more_runs` | `concerns` |
  | reviewed / `incomplete` | `need_more_runs` | `incomplete` |
  | reviewed / `inconclusive` | `need_more_runs` | `inconclusive` |
  | reviewed / any other word | `need_more_runs`, with "Unrecognised Module 4 verdict" in `explanation` | that word, unchanged |
  | `experiment_failed` | `need_more_runs` | `null` |
  | `invalid_input` / `internal_error` | `review_failed` (was `reject` before 2026-12-30) | `null` |

- **Connecting Module 4:** `adapters.make_module4_critic_fn(review)` builds a critic function from Module 4's review callable, for example `make_module4_critic_fn(lambda data: CriticAgent().review(data, metrics=metrics_json))`, and passes it as `OrchestratorWorkflow(critic_fn=...)`. Module 4 is passed in, not imported. It is sent the original Module 3 structure (`execution_result_to_module3_dict`). If `review` raises, or returns something that is not a dict, the report is `review_failed` with the error text. The default critic is still `default_mock_critic`, and there is no CLI flag for Module 4 yet.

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

---

## 8. Module 3 -> Module 4 -> synthesis integration sequence

1. **Code Executor** builds a `CodeJob` (with `paper_id` from the first supporting chunk when known) and calls `run_code_fn(job)`. A real Module 3 bridge sends `code_job_to_module3_input(job)`.
2. The returned result is validated as `ExecutionResult`, kept with every field (`resource_usage`, `history`, unknown fields), and stored as `execution_result_to_module3_dict(result)`. Echoed ids are cross-checked (mismatches go to `errors`).
3. **Only `status == "success"` with at least one numeric metric list goes to the critic** (`code_executor.review_blocker`). `error`, `timeout`, `partial`, and a `success` **without numeric metric values** use the bounded code retry (`max_code_retries`), then a new hypothesis, then stop at `max_iterations`, with the reason in `errors`. (Module 4 reviews a result without metrics as `inconclusive`, "nothing could be assessed"; it must not reach synthesis.) Module 3's bookkeeping keys (`code_executor.MODULE3_BOOKKEEPING_KEYS`: `sample_sizes`, `total_runs`, `successful_runs`, `runs`, `summary`, `comparison_metadata`, `resource_usage`, ..., the same keys Module 4 treats as container keys) never count as metrics.
4. **Critic:** `critic_fn(result, hypothesis)`. With Module 4 this is `make_module4_critic_fn(...)`, which sends the original Module 3 structure and maps the answer (§5).
5. **Routing after the critic** (`workflow.next_step_after_critic`, the one rule used by both the node and the graph), in this order:
   1. `review_failed` -> **stop**: status `critic_review_failed`, the Module 4 message appended to `errors`, `current_step` left at `critic_review`. Nothing is retried automatically. After fixing the cause, `resume` runs **only the critic review** again (no new experiment). The CLI prints the error and a `resume` command, and exits with code 1.
   2. `accept` -> synthesis.
   3. `module4_verdict` in `REPORT_WITHOUT_RERUN` (only `inconclusive`) -> synthesis, without repeating the experiment. The run ends `completed`; the abstract reports `inconclusive`.
   4. Iteration limit reached -> stop (`max_iterations_reached`).
   5. `need_more_runs` with code retries left -> run the code again (this includes `incomplete` and `concerns`).
   6. Otherwise -> new hypothesis.
6. **Synthesis** output (`final_abstract`) has `routing_verdict`, `module4_verdict`, `reporting_verdict` (used in `abstract_text`), `verdict` (**deprecated** alias of `routing_verdict`, kept for existing readers), `paper_id` (from the result), and `evidence_paper_ids` (paper ids of the hypothesis's supporting chunks, looked up in `retrieved_chunks`, first-seen order; added by the workflow).

**Real Module 3 and Module 4 (opt-in; defaults stay `mock`)**

- `SANDBOX=module3` / `--sandbox module3` uses `bridges.Module3Sandbox`: each job runs Module 3's `run_job.py` in a **temporary copy** of `MODULE3_DIR` (`run_job.py` + `src/`), with the job written as `inputs/code_job.json` (`code_job_to_module3_input`). Module 3's own tracked inputs, outputs and logs are never written. The copy's `inputs/`, `outputs/` and `logs/` (whichever exist) are kept in a new folder `OUTPUT_DIR/module3/<safe job_id>-<random>/` with `orchestrator_bridge.json` (original `job_id`, `reason`: `completed`/`timeout`/`start_failed`); the folder name keeps only `[A-Za-z0-9_-]` and is checked to stay inside `OUTPUT_DIR/module3/`. If that folder cannot be created or the metadata cannot be written, a warning is logged and recorded in `Module3Sandbox.keep_failures`; the job's result is returned unchanged. The temporary folder is removed on success, failure, timeout and start failure. Module 3's `execution_result.json` is returned unchanged.
- Seeds (`MODULE3_SEEDS`, default `42,43,44`): each time the critic returns `need_more_runs` for a job, the next job of that hypothesis gets that job's seeds plus as many new seeds as configured (none repeated); a retry after a failed run reuses the same seeds; a new hypothesis starts from `MODULE3_SEEDS` again. Bounded by `max_code_retries` / `max_iterations`.
- If the Module 3 process times out, cannot start, writes no result, writes invalid JSON or a result that does not match `ExecutionResult`, the bridge returns `status` `timeout`/`error` with the reason in `stderr` and an extra `bridge_error: {"source": "orchestrator.bridges", "kind": ...}` field (never sent to Module 4).
- Checked before the run (configuration error, CLI exit code 1, nothing run): `MODULE3_DIR` (with `run_job.py` and `src/`), `MODULE3_PYTHON`, and Docker on `PATH`. Settings: `CODE_TIMEOUT_S` must be at most 120 (Module 3's own limit); the Module 3 process limit is `MODULE3_PROCESS_TIMEOUT_S` or `5 x CODE_TIMEOUT_S + 60` and must exceed `CODE_TIMEOUT_S`; `STEP_TIMEOUT_S` must exceed that limit. Nothing is lowered silently.
- `CRITIC=module4` / `--critic module4` uses `bridges.make_module4_process_critic`: `MODULE4_PYTHON -I module4_review_entry.py MODULE4_SRC_DIR` runs Module 4's `CriticAgent().review(data)` in a separate process (JSON in, JSON out; `MODULE4_TIMEOUT_S`). A non-zero exit, timeout, non-JSON or non-object output becomes `review_failed` (stop; resume retries only the review). `STEP_TIMEOUT_S` must be greater than `MODULE4_TIMEOUT_S` (configuration error otherwise; neither is changed), so the bridge, not the step timeout, stops a slow review.
- Tested with fake processes (no Docker). The Module 4 bridge was also run against the real Module 4 `CriticAgent` (`fa44ebc`); the Module 3 bridge against the real `run_job.py` (`68b54a9`) without Docker, which returned Module 3's own "Docker command not found." error. **A real Docker run of Module 3 has not been done.**

**Known limitations and open items**

- `partial` is not reviewed until Module 4 supports it (§4).
- A real Module 3 run with Docker (image `secure-sandbox`) has not been tested from the orchestrator.
- If the orchestrator stops a Module 3 process on timeout, a Docker container Module 3 had started is left to Module 3's own timeout and `--rm` clean-up.
- Sending `paper_id` to Module 3 needs confirmation from the Module 3 owner (§3).
- **Module 5 (owned by Module 5):** the `pending` verdict issue is fixed on branch `integration/module3-module5` at commit `68b54a9`: on the rev2 j-005 handoff, Module 5's `generate_synthesis` / `evaluate_research` keep Module 4's `inconclusive`. It remains on branch `feature/synthesis-dashboard` at commit `612f6d7`, which still reports `pending`. This is not changed here.
- Verified against real data: Module 3 j-005 (`tests/fixtures/module3/`) reviewed by Module 4 commit `fa44ebc` (`tests/fixtures/module4/module4_module3_j005_rev2.json`), in `tests/test_workflow.py::test_real_j005_inconclusive_goes_to_synthesis_without_rerun`.
