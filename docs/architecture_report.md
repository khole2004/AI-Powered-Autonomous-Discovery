# Autonomous Scientific Agent Research and Architecture Report

> **Owner:** Module 1 (Orchestration & Integration Lead) merges contributions from Modules 2, 3, 4, and 5.

## 1. System Architecture Overview (Module 1)

The Autonomous Multimodal Scientific Discovery Agent operates as a stateful multi-agent workflow built with **LangGraph** (`StateGraph`) and validated end-to-end with **Pydantic v2** contracts (`src/orchestrator/contracts.py`).

```text
Topic
  │
  ▼
[Literature Reviewer Agent] ◄── retrieve() (Module 2 RAG / Mock)
  │  grounded summary + citations
  ▼
[Hypothesis Generator Agent] ◄────────────────────────┐ (verdict == "reject")
  │  testable Hypothesis + supporting_chunks           │
  ▼                                                    │
[Code Executor Agent] ◄───────┐ (status != "success"   │
  │  CodeJob                  │  & retries left)       │
  ▼                           │                        │
[Sandbox: run_code()] ────────┘ (Module 3 / Mock)      │
  │  ExecutionResult (metrics, artifacts)              │
  ▼                                                    │
[Statistical Critic] ──(verdict == "need_more_runs")───┼──► [Code Executor Agent]
  │  CriticReport (Module 4 / Adapter)                 │
  │ (verdict == "accept")                              │
  ▼                                                    │
[Synthesis Module] ──► LaTeX Abstract + Dashboard (Module 5)
```

## 2. Agent Roles & Responsibilities (Module 1)

| Component | File | Responsibility |
| --- | --- | --- |
| `BaseAgent` | `src/orchestrator/agents/base_agent.py` | Uniform lifecycle, prompt loading, timeout enforcement, and `LogEvent` JSONL emission with `parent_id` chaining. |
| `LiteratureReviewerAgent` | `src/orchestrator/agents/literature_reviewer.py` | Queries Module 2 (`retrieve()`), prioritizes peer-reviewed chunks, synthesizes grounded summaries with `[chunk_id]` citations. |
| `HypothesisGeneratorAgent` | `src/orchestrator/agents/hypothesis_generator.py` | Proposes falsifiable `Hypothesis` records anchored strictly in retrieved chunk IDs; refines hypotheses when the Critic rejects prior attempts. |
| `CodeExecutorAgent` | `src/orchestrator/agents/code_executor.py` | Generates multi-seed Python experiment scripts (`CodeJob`), dispatches to Module 3 sandbox (`run_code()`), and performs bounded retry/debugging on failures. |
| `OrchestratorWorkflow` | `src/orchestrator/workflow.py` | LangGraph `StateGraph` orchestrator enforcing `max_iterations`, `max_code_retries`, step timeouts, conditional Critic routing, and disk checkpointing. |
| `CheckpointManager` | `src/orchestrator/checkpoint.py` | Persists validated `PipelineState` snapshots to `.checkpoints/<run_id>.json` for crash-safe pause/resume. |

## 3. Key Design Decisions & Guardrails

1. **LangGraph Explicit State Machine over Unbounded Chat:** Explicit graph edges guarantee deterministic routing between Literature Review, Hypothesis Generation, Code Execution, Critic Verification, and Synthesis, preventing aimless agent chatter.
2. **Strict Contract Boundary (`docs/contracts.md`):** Every cross-module payload (`RetrievedChunk`, `Hypothesis`, `CodeJob`, `ExecutionResult`, `CriticReport`, `LogEvent`) is validated via Pydantic v2 before crossing module boundaries.
3. **Hard Loop & Cost Guardrails:** `max_iterations`, `max_code_retries`, and `step_timeout_s` in `.env` prevent infinite retry loops and runaway API spend.
4. **Module 4 Compatibility Adapter:** `src/orchestrator/adapters.py` normalizes Module 4's provisional `module4-critic-report-v0` verdicts (`no_issues_detected`, `issues_found`, `inconclusive`, `incomplete`) into the canonical `accept` / `reject` / `need_more_runs` verdicts without breaking Module 4's independent test suite.
5. **Deterministic Offline Mock Mode (`LLM_PROVIDER=mock`):** Full end-to-end orchestration, retry paths, critic routing, checkpoint resume, and `LogEvent` generation run offline without external API keys or Docker dependencies during development and CI.

## 4. Known Limitations (Module 1 Scope)

- Live integration with Module 2 (`src/ingestion`, `src/rag`, `src/memory`) and Module 3 (`src/sandbox`, `src/self_debug`) currently relies on pluggable interfaces/mock providers until those feature branches are merged into `develop`.
- Long-term multi-day rolling memory summarization depends on Module 2's Redis memory manager; current state persistence covers full workflow checkpoints on disk.

---

## 5. Module 2: Data Ingestion, Vector DB, RAG & Memory *(To be merged from Module 2)*

_Pending contribution from `feature/ingestion-vectordb`._

## 6. Module 3: Secure Code Sandbox & RL Self-Debugging *(To be merged from Module 3)*

_Pending contribution from `feature/sandbox-rl`._

## 7. Module 4: Multimodal Ingestion & Statistical Critic *(To be merged from Module 4)*

_See `Module4_README.md` on `Module4` branch during merge into `develop`._

## 8. Module 5: Synthesis, Dashboard & Evaluation *(To be merged from Module 5)*

_See `module 5/README.md` on `feature/synthesis-dashboard` branch during merge into `develop`._
