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

- Module 2 retrieval is wired in but opt-in: `RETRIEVER=mock` (built-in demo chunks) stays the default, and `RETRIEVER=local` / `--retriever local` uses papers ingested into SQLite (see §5). Module 2 memory (`src/memory`) is not implemented yet.
- Live integration with Module 3 (`src/sandbox`, `src/self_debug`) currently relies on pluggable interfaces/mock providers until that feature branch is merged into `develop`.
- Long-term multi-day rolling memory summarization depends on Module 2's Redis memory manager; current state persistence covers full workflow checkpoints on disk.

---

## 5. Module 2: Data Ingestion, Vector DB, RAG & Memory

Branch: `feature/ingestion-vectordb`.

### 5.1 Implemented components

| Component | File | Role |
| --- | --- | --- |
| `PaperRecord`, `ChunkRecord`, chunker | `src/ingestion/models.py`, `src/ingestion/chunker.py` | Validated paper records; deterministic word-window chunking with overlap; chunk ids `<paper_id>#c<n>`. |
| `MetadataStore` | `src/ingestion/metadata_store.py` | SQLite store of papers (source of truth). Default `data/processed/papers.sqlite3`, git-ignored. |
| `ArxivClient`, `PubMedClient` | `src/ingestion/arxiv_client.py`, `src/ingestion/pubmed_client.py` | Fetch metadata and abstracts; rate limiting and retries; PubMed uses optional `NCBI_API_KEY` / `NCBI_EMAIL` / `NCBI_TOOL`. |
| `IngestionPipeline`, CLI | `src/ingestion/pipeline.py`, `src/ingestion/cli.py` | Fetch, save, chunk, embed and index; `python -m ingestion arxiv\|pubmed\|ids\|stats`. |
| `Embedder`, `FakeEmbedder` | `src/rag/embeddings.py` | Embedder interface; `FakeEmbedder` is deterministic word hashing (keyword-like, **not semantic**). |
| `VectorStore`, `InMemoryVectorStore` | `src/rag/vector_store.py` | Cosine search with metadata filters and deterministic tie-breaks; refuses vectors from a different embedder. |
| `Retriever` | `src/rag/retriever.py` | Implements the `retrieve(query, k, filters)` contract; score = (cosine + 1) / 2. |
| `build_context`, `ContextBudget` | `src/rag/context.py` | Picks chunks for the prompt within word, chunk and per-paper limits; records dropped chunks and reasons. |
| Grounding checks | `src/rag/grounding.py` | Checks citation ids and word overlap in the summary and hypothesis. |
| `build_local_retriever` | `src/rag/factory.py` | Builds the retriever from the SQLite database when `RETRIEVER=local`. |

### 5.2 Data flow

1. `python -m ingestion ...` fetches papers and saves them in SQLite (needs network).
2. When the orchestrator starts with `RETRIEVER=local`, `build_local_retriever` reads every paper from SQLite, chunks and embeds them into a fresh `InMemoryVectorStore`, and closes the database. It never creates the database and never changes its papers (opening it runs the metadata store's idempotent schema check, so the file must be writable).
3. The Literature Reviewer calls `retrieve(topic, k=RAG_TOP_K)`, then `build_context` selects chunks within the `CONTEXT_*` budget. Only the selected chunk ids may be cited.
4. The LLM summary and the hypothesis are checked by the grounding checks. Results are stored in `literature_grounding` and `hypothesis_grounding` (see `docs/contracts.md` §7) and shown in the CLI summary.
5. A hypothesis that cites an unknown or malformed chunk id stops the run with `GroundingValidationError` (no automatic retries); the CLI prints a resume command.

### 5.3 Consistency strategy

- SQLite is the source of truth; the vector index is derived and is rebuilt in memory at every start, so it cannot drift from the database between runs.
- Re-ingesting a paper is idempotent: unchanged papers are skipped (the fetch time is ignored when comparing), changed papers have their chunks replaced, and an older ArXiv version never overwrites a newer one.
- The vector store records which embedder produced its vectors and rejects vectors from a different one.
- Chunking, ranking and context selection are deterministic, so the same database and topic give the same chunks and order.

### 5.4 Limitations and pending work

- **Retrieval quality:** `FakeEmbedder` matches shared words, not meaning. A real embedding model and a persistent vector database (Milvus or Pinecone) are pending (Task 12) and need approval for new dependencies.
- **Abstracts only:** chunks come from title and abstract. Full text through Module 4's PDF parser is pending (Task 13).
- **Rebuild cost:** the in-memory index is rebuilt at each start; fine for hundreds of papers, slow for very large databases until Task 12.
- **Grounding is not fact checking:** the checks confirm that cited ids exist and share words with the claim. They do not verify that a claim is true or that the source supports it.
- **Memory:** the rolling memory manager (`src/memory`) is not implemented.
- **Module 3 / Module 4 wiring:** not part of Module 2; their adapters are unchanged.

## 6. Module 3: Secure Code Sandbox & RL Self-Debugging *(To be merged from Module 3)*

_Pending contribution from `feature/sandbox-rl`._

## 7. Module 4: Multimodal Ingestion & Statistical Critic *(To be merged from Module 4)*

_See `Module4_README.md` on `Module4` branch during merge into `develop`._

## 8. Module 5: Synthesis, Dashboard & Evaluation *(To be merged from Module 5)*

_See `module 5/README.md` on `feature/synthesis-dashboard` branch during merge into `develop`._
