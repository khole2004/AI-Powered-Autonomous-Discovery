# AI-Powered-Autonomous-Discovery

An autonomous multi-agent scientific discovery system built with **LangGraph**, **Pydantic v2**, **RAG**, a **hardened execution sandbox**, **multimodal PDF/chart analysis + statistical critic**, and a **LaTeX synthesis + Streamlit monitoring dashboard**.

## Team Module Division

| # | Module | Branch | Status |
| --- | --- | --- | --- |
| 1 | Orchestration & Agent Framework (Team Lead) | `feature/orchestration` | Implemented (LangGraph workflow, agents, contracts, checkpointing, CI) |
| 2 | Data Ingestion, Vector DB, RAG & Memory | `feature/ingestion-vectordb` | Implemented: ArXiv/PubMed ingestion, SQLite metadata store, in-memory vector store, retriever, context budget and citation grounding checks (opt-in via `RETRIEVER=local`). Pending: real embedding model and Milvus/Pinecone, full-text PDFs, memory |
| 3 | Secure Code Sandbox & RL Self-Debugging | `feature/sandbox-rl` | Skeleton ready (mock adapter active in Module 1) |
| 4 | Multimodal Ingestion & Statistical Critic | `Module4` (`feature/multimodal-critic`) | Implemented independently; adapter ready in `src/orchestrator/adapters.py` |
| 5 | Synthesis, Dashboard & Evaluation | `feature/synthesis-dashboard` | Initial draft on branch; `LogEvent` schema standardized by Module 1 |

## Quickstart (Module 1 Orchestrator)

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   By default `LLM_PROVIDER=mock` runs the full pipeline deterministically offline. Set `LLM_PROVIDER=gemini` (with `GOOGLE_API_KEY`), `openai` (with `OPENAI_API_KEY`), or `ollama` for live LLM calls.

3. **Run the pipeline:**
   ```bash
   python -m orchestrator --topic "Small-sample regularization in neural networks"
   ```
   Or resume a saved checkpoint:
   ```bash
   python -m orchestrator --resume <run_id>
   ```

4. **(Optional) Use real ingested papers instead of the built-in demo chunks:**

   The default `RETRIEVER=mock` uses built-in demo chunks and needs no network. To use real
   papers, first ingest them into the local SQLite database (this step needs internet access):
   ```bash
   python -m ingestion arxiv --query "small-sample regularization" --max-results 20
   python -m ingestion pubmed --query "small sample regularization neural network" --max-results 20
   python -m ingestion stats
   ```
   Then run the pipeline against that database:
   ```bash
   python -m orchestrator --topic "Small-sample regularization in neural networks" --retriever local
   ```
   - The database defaults to `data/processed/papers.sqlite3` (git-ignored). Use `--db <path>` on
     both commands, or set `INGEST_DB_PATH`, to use another file.
   - PubMed settings `NCBI_API_KEY`, `NCBI_EMAIL` and `NCBI_TOOL` are optional and are read from the
     environment. Put real values only in your local `.env`.
   - **Local retrieval is keyword-like, not semantic.** It currently uses `FakeEmbedder` (word
     hashing), so results match shared words, not meaning. A real embedding model is pending.
   - The vector index is rebuilt in memory from the database at each start; the orchestrator
     never changes the stored papers.
   - The JSON summary printed at the end includes `retriever` (which retriever ran and, for local,
     paper and chunk counts) and `grounding` (citation checks). A grounding status of `"ok"` means
     the citations are valid ids with some word overlap; it does **not** mean the claims are true.
   - If the database is missing or empty, or a hypothesis cites an unknown chunk id, the CLI prints
     a JSON error and exits with code 1. See [`docs/contracts.md`](docs/contracts.md) §7.
   - **Verdicts in the summary:** `routing_verdict` is what the workflow acted on
     (`accept` / `reject` / `need_more_runs` / `review_failed`), `module4_verdict` is Module 4's
     own word when Module 4 reviewed the run (for example `inconclusive`), and
     `reporting_verdict` is the one to show (Module 4's word when present). `critic_verdict`
     is kept and equals `routing_verdict`. A Module 4 `inconclusive` goes to synthesis without
     repeating the experiment. If the review itself fails (`review_failed`), the run stops with
     status `critic_review_failed`, prints the error and a `resume` command, and exits with
     code 1; resuming retries only the critic review. See [`docs/contracts.md`](docs/contracts.md) §8.
   - **Real Module 3 / Module 4 (opt-in):** `--sandbox module3` runs jobs with Module 3's
     `run_job.py` (set `MODULE3_DIR`; needs Docker and the `secure-sandbox` image;
     `CODE_TIMEOUT_S` at most 120 and `STEP_TIMEOUT_S` above the Module 3 process limit, e.g.
     661). `--critic module4` runs Module 4's critic in a separate process (set
     `MODULE4_SRC_DIR` and a `MODULE4_PYTHON` that has scipy and statsmodels; `STEP_TIMEOUT_S`
     above `MODULE4_TIMEOUT_S`, e.g. 301 for the default 300). Missing settings
     are reported as a JSON configuration error (exit code 1) before anything runs. See
     `.env.example` and [`docs/contracts.md`](docs/contracts.md) §8.

5. **Run linter and tests:**
   ```bash
   ruff check src tests
   pytest
   ```

## Key Documents

- [`docs/contracts.md`](docs/contracts.md) — Official JSON/Pydantic contracts across all 5 modules.
- [`docs/architecture_report.md`](docs/architecture_report.md) — System architecture, agent roles, routing, and design decisions.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Git branching rules, commit format, and PR checklist.
