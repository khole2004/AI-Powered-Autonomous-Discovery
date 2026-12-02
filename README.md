# AI-Powered-Autonomous-Discovery

An autonomous multi-agent scientific discovery system built with **LangGraph**, **Pydantic v2**, **RAG**, a **hardened execution sandbox**, **multimodal PDF/chart analysis + statistical critic**, and a **LaTeX synthesis + Streamlit monitoring dashboard**.

## Team Module Division

| # | Module | Branch | Status |
| --- | --- | --- | --- |
| 1 | Orchestration & Agent Framework (Team Lead) | `feature/orchestration` | Implemented (LangGraph workflow, agents, contracts, checkpointing, CI) |
| 2 | Data Ingestion, Vector DB, RAG & Memory | `feature/ingestion-vectordb` | Skeleton ready (mock adapter active in Module 1) |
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

4. **Run linter and tests:**
   ```bash
   ruff check src tests
   pytest
   ```

## Key Documents

- [`docs/contracts.md`](docs/contracts.md) — Official JSON/Pydantic contracts across all 5 modules.
- [`docs/architecture_report.md`](docs/architecture_report.md) — System architecture, agent roles, routing, and design decisions.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Git branching rules, commit format, and PR checklist.
