# Contributing Guidelines

## 1. Branch Strategy

```text
main        <- stable, final releases only (protected)
 └── develop <- integration branch (all features merge here via PR)
      ├── feature/orchestration        (Module 1 - Team Lead)
      ├── feature/ingestion-vectordb   (Module 2)
      ├── feature/sandbox-rl           (Module 3)
      ├── feature/multimodal-critic    (Module 4)
      └── feature/synthesis-dashboard  (Module 5)
```

- Never push directly to `main` or `develop`.
- Work on your module's `feature/*` branch (or short-lived sub-branches merged into it) and open a Pull Request into `develop`.
- Each morning: `git checkout develop && git pull`, then merge `develop` into your feature branch.
- Every PR requires **at least 1 teammate review approval** and green CI (`ruff` + `pytest`).

## 2. Commit Message Format

Use `<type>(<module>): <short description>` in English, present tense, one logical change per commit:

- `feat(orchestrator): add LangGraph workflow routing`
- `fix(ingestion): handle empty abstract in pubmed parser`
- `test(critic): add unit tests for bootstrap confidence interval`
- `docs(contracts): clarify ExecutionResult metrics format`
- `refactor(sandbox): extract container security policy config`
- `chore(ci): add ruff and pytest workflow`

Types: `feat`, `fix`, `test`, `docs`, `refactor`, `chore`.

## 3. Shared Data Contracts

All cross-module data structures are defined in [`docs/contracts.md`](docs/contracts.md) and validated via Pydantic models in `src/orchestrator/contracts.py`. Never change a contract silently—propose updates via Pull Request and notify the team first.

## 4. Daily Commits & Secrets

- Commit real, tested work every day (code, tests, or documentation).
- Never commit `.env`, API keys, datasets, model weights, `logs/`, `outputs/`, or `.checkpoints/`.
