"""Command-line interface for running or resuming the discovery orchestrator.

    python -m orchestrator --topic "sleep and memory"                     # mock retriever
    python -m orchestrator --topic "sleep and memory" --retriever local   # ingested papers
    python -m orchestrator --resume <run_id>
    python -m orchestrator --topic "..." --sandbox module3 --critic module4   # real modules

`--retriever local` searches the papers saved by `python -m ingestion` (database:
`--db`, else INGEST_DB_PATH, else data/processed/papers.sqlite3). It uses keyword-
like FakeEmbedder retrieval, not semantic search. Settings and API keys come from
environment variables or `.env`; no secret is accepted as a command-line option or
ever printed. A JSON summary is printed; exit code 0 means the run completed.

`--sandbox module3` runs jobs with the real Module 3 (needs MODULE3_DIR and Docker;
CODE_TIMEOUT_S <= 120 and a large enough STEP_TIMEOUT_S). `--critic module4` reviews
results with the real Module 4 in a separate process (needs MODULE4_SRC_DIR and a
MODULE4_PYTHON with Module 4's packages). Both default to the offline mocks.
"""

import argparse
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from orchestrator.config import OrchestratorConfig, describe_config_error, load_config
from orchestrator.workflow import OrchestratorWorkflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="Run or resume the Autonomous Scientific Discovery pipeline.",
    )
    parser.add_argument("--topic", type=str, help="Research topic to investigate.")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run ID.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint run ID to resume.")
    parser.add_argument(
        "--peer-reviewed-only",
        action="store_true",
        help="Restrict retrieval to peer-reviewed sources only.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force deterministic offline mock LLM mode.",
    )
    parser.add_argument(
        "--retriever",
        choices=["mock", "local"],
        default=None,
        help=(
            "Literature source: 'mock' (built-in demo chunks) or 'local' (papers ingested "
            "with `python -m ingestion`; keyword-like, not semantic). Default: $RETRIEVER "
            "or mock."
        ),
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Paper database for --retriever local (default: $INGEST_DB_PATH or "
        "data/processed/papers.sqlite3).",
    )
    parser.add_argument(
        "--sandbox",
        choices=["mock", "module3"],
        default=None,
        help="Code execution: 'mock' (offline) or 'module3' (real Module 3 in Docker). "
        "Default: $SANDBOX or mock.",
    )
    parser.add_argument(
        "--critic",
        choices=["mock", "module4"],
        default=None,
        help="Statistical critic: 'mock' (offline) or 'module4' (real Module 4). "
        "Default: $CRITIC or mock.",
    )
    return parser


def _resume_command(run_id: str, args: argparse.Namespace) -> str:
    parts = ["python -m orchestrator", f"--resume {run_id}"]
    if args.retriever:
        parts.append(f"--retriever {args.retriever}")
    if args.db:
        parts.append(f'--db "{args.db}"')
    if args.mock:
        parts.append("--mock")
    if args.sandbox:
        parts.append(f"--sandbox {args.sandbox}")
    if args.critic:
        parts.append(f"--critic {args.critic}")
    return " ".join(parts)


def _grounding_status(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not report:
        return None
    counts = report.get("counts") or {}
    return {
        "status": report.get("status"),
        "errors": counts.get("errors", 0),
        "warnings": counts.get("warnings", 0),
    }


def _print(data: dict[str, Any]) -> None:
    print(json.dumps(data, indent=2))


def _apply_cli_choices(config: OrchestratorConfig, args: argparse.Namespace) -> OrchestratorConfig:
    """Command-line choices on top of the environment settings, validated together.

    Raises ValueError (naming what to change) when the combination is invalid, e.g.
    --sandbox module3 without MODULE3_DIR. Invalid environment values are reported by
    load_config() before this, unchanged.
    """
    updates: dict[str, Any] = {}
    if args.mock:
        updates["llm_provider"] = "mock"
    if args.retriever:
        updates["retriever"] = args.retriever
    if args.db:
        updates["ingest_db_path"] = args.db
    if args.sandbox:
        updates["sandbox"] = args.sandbox
    if args.critic:
        updates["critic"] = args.critic
    if not updates:
        return config
    try:
        return OrchestratorConfig.model_validate({**config.model_dump(), **updates})
    except ValidationError as exc:
        raise ValueError(describe_config_error(exc)) from None


def main(argv: Sequence[str] | None = None) -> int:
    from orchestrator.agents.hypothesis_generator import GroundingValidationError
    from orchestrator.bridges import IntegrationConfigError
    from rag.factory import LocalRetrieverError  # lazy: rag imports orchestrator

    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.resume and not args.topic:
        parser.error("Either --topic or --resume <run_id> is required.")

    config = load_config()  # invalid environment values raise here, as before
    run_id = args.resume or args.run_id or uuid.uuid4().hex[:8]
    try:
        config = _apply_cli_choices(config, args)
    except ValueError as exc:
        _print({"run_id": run_id, "status": "error", "stage": "configuration", "error": str(exc)})
        return 1

    try:
        workflow = OrchestratorWorkflow(config=config)
        state = (
            workflow.resume(args.resume)
            if args.resume
            else workflow.run(
                args.topic,
                run_id=run_id,
                peer_reviewed_only=args.peer_reviewed_only,
            )
        )
    except IntegrationConfigError as exc:
        _print({"run_id": run_id, "status": "error", "stage": "configuration", "error": str(exc)})
        return 1
    except LocalRetrieverError as exc:
        _print(
            {
                "run_id": run_id,
                "status": "error",
                "stage": "retriever",
                "retriever": "local",
                "db": str(config.ingest_db_path),
                "error": str(exc),
            }
        )
        return 1
    except GroundingValidationError as exc:
        _print(
            {
                "run_id": run_id,
                "status": "error",
                "stage": "hypothesis_grounding",
                "error": str(exc),
                "citation_errors": [issue.message for issue in exc.report.errors],
                "note": (
                    "The hypothesis cited evidence that was not in the supplied context. "
                    "No automatic retry is made; the checkpoint from before this step is "
                    "kept."
                ),
                "resume": _resume_command(run_id, args),
            }
        )
        return 1

    critic = state.get("critic_report") or {}
    summary = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "iteration": state.get("iteration"),
        "hypothesis": (state.get("hypothesis") or {}).get("statement"),
        "critic_verdict": critic.get("verdict"),  # same as routing_verdict (kept for readers)
        "routing_verdict": critic.get("verdict"),
        "module4_verdict": critic.get("module4_verdict"),
        "reporting_verdict": critic.get("module4_verdict") or critic.get("verdict"),
        "abstract_text": (state.get("final_abstract") or {}).get("abstract_text"),
        "log_file": str(config.log_dir / f"run_{state.get('run_id')}.jsonl"),
        "retriever": workflow.retriever_info,
        "integration": workflow.integration_info,
        "grounding": {
            "literature": _grounding_status(state.get("literature_grounding")),
            "hypothesis": _grounding_status(state.get("hypothesis_grounding")),
            "note": "Citation validity and word overlap only; not a check of factual truth.",
        },
    }
    if state.get("status") == "critic_review_failed":
        summary["error"] = (state.get("errors") or [None])[-1]
        summary["resume"] = _resume_command(run_id, args)
    _print(summary)
    return 0 if state.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
