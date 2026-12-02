"""Command-line interface for running or resuming the discovery orchestrator."""

import argparse
import json
from collections.abc import Sequence

from orchestrator.config import load_config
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.resume and not args.topic:
        parser.error("Either --topic or --resume <run_id> is required.")

    config = load_config()
    if args.mock:
        config = config.model_copy(update={"llm_provider": "mock"})

    workflow = OrchestratorWorkflow(config=config)
    state = (
        workflow.resume(args.resume)
        if args.resume
        else workflow.run(
            args.topic,
            run_id=args.run_id,
            peer_reviewed_only=args.peer_reviewed_only,
        )
    )

    summary = {
        "run_id": state.get("run_id"),
        "status": state.get("status"),
        "iteration": state.get("iteration"),
        "hypothesis": (state.get("hypothesis") or {}).get("statement"),
        "critic_verdict": (state.get("critic_report") or {}).get("verdict"),
        "abstract_text": (state.get("final_abstract") or {}).get("abstract_text"),
        "log_file": str(config.log_dir / f"run_{state.get('run_id')}.jsonl"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if state.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
