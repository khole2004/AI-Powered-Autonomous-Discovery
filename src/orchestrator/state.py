"""Shared LangGraph state schema for the discovery workflow."""

from typing import Any, TypedDict


class PipelineState(TypedDict, total=False):
    """Mutable state passed between nodes in the LangGraph StateGraph."""

    run_id: str
    topic: str
    status: str
    current_step: str
    iteration: int
    max_iterations: int
    code_retries: int
    max_code_retries: int
    peer_reviewed_only: bool

    retrieved_chunks: list[dict[str, Any]]  # the chunks selected for the LLM context
    literature_summary: str
    citations: list[str]  # ids of those chunks: the only valid citations
    # Module 2 RAG results (optional; older checkpoints do not have them).
    # Grounding reports check citation validity and word overlap only, never truth.
    literature_context: dict[str, Any] | None  # budget, words used, selected/dropped ids
    literature_grounding: dict[str, Any] | None  # report on the literature summary
    hypothesis_grounding: dict[str, Any] | None  # report on the latest hypothesis

    hypothesis: dict[str, Any] | None
    hypothesis_history: list[dict[str, Any]]

    code_job: dict[str, Any] | None
    execution_result: dict[str, Any] | None
    critic_report: dict[str, Any] | None
    final_abstract: dict[str, Any] | None

    critic_feedback: str
    last_event_id: str | None
    errors: list[str]


def create_initial_state(
    run_id: str,
    topic: str,
    *,
    max_iterations: int = 5,
    max_code_retries: int = 3,
    peer_reviewed_only: bool = False,
) -> PipelineState:
    """Create a clean, initialized PipelineState for a new discovery run."""
    return PipelineState(
        run_id=run_id,
        topic=topic,
        status="running",
        current_step="literature_review",
        iteration=0,
        max_iterations=max_iterations,
        code_retries=0,
        max_code_retries=max_code_retries,
        peer_reviewed_only=peer_reviewed_only,
        retrieved_chunks=[],
        literature_summary="",
        citations=[],
        literature_context=None,
        literature_grounding=None,
        hypothesis_grounding=None,
        hypothesis=None,
        hypothesis_history=[],
        code_job=None,
        execution_result=None,
        critic_report=None,
        final_abstract=None,
        critic_feedback="",
        last_event_id=None,
        errors=[],
    )
