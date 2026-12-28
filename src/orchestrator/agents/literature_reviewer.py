"""Literature Reviewer agent: retrieves papers via Module 2 and cites chunk IDs.

The retrieved chunks are turned into a budgeted, de-duplicated context (Module 2
`rag.context`), and the summary's citations are checked against exactly that
context (`rag.grounding`). Grounding problems in the summary are recorded, never
fatal: the summary is free text, and only the context's chunk ids are passed on.
Module 2 is imported inside the methods because `rag` imports `orchestrator.contracts`.
"""

from typing import TYPE_CHECKING, Any

from orchestrator.adapters import RetrieverFn, default_mock_retrieve
from orchestrator.agents.base_agent import BaseAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import RetrievedChunk
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState

if TYPE_CHECKING:
    from rag.context import ContextBudget
    from rag.grounding import GroundingReport


def grounding_summary(report: "GroundingReport") -> dict[str, Any]:
    """JSON-ready report for the pipeline state, with a one-word `status`.

    "ok" means no citation errors and no warnings. It never means the text is
    factually correct; the report's `note` says so too.
    """
    if report.has_errors:
        status = "errors"
    elif report.warnings:
        status = "warnings"
    else:
        status = "ok"
    return {"status": status, **report.to_dict()}


def grounding_counts(report: "GroundingReport") -> str:
    return f"grounding: {len(report.errors)} errors, {len(report.warnings)} warnings"


class LiteratureReviewerAgent(BaseAgent):
    """Retrieves relevant literature chunks and produces a cited summary."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        retrieve_fn: RetrieverFn | None = None,
        llm_client: LLMClient | None = None,
        top_k: int = 5,
        context_budget: "ContextBudget | None" = None,
    ) -> None:
        from rag.context import ContextBudget

        self.retrieve_fn: RetrieverFn = retrieve_fn or default_mock_retrieve
        self.top_k = top_k
        self.context_budget = context_budget or ContextBudget()
        super().__init__(
            name="literature_reviewer",
            prompt_file="literature_reviewer.md",
            config=config,
            llm_client=llm_client,
            tools={"retrieve": self.retrieve_fn},
        )

    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        from rag.context import CITATION_INSTRUCTIONS, build_context
        from rag.grounding import check_grounding

        topic = state["topic"]
        filters = {"peer_reviewed": True} if state.get("peer_reviewed_only") else None
        raw_chunks = self.retrieve_fn(topic, self.top_k, filters)
        retrieved = [RetrievedChunk.model_validate(c) for c in raw_chunks]

        if not retrieved:
            raise ValueError(f"No literature chunks retrieved for topic: {topic}")

        context = build_context(retrieved, self.context_budget)
        chunks = list(context.chunks)
        if not chunks:
            raise ValueError(
                f"No literature chunks fit the context budget for topic: {topic} "
                f"({len(retrieved)} retrieved, max_words={self.context_budget.max_words})"
            )

        user_prompt = f"Topic: {topic}\n\n{CITATION_INSTRUCTIONS}\n\nContext:\n\n{context.text}"
        mock_summary = f"Literature synthesis for '{topic}': " + " ".join(
            f"{c.text} [{c.chunk_id}]" for c in chunks
        )
        llm_resp = self.llm.generate(
            agent_name=self.name,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            mock_payload=mock_summary,
        )

        report = check_grounding(llm_resp.text, context)
        errors = list(state.get("errors") or [])
        if report.has_errors:
            errors.append(
                f"{self.name}: literature summary has {len(report.errors)} citation "
                "error(s): " + "; ".join(i.message for i in report.errors)
            )

        citations = list(context.citation_ids)
        updates = {
            "retrieved_chunks": [c.model_dump() for c in chunks],
            "literature_summary": llm_resp.text,
            "citations": citations,
            "literature_context": {
                "budget": context.budget.model_dump(),
                "words_used": context.words_used,
                "retrieved": len(retrieved),
                "selected": citations,
                "dropped": [d.model_dump() for d in context.dropped],
            },
            "literature_grounding": grounding_summary(report),
            "errors": errors,
            "current_step": "hypothesis_generation",
        }
        meta = {
            "action": "retrieve_and_summarize",
            "input_summary": f"topic={topic}, k={self.top_k}",
            "output_summary": (
                f"retrieved={len(retrieved)} chunks, selected={len(chunks)}, "
                f"{grounding_counts(report)}"
            ),
            "citations": citations,
            "tokens_in": llm_resp.tokens_in,
            "tokens_out": llm_resp.tokens_out,
            "cost_usd": llm_resp.cost_usd,
        }
        return updates, meta
