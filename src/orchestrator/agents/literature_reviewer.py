"""Literature Reviewer agent: retrieves papers via Module 2 and cites chunk IDs."""

from typing import Any

from orchestrator.adapters import RetrieverFn, default_mock_retrieve
from orchestrator.agents.base_agent import BaseAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import RetrievedChunk
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState


class LiteratureReviewerAgent(BaseAgent):
    """Retrieves relevant literature chunks and produces a cited summary."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        retrieve_fn: RetrieverFn | None = None,
        llm_client: LLMClient | None = None,
        top_k: int = 5,
    ) -> None:
        self.retrieve_fn: RetrieverFn = retrieve_fn or default_mock_retrieve
        self.top_k = top_k
        super().__init__(
            name="literature_reviewer",
            prompt_file="literature_reviewer.md",
            config=config,
            llm_client=llm_client,
            tools={"retrieve": self.retrieve_fn},
        )

    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        topic = state["topic"]
        filters = {"peer_reviewed": True} if state.get("peer_reviewed_only") else None
        raw_chunks = self.retrieve_fn(topic, self.top_k, filters)
        chunks = [RetrievedChunk.model_validate(c) for c in raw_chunks]

        if not chunks:
            raise ValueError(f"No literature chunks retrieved for topic: {topic}")

        context_lines = [
            f"- [{c.chunk_id}] (peer_reviewed={c.peer_reviewed}, score={c.score:.2f}) {c.text}"
            for c in chunks
        ]
        user_prompt = f"Topic: {topic}\n\nRetrieved chunks:\n" + "\n".join(context_lines)
        mock_summary = (
            f"Literature synthesis for '{topic}': "
            + " ".join(f"{c.text} [{c.chunk_id}]" for c in chunks)
        )
        llm_resp = self.llm.generate(
            agent_name=self.name,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            mock_payload=mock_summary,
        )

        citations = [c.chunk_id for c in chunks]
        updates = {
            "retrieved_chunks": [c.model_dump() for c in chunks],
            "literature_summary": llm_resp.text,
            "citations": citations,
            "current_step": "hypothesis_generation",
        }
        meta = {
            "action": "retrieve_and_summarize",
            "input_summary": f"topic={topic}, k={self.top_k}",
            "output_summary": f"retrieved={len(chunks)} chunks",
            "citations": citations,
            "tokens_in": llm_resp.tokens_in,
            "tokens_out": llm_resp.tokens_out,
            "cost_usd": llm_resp.cost_usd,
        }
        return updates, meta
