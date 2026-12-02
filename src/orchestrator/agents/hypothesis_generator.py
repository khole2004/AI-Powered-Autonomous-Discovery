"""Hypothesis Generator agent: proposes grounded, falsifiable hypotheses."""

import json
from typing import Any

from orchestrator.agents.base_agent import BaseAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState


class HypothesisGeneratorAgent(BaseAgent):
    """Generates a structured Hypothesis strictly grounded in retrieved chunks."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        llm_client: LLMClient | None = None,
    ) -> None:
        super().__init__(
            name="hypothesis_generator",
            prompt_file="hypothesis_generator.md",
            config=config,
            llm_client=llm_client,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            stripped = "\n".join(line for line in lines if not line.strip().startswith("```"))
        return json.loads(stripped)

    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        iteration = int(state.get("iteration", 0)) + 1
        hypothesis_id = f"h-{iteration:03d}"
        citations = list(state.get("citations") or [])
        if not citations:
            raise ValueError("HypothesisGenerator requires at least one supporting citation.")

        feedback = state.get("critic_feedback", "")
        topic = state["topic"]
        summary = state.get("literature_summary", "")

        mock_hypothesis = {
            "hypothesis_id": hypothesis_id,
            "statement": (
                f"Adaptive multi-seed regularization outperforms baseline training on '{topic}'."
                if not feedback
                else f"Refined hypothesis ({iteration}) addressing critic feedback on '{topic}'."
            ),
            "rationale": (
                f"Grounded in retrieved literature: {', '.join(f'[{c}]' for c in citations)}. "
                + (f"Addressing feedback: {feedback}" if feedback else "")
            ).strip(),
            "supporting_chunks": citations,
            "experiment_plan": (
                "Compare candidate Method A vs baseline Method B across 8 random seeds "
                "and report per-seed accuracy metrics."
            ),
        }

        user_prompt = (
            f"Topic: {topic}\n"
            f"Hypothesis ID: {hypothesis_id}\n"
            f"Literature Summary:\n{summary}\n"
            f"Available chunk IDs: {citations}\n"
            f"Prior critic feedback: {feedback or 'None'}\n"
            "Return JSON matching Hypothesis."
        )
        llm_resp = self.llm.generate(
            agent_name=self.name,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            mock_payload=mock_hypothesis,
        )

        parsed = self._extract_json(llm_resp.text)
        parsed.setdefault("hypothesis_id", hypothesis_id)
        parsed.setdefault("supporting_chunks", citations)
        hypothesis = Hypothesis.model_validate(parsed)

        history = list(state.get("hypothesis_history") or [])
        history.append(hypothesis.model_dump())

        updates = {
            "iteration": iteration,
            "hypothesis": hypothesis.model_dump(),
            "hypothesis_history": history,
            "code_retries": 0,
            "critic_feedback": "",
            "current_step": "code_execution",
        }
        meta = {
            "action": "propose_hypothesis",
            "input_summary": f"iteration={iteration}, feedback={bool(feedback)}",
            "output_summary": f"{hypothesis.hypothesis_id}: {hypothesis.statement}",
            "citations": hypothesis.supporting_chunks,
            "tokens_in": llm_resp.tokens_in,
            "tokens_out": llm_resp.tokens_out,
            "cost_usd": llm_resp.cost_usd,
        }
        return updates, meta
