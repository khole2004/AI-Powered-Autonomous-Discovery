"""Hypothesis Generator agent: proposes grounded, falsifiable hypotheses.

The prompt carries the same budgeted context the Literature Reviewer used, rebuilt
from `state["retrieved_chunks"]` (Module 2 `rag.context`). The new hypothesis is
checked with `rag.grounding.check_hypothesis`:

* errors (a cited or `supporting_chunks` id that is not in the context, or a
  malformed citation) raise GroundingValidationError, so a hypothesis with
  invented evidence never reaches Modules 3-5. There is no automatic retry; the
  checkpoint from before this step lets `--resume` run it again;
* warnings (weak word overlap, numbers not in the cited chunks, uncited
  sentences, ids missing from `supporting_chunks`) are recorded only.

The check covers citation validity and word overlap, never factual correctness.
Module 2 is imported inside the methods because `rag` imports `orchestrator.contracts`.
"""

import json
from typing import TYPE_CHECKING, Any

from orchestrator.agents.base_agent import BaseAgent
from orchestrator.agents.literature_reviewer import grounding_counts, grounding_summary
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState

if TYPE_CHECKING:
    from rag.context import ContextBudget
    from rag.grounding import GroundingReport


class GroundingValidationError(ValueError):
    """A hypothesis cites evidence that was not supplied, or cites it malformed.

    `report` is the full GroundingReport; `summary` is its JSON-ready form.
    """

    def __init__(self, message: str, report: "GroundingReport") -> None:
        super().__init__(message)
        self.report = report
        self.summary = grounding_summary(report)


class HypothesisGeneratorAgent(BaseAgent):
    """Generates a structured Hypothesis strictly grounded in retrieved chunks."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        llm_client: LLMClient | None = None,
        context_budget: "ContextBudget | None" = None,
    ) -> None:
        from rag.context import ContextBudget

        self.context_budget = context_budget or ContextBudget()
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
        from rag.context import CITATION_INSTRUCTIONS, build_context
        from rag.grounding import check_hypothesis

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

        chunks = list(state.get("retrieved_chunks") or [])
        context = build_context(chunks, self.context_budget) if chunks else None
        context_section = (
            f"{CITATION_INSTRUCTIONS}\n\nContext:\n\n{context.text}\n" if context else ""
        )
        user_prompt = (
            f"Topic: {topic}\n"
            f"Hypothesis ID: {hypothesis_id}\n"
            f"Literature Summary:\n{summary}\n"
            f"Available chunk IDs: {citations}\n"
            f"Prior critic feedback: {feedback or 'None'}\n"
            f"{context_section}"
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

        if context is None:
            grounding: dict[str, Any] = {
                "status": "skipped",
                "reason": "no retrieved_chunks in state, so citations could not be checked",
            }
            grounding_note = "grounding: skipped"
        else:
            report = check_hypothesis(hypothesis, context)
            if report.has_errors:
                raise GroundingValidationError(
                    f"Hypothesis {hypothesis.hypothesis_id} failed citation validation: "
                    + "; ".join(i.message for i in report.errors),
                    report,
                )
            grounding = grounding_summary(report)
            grounding_note = grounding_counts(report)

        history = list(state.get("hypothesis_history") or [])
        history.append(hypothesis.model_dump())

        updates = {
            "iteration": iteration,
            "hypothesis": hypothesis.model_dump(),
            "hypothesis_history": history,
            "code_retries": 0,
            "critic_feedback": "",
            "hypothesis_grounding": grounding,
            "current_step": "code_execution",
        }
        meta = {
            "action": "propose_hypothesis",
            "input_summary": f"iteration={iteration}, feedback={bool(feedback)}",
            "output_summary": (
                f"{hypothesis.hypothesis_id}: {hypothesis.statement} ({grounding_note})"
            ),
            "citations": hypothesis.supporting_chunks,
            "tokens_in": llm_resp.tokens_in,
            "tokens_out": llm_resp.tokens_out,
            "cost_usd": llm_resp.cost_usd,
        }
        return updates, meta
