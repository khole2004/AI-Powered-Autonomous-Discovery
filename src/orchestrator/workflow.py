"""LangGraph workflow orchestrating all 5 modules with retries and checkpointing."""

import time
import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from orchestrator.adapters import (
    CriticFn,
    MemoryStoreFn,
    RetrieverFn,
    SandboxRunnerFn,
    SynthesizerFn,
    default_mock_critic,
    default_mock_run_code,
    default_mock_synthesize,
)
from orchestrator.agents import (
    CodeExecutorAgent,
    HypothesisGeneratorAgent,
    LiteratureReviewerAgent,
)
from orchestrator.checkpoint import CheckpointManager
from orchestrator.config import OrchestratorConfig, load_config
from orchestrator.contracts import CriticReport, ExecutionResult, Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.logger import RunLogger
from orchestrator.state import PipelineState, create_initial_state


class OrchestratorWorkflow:
    """Stateful LangGraph pipeline connecting Literature, Hypothesis, Sandbox, and Critic."""

    def __init__(
        self,
        config: OrchestratorConfig | None = None,
        *,
        retrieve_fn: RetrieverFn | None = None,
        run_code_fn: SandboxRunnerFn | None = None,
        critic_fn: CriticFn | None = None,
        synthesize_fn: SynthesizerFn | None = None,
        memory_store_fn: MemoryStoreFn | None = None,
        context_budget: Any = None,
    ) -> None:
        """`retrieve_fn`, when given, always wins. Otherwise `config.retriever`
        chooses: "mock" (built-in demo chunks) or "local" (papers ingested into
        `config.ingest_db_path`; raises rag.factory.LocalRetrieverError if that
        database is missing or empty). `context_budget` (a rag.context.ContextBudget)
        defaults to the config's context_* settings."""
        self.config = config or load_config()
        self.llm_client = LLMClient(self.config)
        self.checkpoints = CheckpointManager(self.config.checkpoint_dir)

        retrieve_fn = self._select_retriever(retrieve_fn)
        budget = context_budget or self._budget_from_config()
        self.literature_agent = LiteratureReviewerAgent(
            config=self.config,
            retrieve_fn=retrieve_fn,
            llm_client=self.llm_client,
            top_k=self.config.rag_top_k,
            context_budget=budget,
        )
        self.hypothesis_agent = HypothesisGeneratorAgent(
            config=self.config,
            llm_client=self.llm_client,
            context_budget=budget,
        )
        self.code_agent = CodeExecutorAgent(
            config=self.config,
            run_code_fn=run_code_fn or default_mock_run_code,
            llm_client=self.llm_client,
        )
        self.critic_fn: CriticFn = critic_fn or default_mock_critic
        self.synthesize_fn: SynthesizerFn = synthesize_fn or default_mock_synthesize
        self.memory_store_fn = memory_store_fn
        self._graph = self._compile_graph()

    @property
    def retriever_info(self) -> dict[str, Any]:
        """Which retriever is in use ("mock", "local" with its counts, or "custom")."""
        return dict(self._retriever_info)

    def _select_retriever(self, retrieve_fn: RetrieverFn | None) -> RetrieverFn | None:
        if retrieve_fn is not None:
            self._retriever_info: dict[str, Any] = {"retriever": "custom"}
            return retrieve_fn
        if self.config.retriever == "local":
            from rag.factory import build_local_retriever  # lazy: rag imports orchestrator

            local = build_local_retriever(
                self.config.ingest_db_path, dimension=self.config.embedding_dimension
            )
            self._retriever_info = {"retriever": "local", **local.info.to_dict()}
            return local.retriever
        self._retriever_info = {"retriever": "mock"}
        return None  # the Literature Reviewer's default mock retriever

    def _budget_from_config(self) -> Any:
        from rag.context import ContextBudget  # lazy: rag imports orchestrator

        return ContextBudget(
            max_words=self.config.context_max_words,
            max_chunks=self.config.context_max_chunks,
            max_chunks_per_paper=self.config.context_max_chunks_per_paper,
        )

    def _logger_for(self, state: PipelineState) -> RunLogger:
        return RunLogger(run_id=state["run_id"], log_dir=self.config.log_dir)

    def _persist(self, state: PipelineState) -> PipelineState:
        self.checkpoints.save(state)
        if self.memory_store_fn is not None:
            self.memory_store_fn(state["run_id"], dict(state))
        return state

    def _node_literature(self, state: PipelineState) -> PipelineState:
        updated = self.literature_agent.run(state, self._logger_for(state))
        return self._persist(updated)

    def _node_hypothesis(self, state: PipelineState) -> PipelineState:
        updated = self.hypothesis_agent.run(state, self._logger_for(state))
        return self._persist(updated)

    def _node_code(self, state: PipelineState) -> PipelineState:
        updated = self.code_agent.run(state, self._logger_for(state))
        return self._persist(updated)

    def _node_critic(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        logger = self._logger_for(state)
        exec_res = ExecutionResult.model_validate(state["execution_result"])
        hyp = Hypothesis.model_validate(state["hypothesis"])

        report = CriticReport.model_validate(self.critic_fn(exec_res, hyp))
        duration = time.perf_counter() - start
        event = logger.log(
            agent="statistical_critic",
            action="evaluate_experiment",
            parent_id=state.get("last_event_id"),
            input_summary=f"job_id={exec_res.job_id}, hyp={hyp.hypothesis_id}",
            output_summary=f"verdict={report.verdict}, p_value={report.p_value}",
            citations=hyp.supporting_chunks,
            duration_s=duration,
        )

        next_step = "synthesis" if report.verdict == "accept" else "hypothesis_generation"
        if report.verdict == "need_more_runs":
            next_step = "code_execution"

        merged = dict(state)
        merged.update(
            {
                "critic_report": report.model_dump(),
                "critic_feedback": f"{report.verdict}: {report.explanation}",
                "last_event_id": event.event_id,
                "current_step": next_step,
            }
        )
        return self._persist(PipelineState(**merged))

    def _node_synthesis(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        logger = self._logger_for(state)
        hyp = Hypothesis.model_validate(state["hypothesis"])
        exec_res = ExecutionResult.model_validate(state["execution_result"])
        critic = CriticReport.model_validate(state["critic_report"])
        citations = list(state.get("citations") or [])

        abstract = self.synthesize_fn(hyp, exec_res, critic, citations)
        duration = time.perf_counter() - start
        event = logger.log(
            agent="synthesis",
            action="generate_abstract",
            parent_id=state.get("last_event_id"),
            input_summary=f"hyp={hyp.hypothesis_id}, verdict={critic.verdict}",
            output_summary=str(abstract.get("abstract_text", "synthesized"))[:200],
            citations=citations,
            duration_s=duration,
        )

        merged = dict(state)
        merged.update(
            {
                "final_abstract": abstract,
                "status": "completed",
                "current_step": "completed",
                "last_event_id": event.event_id,
            }
        )
        return self._persist(PipelineState(**merged))

    def _node_finalize_failure(self, state: PipelineState) -> PipelineState:
        logger = self._logger_for(state)
        errors = list(state.get("errors") or [])
        max_iter = state.get("max_iterations", self.config.max_iterations)
        max_ret = state.get("max_code_retries", self.config.max_code_retries)
        reason = (
            f"Stopped gracefully after iteration={state.get('iteration', 0)}/{max_iter}, "
            f"code_retries={state.get('code_retries', 0)}/{max_ret}."
        )
        errors.append(reason)
        event = logger.log(
            agent="orchestrator",
            action="finalize_failure",
            parent_id=state.get("last_event_id"),
            input_summary=f"step={state.get('current_step')}",
            output_summary=reason,
        )
        merged = dict(state)
        merged.update(
            {
                "status": "max_iterations_reached",
                "current_step": "stopped",
                "errors": errors,
                "last_event_id": event.event_id,
            }
        )
        return self._persist(PipelineState(**merged))

    @staticmethod
    def _route_entry(state: PipelineState) -> str:
        step = state.get("current_step", "literature_review")
        valid = {
            "literature_review",
            "hypothesis_generation",
            "code_execution",
            "critic_review",
            "synthesis",
        }
        return step if step in valid else "literature_review"

    @staticmethod
    def _route_after_code(state: PipelineState) -> str:
        exec_res = state.get("execution_result") or {}
        if exec_res.get("status") == "success":
            return "critic_review"
        retries = int(state.get("code_retries", 0))
        max_retries = int(state.get("max_code_retries", 3))
        if retries < max_retries:
            return "code_execution"
        iteration = int(state.get("iteration", 0))
        max_iterations = int(state.get("max_iterations", 5))
        if iteration < max_iterations:
            return "hypothesis_generation"
        return "finalize_failure"

    @staticmethod
    def _route_after_critic(state: PipelineState) -> str:
        critic = state.get("critic_report") or {}
        verdict = critic.get("verdict")
        if verdict == "accept":
            return "synthesis"

        iteration = int(state.get("iteration", 0))
        max_iterations = int(state.get("max_iterations", 5))
        if iteration >= max_iterations:
            return "finalize_failure"

        if verdict == "need_more_runs":
            retries = int(state.get("code_retries", 0))
            max_retries = int(state.get("max_code_retries", 3))
            if retries < max_retries:
                return "code_execution"
        return "hypothesis_generation"

    def _compile_graph(self) -> Any:
        graph = StateGraph(PipelineState)
        graph.add_node("literature_review", self._node_literature)
        graph.add_node("hypothesis_generation", self._node_hypothesis)
        graph.add_node("code_execution", self._node_code)
        graph.add_node("critic_review", self._node_critic)
        graph.add_node("synthesis", self._node_synthesis)
        graph.add_node("finalize_failure", self._node_finalize_failure)

        graph.add_conditional_edges(
            START,
            self._route_entry,
            {
                "literature_review": "literature_review",
                "hypothesis_generation": "hypothesis_generation",
                "code_execution": "code_execution",
                "critic_review": "critic_review",
                "synthesis": "synthesis",
            },
        )
        graph.add_edge("literature_review", "hypothesis_generation")
        graph.add_edge("hypothesis_generation", "code_execution")
        graph.add_conditional_edges(
            "code_execution",
            self._route_after_code,
            {
                "critic_review": "critic_review",
                "code_execution": "code_execution",
                "hypothesis_generation": "hypothesis_generation",
                "finalize_failure": "finalize_failure",
            },
        )
        graph.add_conditional_edges(
            "critic_review",
            self._route_after_critic,
            {
                "synthesis": "synthesis",
                "code_execution": "code_execution",
                "hypothesis_generation": "hypothesis_generation",
                "finalize_failure": "finalize_failure",
            },
        )
        graph.add_edge("synthesis", END)
        graph.add_edge("finalize_failure", END)
        return graph.compile()

    def _recursion_limit(self) -> int:
        return max(25, (self.config.max_iterations + 2) * (self.config.max_code_retries + 4))

    def run(
        self,
        topic: str,
        *,
        run_id: str | None = None,
        peer_reviewed_only: bool = False,
    ) -> PipelineState:
        """Start a fresh discovery pipeline run from a research topic."""
        rid = run_id or uuid.uuid4().hex[:8]
        initial = create_initial_state(
            run_id=rid,
            topic=topic,
            max_iterations=self.config.max_iterations,
            max_code_retries=self.config.max_code_retries,
            peer_reviewed_only=peer_reviewed_only,
        )
        self.checkpoints.save(initial)
        result: dict[str, Any] = self._graph.invoke(
            initial,
            config={"recursion_limit": self._recursion_limit()},
        )
        return PipelineState(**result)

    def resume(self, run_id: str) -> PipelineState:
        """Resume an interrupted or checkpointed discovery run from disk."""
        saved = self.checkpoints.load(run_id)
        if saved.get("status") == "completed":
            return saved
        result: dict[str, Any] = self._graph.invoke(
            saved,
            config={"recursion_limit": self._recursion_limit()},
        )
        return PipelineState(**result)


def run_pipeline(
    topic: str,
    *,
    config: OrchestratorConfig | None = None,
    run_id: str | None = None,
    peer_reviewed_only: bool = False,
) -> PipelineState:
    """Convenience entry point to execute the end-to-end discovery workflow."""
    workflow = OrchestratorWorkflow(config=config)
    return workflow.run(topic=topic, run_id=run_id, peer_reviewed_only=peer_reviewed_only)
