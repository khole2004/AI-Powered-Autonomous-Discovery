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
from orchestrator.agents.code_executor import is_reviewable
from orchestrator.checkpoint import CheckpointManager
from orchestrator.config import OrchestratorConfig, load_config
from orchestrator.contracts import CriticReport, ExecutionResult, Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.logger import RunLogger
from orchestrator.state import PipelineState, create_initial_state

# Module 4 verdicts that are reported as they are, without repeating the experiment:
# the review is finished and rerunning would not change what it says. Only
# "inconclusive"; "incomplete" keeps the bounded code retry.
REPORT_WITHOUT_RERUN = frozenset({"inconclusive"})


def next_step_after_critic(report: dict[str, Any], state: PipelineState) -> str:
    """The one routing rule after the critic, used by the node and the graph edge.

    In order: review_failed -> finalize_review_failed (stop, no automatic retry);
    accept -> synthesis; Module 4 verdict in REPORT_WITHOUT_RERUN -> synthesis;
    iteration limit reached -> finalize_failure; need_more_runs with code retries
    left -> code_execution; otherwise -> hypothesis_generation.
    """
    verdict = report.get("verdict")
    if verdict == "review_failed":
        return "finalize_review_failed"
    if verdict == "accept":
        return "synthesis"
    if report.get("module4_verdict") in REPORT_WITHOUT_RERUN:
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


def _evidence_paper_ids(state: PipelineState, chunk_ids: list[str]) -> list[str]:
    """Paper ids of the cited chunks, looked up in retrieved_chunks (first-seen order)."""
    by_chunk = {
        c.get("chunk_id"): c.get("paper_id")
        for c in state.get("retrieved_chunks") or []
        if isinstance(c, dict)
    }
    paper_ids: list[str] = []
    for chunk_id in chunk_ids:
        paper_id = by_chunk.get(chunk_id)
        if paper_id and paper_id not in paper_ids:
            paper_ids.append(paper_id)
    return paper_ids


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
        self._integration_info: dict[str, str] = {}
        run_code_fn = self._select_sandbox(run_code_fn)
        critic_fn = self._select_critic(critic_fn)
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
    def integration_info(self) -> dict[str, str]:
        """Which sandbox and critic are in use: "mock", "module3"/"module4", or "custom"."""
        return dict(self._integration_info)

    def _select_sandbox(self, run_code_fn: SandboxRunnerFn | None) -> SandboxRunnerFn | None:
        """`run_code_fn`, when given, always wins; else config.sandbox ("mock" default).

        "module3" checks MODULE3_DIR, MODULE3_PYTHON and Docker first and raises
        bridges.IntegrationConfigError naming what is missing.
        """
        if run_code_fn is not None:
            self._integration_info["sandbox"] = "custom"
            return run_code_fn
        if self.config.sandbox == "module3":
            from orchestrator.bridges import Module3Sandbox, check_module3_ready

            assert self.config.module3_dir is not None  # enforced by OrchestratorConfig
            check_module3_ready(self.config.module3_dir, self.config.module3_python)
            self._integration_info["sandbox"] = "module3"
            return Module3Sandbox(
                self.config.module3_dir,
                python=self.config.module3_python,
                process_timeout_s=self.config.module3_process_limit_s,
                output_dir=self.config.output_dir,
            )
        self._integration_info["sandbox"] = "mock"
        return None

    def _select_critic(self, critic_fn: CriticFn | None) -> CriticFn | None:
        """`critic_fn`, when given, always wins; else config.critic ("mock" default)."""
        if critic_fn is not None:
            self._integration_info["critic"] = "custom"
            return critic_fn
        if self.config.critic == "module4":
            from orchestrator.bridges import check_module4_ready, make_module4_process_critic

            assert self.config.module4_src_dir is not None  # enforced by OrchestratorConfig
            check_module4_ready(self.config.module4_src_dir, self.config.module4_python)
            self._integration_info["critic"] = "module4"
            return make_module4_process_critic(
                self.config.module4_src_dir,
                python=self.config.module4_python,
                timeout_s=self.config.module4_timeout_s,
            )
        self._integration_info["critic"] = "mock"
        return None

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

        route = next_step_after_critic(report.model_dump(), state)
        if route == "finalize_review_failed":
            next_step = "critic_review"  # resume retries only the critic review
        elif route == "finalize_failure":
            # As before: the step that would come next; finalize_failure then stops.
            next_step = (
                "code_execution" if report.verdict == "need_more_runs" else "hypothesis_generation"
            )
        else:
            next_step = route

        merged = dict(state)
        merged.update(
            {
                "critic_report": report.model_dump(),
                "critic_feedback": f"{report.verdict}: {report.explanation}",
                "last_event_id": event.event_id,
                "current_step": next_step,
            }
        )
        if merged.get("status") == "critic_review_failed":
            merged["status"] = "running"  # a resumed review went through
        return self._persist(PipelineState(**merged))

    def _node_synthesis(self, state: PipelineState) -> PipelineState:
        start = time.perf_counter()
        logger = self._logger_for(state)
        hyp = Hypothesis.model_validate(state["hypothesis"])
        exec_res = ExecutionResult.model_validate(state["execution_result"])
        critic = CriticReport.model_validate(state["critic_report"])
        citations = list(state.get("citations") or [])

        abstract = dict(self.synthesize_fn(hyp, exec_res, critic, citations))
        abstract.setdefault(
            "evidence_paper_ids", _evidence_paper_ids(state, list(hyp.supporting_chunks))
        )
        duration = time.perf_counter() - start
        event = logger.log(
            agent="synthesis",
            action="generate_abstract",
            parent_id=state.get("last_event_id"),
            input_summary=(
                f"hyp={hyp.hypothesis_id}, verdict={critic.verdict}, "
                f"reporting_verdict={critic.reporting_verdict}"
            ),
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

    def _node_finalize_review_failed(self, state: PipelineState) -> PipelineState:
        """Stop safely when the critic review itself failed (Module 4 invalid_input /
        internal_error). The error is kept and current_step stays "critic_review", so
        resume retries only the review once the cause is fixed. No automatic retry."""
        logger = self._logger_for(state)
        report = state.get("critic_report") or {}
        reason = (
            f"Critic review failed (Module 4 outcome={report.get('module4_outcome')}): "
            f"{report.get('explanation')} Fix the cause, then resume to retry only the "
            "critic review."
        )
        errors = list(state.get("errors") or [])
        errors.append(reason)
        event = logger.log(
            agent="orchestrator",
            action="finalize_review_failed",
            parent_id=state.get("last_event_id"),
            input_summary=f"job_id={report.get('job_id')}",
            output_summary=reason[:200],
        )
        merged = dict(state)
        merged.update(
            {
                "status": "critic_review_failed",
                "current_step": "critic_review",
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
        # Only a success with numeric metrics is reviewed (code_executor.review_blocker).
        # "partial" is retried like a failure until Module 4 supports it, and a success
        # without metrics is retried instead of being reviewed as "inconclusive".
        if is_reviewable(state.get("execution_result")):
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
        return next_step_after_critic(state.get("critic_report") or {}, state)

    def _compile_graph(self) -> Any:
        graph = StateGraph(PipelineState)
        graph.add_node("literature_review", self._node_literature)
        graph.add_node("hypothesis_generation", self._node_hypothesis)
        graph.add_node("code_execution", self._node_code)
        graph.add_node("critic_review", self._node_critic)
        graph.add_node("synthesis", self._node_synthesis)
        graph.add_node("finalize_failure", self._node_finalize_failure)
        graph.add_node("finalize_review_failed", self._node_finalize_review_failed)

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
                "finalize_review_failed": "finalize_review_failed",
            },
        )
        graph.add_edge("synthesis", END)
        graph.add_edge("finalize_failure", END)
        graph.add_edge("finalize_review_failed", END)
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
