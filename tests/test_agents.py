"""Unit tests for BaseAgent, timeout enforcement, LogEvent emission, and core agents."""

import time
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters import code_job_to_module3_input, default_mock_run_code
from orchestrator.agents import (
    BaseAgent,
    CodeExecutorAgent,
    HypothesisGeneratorAgent,
    LiteratureReviewerAgent,
)
from orchestrator.agents.base_agent import AgentTimeoutError
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import CodeJob, ExecutionResult
from orchestrator.logger import RunLogger
from orchestrator.state import PipelineState, create_initial_state


class _SlowAgent(BaseAgent):
    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        time.sleep(1.5)
        return {}, {}


def test_three_agents_run_and_emit_parent_linked_logs(tmp_path: Path) -> None:
    cfg = OrchestratorConfig(
        llm_provider="mock",
        log_dir=tmp_path / "logs",
        checkpoint_dir=tmp_path / "ckpts",
    )
    logger = RunLogger(run_id="agents01", log_dir=cfg.log_dir)
    state = create_initial_state(run_id="agents01", topic="regularization", peer_reviewed_only=True)

    lit = LiteratureReviewerAgent(config=cfg)
    hyp = HypothesisGeneratorAgent(config=cfg)
    exe = CodeExecutorAgent(config=cfg)

    state = lit.run(state, logger)
    assert state["citations"] == ["pubmed:39120411#c2"]
    assert all(c["peer_reviewed"] for c in state["retrieved_chunks"])

    state = hyp.run(state, logger)
    assert state["hypothesis"] is not None
    assert state["hypothesis"]["hypothesis_id"] == "h-001"

    state = exe.run(state, logger)
    assert state["execution_result"] is not None
    assert state["execution_result"]["status"] == "success"

    events = logger.read_events()
    assert len(events) == 3
    assert events[0].parent_id is None
    assert events[1].parent_id == events[0].event_id
    assert events[2].parent_id == events[1].event_id


def test_agent_step_timeout_raises_and_logs(tmp_path: Path) -> None:
    cfg = OrchestratorConfig(
        llm_provider="mock",
        step_timeout_s=1,
        log_dir=tmp_path / "logs",
    )
    logger = RunLogger(run_id="timeout01", log_dir=cfg.log_dir)
    slow = _SlowAgent(name="slow_agent", prompt_file="missing.md", config=cfg)
    state = create_initial_state(run_id="timeout01", topic="timeout test")

    with pytest.raises(AgentTimeoutError):
        slow.run(state, logger)

    events = logger.read_events()
    assert len(events) == 1
    assert events[0].action == "timeout"


# --- CodeExecutor: paper_id traceability, id cross-check, partial status ---


def _state_with_hypothesis(cfg: OrchestratorConfig, run_id: str) -> PipelineState:
    logger = RunLogger(run_id=run_id, log_dir=cfg.log_dir)
    state = create_initial_state(run_id=run_id, topic="regularization")
    state = LiteratureReviewerAgent(config=cfg).run(state, logger)
    return HypothesisGeneratorAgent(config=cfg).run(state, logger)


def _cfg_for(tmp_path: Path) -> OrchestratorConfig:
    return OrchestratorConfig(
        llm_provider="mock", log_dir=tmp_path / "logs", checkpoint_dir=tmp_path / "ckpts"
    )


def test_code_job_paper_id_comes_from_first_supporting_chunk(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "pid01")
    jobs: list[CodeJob] = []

    def sandbox(job: CodeJob) -> ExecutionResult:
        jobs.append(job)
        return default_mock_run_code(job)

    state = CodeExecutorAgent(config=cfg, run_code_fn=sandbox).run(
        state, RunLogger(run_id="pid01", log_dir=cfg.log_dir)
    )
    first = state["hypothesis"]["supporting_chunks"][0]
    expected = next(c["paper_id"] for c in state["retrieved_chunks"] if c["chunk_id"] == first)
    assert jobs[0].paper_id == expected
    assert code_job_to_module3_input(jobs[0])["paper_id"] == expected
    assert state["code_job"]["paper_id"] == expected


def test_paper_id_left_out_when_chunk_not_found(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "pid02")
    state["retrieved_chunks"] = []
    jobs: list[CodeJob] = []

    def sandbox(job: CodeJob) -> ExecutionResult:
        jobs.append(job)
        return default_mock_run_code(job)

    state = CodeExecutorAgent(config=cfg, run_code_fn=sandbox).run(
        state, RunLogger(run_id="pid02", log_dir=cfg.log_dir)
    )
    assert jobs[0].paper_id is None
    assert "paper_id" not in code_job_to_module3_input(jobs[0])
    assert not any("does not match" in e for e in state["errors"])


def test_mismatched_returned_ids_are_recorded(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "pid03")

    def sandbox(job: CodeJob) -> ExecutionResult:
        return default_mock_run_code(job).model_copy(
            update={"hypothesis_id": "h-999", "paper_id": "other:1"}
        )

    state = CodeExecutorAgent(config=cfg, run_code_fn=sandbox).run(
        state, RunLogger(run_id="pid03", log_dir=cfg.log_dir)
    )
    assert any("returned hypothesis_id='h-999'" in e for e in state["errors"])
    assert any("returned paper_id='other:1'" in e for e in state["errors"])
    assert state["execution_result"]["status"] == "success"  # recorded, not blocked


def test_partial_result_is_not_sent_for_review(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "part01")

    def sandbox(job: CodeJob) -> ExecutionResult:
        return ExecutionResult(job_id=job.job_id, status="partial", exit_code=0, duration_s=1.0)

    state = CodeExecutorAgent(config=cfg, run_code_fn=sandbox).run(
        state, RunLogger(run_id="part01", log_dir=cfg.log_dir)
    )
    assert state["current_step"] == "code_execution"
    assert any("(partial)" in e for e in state["errors"])
    assert "history" not in state["execution_result"]  # nothing added that Module 3 did not send
