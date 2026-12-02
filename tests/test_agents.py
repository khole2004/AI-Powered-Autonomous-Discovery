"""Unit tests for BaseAgent, timeout enforcement, LogEvent emission, and core agents."""

import time
from pathlib import Path
from typing import Any

import pytest

from orchestrator.agents import (
    BaseAgent,
    CodeExecutorAgent,
    HypothesisGeneratorAgent,
    LiteratureReviewerAgent,
)
from orchestrator.agents.base_agent import AgentTimeoutError
from orchestrator.config import OrchestratorConfig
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
