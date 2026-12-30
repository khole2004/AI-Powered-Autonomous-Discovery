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
from orchestrator.agents.code_executor import _module3_seeds, has_numeric_metrics, review_blocker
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


# --- Module 3 mode (SANDBOX=module3): run_experiment(seed) code, job_type and seeds ---


def _module3_cfg(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
    values: dict[str, Any] = {
        "llm_provider": "mock", "log_dir": tmp_path / "logs", "checkpoint_dir": tmp_path / "ck",
        "sandbox": "module3", "module3_dir": tmp_path, "code_timeout_s": 120,
        "step_timeout_s": 661,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)


def _run_executor(cfg: OrchestratorConfig, state: PipelineState) -> tuple[list[CodeJob], Any]:
    jobs: list[CodeJob] = []

    def sandbox(job: CodeJob) -> ExecutionResult:
        jobs.append(job)
        return default_mock_run_code(job)

    new_state = CodeExecutorAgent(config=cfg, run_code_fn=sandbox).run(
        state, RunLogger(run_id=state["run_id"], log_dir=cfg.log_dir)
    )
    return jobs, new_state


def test_module3_mode_sends_ml_experiment_with_configured_seeds(tmp_path: Path) -> None:
    cfg = _module3_cfg(tmp_path)
    jobs, _ = _run_executor(cfg, _state_with_hypothesis(_cfg_for(tmp_path), "m3a"))
    job = jobs[0]
    assert (job.job_type, job.seeds, job.timeout_s) == ("ml_experiment", [42, 43, 44], 120)
    assert "def run_experiment(seed):" in job.code and "group_a" not in job.code
    payload = code_job_to_module3_input(job)
    assert payload["job_type"] == "ml_experiment" and payload["seeds"] == [42, 43, 44]


def test_module3_mode_need_more_runs_adds_new_seeds(tmp_path: Path) -> None:
    cfg = _module3_cfg(tmp_path, module3_seeds=[7, 9])
    state = _state_with_hypothesis(_cfg_for(tmp_path), "m3b")
    state["critic_feedback"] = "need_more_runs: borderline"
    jobs, _ = _run_executor(cfg, state)
    assert jobs[0].seeds == [7, 9, 10, 11]


def test_module3_seeds_grow_on_every_need_more_runs_retry() -> None:
    def seeds(previous_job: dict | None, critic_report: dict | None, **kw: Any) -> list[int]:
        return _module3_seeds(
            [42, 43, 44], more_runs=kw.get("more_runs", True), hypothesis_id="h-1",
            previous_job=previous_job, critic_report=critic_report,
        )

    first = seeds(None, None, more_runs=False)
    assert first == [42, 43, 44]  # default seed set unchanged
    second = seeds({"job_id": "j-1", "hypothesis_id": "h-1", "seeds": first},
                   {"job_id": "j-1", "verdict": "need_more_runs"})
    assert second == [42, 43, 44, 45, 46, 47]
    third = seeds({"job_id": "j-2", "hypothesis_id": "h-1", "seeds": second},
                  {"job_id": "j-2", "verdict": "need_more_runs"})
    assert third == [42, 43, 44, 45, 46, 47, 48, 49, 50]
    assert len(set(third)) == len(third)
    # A retry after a failed run (the report is about an older job) reuses the seeds.
    assert seeds({"job_id": "j-3", "hypothesis_id": "h-1", "seeds": third},
                 {"job_id": "j-2", "verdict": "need_more_runs"}) == third
    # A new hypothesis starts again from the configured seeds.
    assert seeds({"job_id": "j-3", "hypothesis_id": "h-0", "seeds": third},
                 {"job_id": "j-3", "verdict": "need_more_runs"}, more_runs=False) == first


def test_mock_mode_job_is_unchanged(tmp_path: Path) -> None:
    jobs, _ = _run_executor(_cfg_for(tmp_path), _state_with_hypothesis(_cfg_for(tmp_path), "m3c"))
    assert (jobs[0].job_type, jobs[0].seeds) == (None, None)
    assert "group_a" in jobs[0].code
    assert "job_type" not in code_job_to_module3_input(jobs[0])


def test_success_without_numeric_metrics_is_not_reviewed(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "nm01")

    def empty_metrics(job: CodeJob) -> ExecutionResult:
        return ExecutionResult(
            job_id=job.job_id, status="success", exit_code=0, duration_s=1.0,
            metrics={"summary": {}, "total_runs": 0},
        )

    state = CodeExecutorAgent(config=cfg, run_code_fn=empty_metrics).run(
        state, RunLogger(run_id="nm01", log_dir=cfg.log_dir)
    )
    assert state["current_step"] == "code_execution"
    assert any("no numeric metric values" in e for e in state["errors"])


# Module 3's bookkeeping when runs finished but returned no numeric metric (shape from
# Module 3 run_job.py at 68b54a9): `sample_sizes` is a list of numbers, not a metric.
MODULE3_BOOKKEEPING_ONLY = {
    "sample_sizes": [30, 30, 30], "total_runs": 3, "successful_runs": 3,
    "runs": [{"seed": 42, "metrics": {"label": "a"}, "sample_size": 30}],
    "summary": {}, "comparison_metadata": [], "hypothesis_id": "h-1", "resource_usage": {},
}


def test_bookkeeping_lists_are_not_metrics() -> None:
    def result(metrics: dict) -> ExecutionResult:
        return ExecutionResult(
            job_id="j", status="success", exit_code=0, duration_s=1.0, metrics=metrics
        )

    assert not has_numeric_metrics(result(MODULE3_BOOKKEEPING_ONLY))
    assert "no numeric metric values" in (review_blocker(result(MODULE3_BOOKKEEPING_ONLY)) or "")
    with_metric = {**MODULE3_BOOKKEEPING_ONLY, "accuracy": [0.8, 0.82, 0.81]}
    assert has_numeric_metrics(result(with_metric)) and review_blocker(result(with_metric)) is None


def test_success_with_only_sample_sizes_is_not_reviewed(tmp_path: Path) -> None:
    cfg = _cfg_for(tmp_path)
    state = _state_with_hypothesis(cfg, "nm03")

    def bookkeeping_only(job: CodeJob) -> ExecutionResult:
        return ExecutionResult(
            job_id=job.job_id, status="success", exit_code=0, duration_s=1.0,
            metrics=dict(MODULE3_BOOKKEEPING_ONLY),
        )

    state = CodeExecutorAgent(config=cfg, run_code_fn=bookkeeping_only).run(
        state, RunLogger(run_id="nm03", log_dir=cfg.log_dir)
    )
    assert state["current_step"] == "code_execution"
    assert any("no numeric metric values" in e for e in state["errors"])
