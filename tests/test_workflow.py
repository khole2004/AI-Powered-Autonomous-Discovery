"""End-to-end integration tests for the LangGraph OrchestratorWorkflow."""

from pathlib import Path

from orchestrator.cli import main as cli_main
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import CodeJob, CriticReport, ExecutionResult, Hypothesis
from orchestrator.logger import RunLogger
from orchestrator.workflow import OrchestratorWorkflow


def _cfg(tmp_path: Path, **overrides: object) -> OrchestratorConfig:
    return OrchestratorConfig(
        llm_provider="mock",
        log_dir=tmp_path / "logs",
        checkpoint_dir=tmp_path / "ckpts",
        output_dir=tmp_path / "outputs",
        **overrides,  # type: ignore[arg-type]
    )


def test_end_to_end_mock_pipeline_completes_without_human_step(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    memory_snapshots: list[str] = []

    wf = OrchestratorWorkflow(
        config=cfg,
        memory_store_fn=lambda rid, _state: memory_snapshots.append(rid),
    )
    final_state = wf.run("Sparse fine-tuning stability", run_id="e2e01")

    assert final_state["status"] == "completed"
    assert final_state["critic_report"]["verdict"] == "accept"
    assert final_state["final_abstract"] is not None
    assert len(memory_snapshots) >= 5

    events = RunLogger("e2e01", log_dir=cfg.log_dir).read_events()
    agents = [e.agent for e in events]
    assert agents == [
        "literature_reviewer",
        "hypothesis_generator",
        "code_executor",
        "statistical_critic",
        "synthesis",
    ]


def test_code_retry_and_critic_need_more_runs_routing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=4, max_code_retries=3)
    sandbox_calls = 0
    critic_calls = 0

    def flaky_sandbox(job: CodeJob) -> ExecutionResult:
        nonlocal sandbox_calls
        sandbox_calls += 1
        if sandbox_calls == 1:
            return ExecutionResult(
                job_id=job.job_id,
                status="error",
                stderr="NameError: name 'np' is not defined",
                exit_code=1,
                duration_s=0.2,
                attempts=1,
            )
        return ExecutionResult(
            job_id=job.job_id,
            status="success",
            stdout="ok",
            exit_code=0,
            duration_s=0.4,
            attempts=1,
            metrics={"group_a": [0.85] * 8, "group_b": [0.75] * 8},
        )

    def staged_critic(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        nonlocal critic_calls
        critic_calls += 1
        if critic_calls == 1:
            return CriticReport(
                job_id=result.job_id,
                test="welch_t_test",
                p_value=0.09,
                verdict="need_more_runs",
                explanation="Need more seeds.",
            )
        return CriticReport(
            job_id=result.job_id,
            test="welch_t_test",
            p_value=0.003,
            ci_95=(0.05, 0.15),
            effect_size=1.2,
            verdict="accept",
            explanation="Significant after additional seeds.",
        )

    wf = OrchestratorWorkflow(config=cfg, run_code_fn=flaky_sandbox, critic_fn=staged_critic)
    state = wf.run("Retry routing test", run_id="retry01")

    assert state["status"] == "completed"
    assert sandbox_calls == 3  # 1 fail + 1 retry pass + 1 extra run from need_more_runs
    assert critic_calls == 2


def test_critic_reject_triggers_new_hypothesis_and_respects_max_iterations(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=2, max_code_retries=2)

    def always_reject(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        return CriticReport(
            job_id=result.job_id,
            test="welch_t_test",
            p_value=0.72,
            verdict="reject",
            explanation="Null result.",
        )

    wf = OrchestratorWorkflow(config=cfg, critic_fn=always_reject)
    state = wf.run("Bounded loop test", run_id="bound01")

    assert state["status"] == "max_iterations_reached"
    assert state["iteration"] == 2
    assert len(state["hypothesis_history"]) == 2
    assert state["final_abstract"] is None


def test_cli_invocation_creates_checkpoint_and_logs(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")  # type: ignore[attr-defined]
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))  # type: ignore[attr-defined]
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpts"))  # type: ignore[attr-defined]

    exit_code = cli_main(["--topic", "CLI pipeline test", "--run-id", "cli01", "--mock"])
    assert exit_code == 0
    assert (tmp_path / "logs" / "run_cli01.jsonl").exists()
    assert (tmp_path / "ckpts" / "cli01.json").exists()
