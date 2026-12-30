"""End-to-end integration tests for the LangGraph OrchestratorWorkflow."""

import json
from pathlib import Path

from orchestrator.adapters import default_mock_run_code, make_module4_critic_fn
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


# --- Three verdicts, review_failed and the real Module 3 -> Module 4 path ---

_FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _j005_raw() -> dict:
    return json.loads(
        (_FIXTURES / "module3" / "j005_rev2_execution_result.json").read_text(encoding="utf-8")
    )


def _m4_j005_rev2() -> dict:
    return json.loads(
        (_FIXTURES / "module4" / "module4_module3_j005_rev2.json").read_text(encoding="utf-8")
    )


def test_real_j005_inconclusive_goes_to_synthesis_without_rerun(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=3, max_code_retries=3)
    sandbox_calls = 0
    sent_to_module4: list[dict] = []

    def module3_sandbox(job: CodeJob) -> dict:
        nonlocal sandbox_calls
        sandbox_calls += 1
        return _j005_raw()  # Module 3's real output, unchanged

    def module4_review(data: dict) -> dict:
        sent_to_module4.append(data)
        return _m4_j005_rev2()  # Module 4 fa44ebc's real review of that output

    wf = OrchestratorWorkflow(
        config=cfg, run_code_fn=module3_sandbox, critic_fn=make_module4_critic_fn(module4_review)
    )
    state = wf.run("Seed stability", run_id="j005wf")

    assert state["status"] == "completed"
    assert sandbox_calls == 1
    assert sent_to_module4 == [_j005_raw()]
    assert state["execution_result"] == _j005_raw()
    assert state["execution_result"]["resource_usage"]["peak_memory_bytes"] == 123312537
    assert state["execution_result"]["duration_s"] == 22.033
    assert len(state["execution_result"]["history"]) == 3

    critic = state["critic_report"]
    assert (critic["verdict"], critic["module4_verdict"]) == ("need_more_runs", "inconclusive")
    abstract = state["final_abstract"]
    assert abstract["routing_verdict"] == "need_more_runs"
    assert abstract["verdict"] == "need_more_runs"
    assert abstract["module4_verdict"] == "inconclusive"
    assert abstract["reporting_verdict"] == "inconclusive"
    # The real file's ids are j-005 / h-005, not this run's job: recorded, not hidden.
    assert any("returned job_id='j-005'" in e for e in state["errors"])
    assert any("returned hypothesis_id='h-005'" in e for e in state["errors"])


def test_incomplete_keeps_the_bounded_code_retry(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=2, max_code_retries=2)
    sandbox_calls = 0

    def counting_sandbox(job: CodeJob) -> ExecutionResult:
        nonlocal sandbox_calls
        sandbox_calls += 1
        return default_mock_run_code(job)

    def incomplete(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        return CriticReport(
            job_id=result.job_id, test="t", verdict="need_more_runs",
            explanation="not enough", module4_verdict="incomplete", module4_outcome="reviewed",
        )

    wf = OrchestratorWorkflow(config=cfg, run_code_fn=counting_sandbox, critic_fn=incomplete)
    state = wf.run("Incomplete loop", run_id="inc01")
    assert state["status"] == "max_iterations_reached"
    assert state["final_abstract"] is None
    assert sandbox_calls > 1


def test_review_failed_stops_and_resume_retries_only_the_critic(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=3, max_code_retries=3)
    sandbox_calls = 0
    critic_calls = 0

    def counting_sandbox(job: CodeJob) -> ExecutionResult:
        nonlocal sandbox_calls
        sandbox_calls += 1
        return default_mock_run_code(job)

    def broken_module4(_data: dict) -> dict:
        nonlocal critic_calls
        critic_calls += 1
        return {"outcome": "invalid_input", "verdict": None, "message": "schema not recognised"}

    wf = OrchestratorWorkflow(
        config=cfg, run_code_fn=counting_sandbox, critic_fn=make_module4_critic_fn(broken_module4)
    )
    state = wf.run("Review failure", run_id="rf01")
    assert state["status"] == "critic_review_failed"
    assert state["current_step"] == "critic_review"
    assert state["critic_report"]["verdict"] == "review_failed"
    assert "schema not recognised" in state["errors"][-1]
    assert state["final_abstract"] is None
    assert (sandbox_calls, critic_calls) == (1, 1)  # no automatic retry

    def fixed_critic(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        nonlocal critic_calls
        critic_calls += 1
        return CriticReport(job_id=result.job_id, test="t", verdict="accept", explanation="ok")

    resumed = OrchestratorWorkflow(
        config=cfg, run_code_fn=counting_sandbox, critic_fn=fixed_critic
    ).resume("rf01")
    assert resumed["status"] == "completed"
    assert (sandbox_calls, critic_calls) == (1, 2)  # only the critic ran again


def test_mock_run_reports_evidence_paper_ids_and_verdicts(tmp_path: Path) -> None:
    state = OrchestratorWorkflow(config=_cfg(tmp_path)).run("Evidence ids", run_id="ev01")
    abstract = state["final_abstract"]
    by_chunk = {c["chunk_id"]: c["paper_id"] for c in state["retrieved_chunks"]}
    expected = list(dict.fromkeys(by_chunk[c] for c in state["hypothesis"]["supporting_chunks"]))
    assert abstract["evidence_paper_ids"] == expected and expected
    assert abstract["reporting_verdict"] == abstract["routing_verdict"] == "accept"
    assert abstract["module4_verdict"] is None
    assert state["code_job"]["paper_id"] == expected[0]


def test_cli_summary_shows_all_three_verdicts(
    tmp_path: Path, monkeypatch: object, capsys: object
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")  # type: ignore[attr-defined]
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))  # type: ignore[attr-defined]
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpts"))  # type: ignore[attr-defined]
    assert cli_main(["--topic", "CLI verdicts", "--run-id", "cli02", "--mock"]) == 0
    out = capsys.readouterr().out  # type: ignore[attr-defined]
    summary = json.loads(out[out.index("{"):])
    assert summary["critic_verdict"] == summary["routing_verdict"] == "accept"
    assert summary["reporting_verdict"] == "accept"
    assert summary["module4_verdict"] is None


def test_success_without_metrics_never_reaches_critic_or_synthesis(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=2, max_code_retries=2)
    sandbox_calls = 0
    critic_calls = 0

    def no_metrics(job: CodeJob) -> ExecutionResult:
        nonlocal sandbox_calls
        sandbox_calls += 1
        return ExecutionResult(
            job_id=job.job_id, status="success", exit_code=0, duration_s=1.0, metrics={}
        )

    def counting_critic(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        nonlocal critic_calls
        critic_calls += 1
        return CriticReport(
            job_id=result.job_id, test="t", verdict="need_more_runs", explanation="x",
            module4_verdict="inconclusive",
        )

    state = OrchestratorWorkflow(
        config=cfg, run_code_fn=no_metrics, critic_fn=counting_critic
    ).run("No metrics", run_id="nm02")
    assert state["status"] == "max_iterations_reached"
    assert critic_calls == 0 and sandbox_calls > 1
    assert state["final_abstract"] is None
    assert any("no numeric metric values" in e for e in state["errors"])


def test_exit_code_none_result_uses_bounded_retry(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, max_iterations=3, max_code_retries=3)
    calls = 0

    def timeout_then_ok(job: CodeJob) -> ExecutionResult | dict:
        nonlocal calls
        calls += 1
        if calls == 1:  # Module 3's shape for a sandbox timeout
            return {
                "job_id": job.job_id, "status": "timeout", "stdout": "",
                "stderr": "Execution timed out.", "exit_code": None, "duration_s": 30.1,
                "attempts": 1, "metrics": {}, "artifacts": [],
            }
        return default_mock_run_code(job)

    state = OrchestratorWorkflow(config=cfg, run_code_fn=timeout_then_ok).run(
        "Timeout retry", run_id="ec01"
    )
    assert state["status"] == "completed" and calls == 2
    assert any("(timeout): Execution timed out." in e for e in state["errors"])


def test_success_with_only_module3_bookkeeping_never_reaches_critic(tmp_path: Path) -> None:
    """D8 regression: `sample_sizes` (a list of numbers) is not a metric."""
    cfg = _cfg(tmp_path, max_iterations=2, max_code_retries=2)
    sandbox_calls = 0
    critic_calls = 0

    def bookkeeping_only(job: CodeJob) -> ExecutionResult:
        nonlocal sandbox_calls
        sandbox_calls += 1
        return ExecutionResult(
            job_id=job.job_id, status="success", exit_code=0, duration_s=1.0,
            metrics={
                "sample_sizes": [30, 30, 30], "total_runs": 3, "successful_runs": 3,
                "runs": [], "summary": {}, "comparison_metadata": [], "resource_usage": {},
            },
        )

    def counting_critic(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        nonlocal critic_calls
        critic_calls += 1
        return CriticReport(
            job_id=result.job_id, test="t", verdict="need_more_runs", explanation="x",
            module4_verdict="inconclusive",
        )

    state = OrchestratorWorkflow(
        config=cfg, run_code_fn=bookkeeping_only, critic_fn=counting_critic
    ).run("Bookkeeping only", run_id="nm04")
    assert critic_calls == 0  # never sent to Module 4 review
    assert state["status"] == "max_iterations_reached" and state["final_abstract"] is None
    # Bounded retry: more than one attempt, never more than the limits allow.
    assert 1 < sandbox_calls <= cfg.max_iterations * (cfg.max_code_retries + 1)
    assert any("no numeric metric values" in e for e in state["errors"])


def test_module3_mode_each_need_more_runs_adds_new_seeds(tmp_path: Path) -> None:
    cfg = _cfg(
        tmp_path, sandbox="module3", module3_dir=tmp_path, step_timeout_s=661,
        max_iterations=2, max_code_retries=5,
    )
    jobs: list[CodeJob] = []
    verdicts = iter(["need_more_runs", "need_more_runs", "accept"])

    def sandbox(job: CodeJob) -> ExecutionResult:
        jobs.append(job)
        if len(jobs) == 2:  # a failed run between two reviews
            return ExecutionResult(
                job_id=job.job_id, status="error", stderr="boom", exit_code=1, duration_s=0.1
            )
        return ExecutionResult(
            job_id=job.job_id, status="success", exit_code=0, duration_s=0.1,
            metrics={"accuracy": [0.8] * len(job.seeds or [])},
        )

    def critic(result: ExecutionResult, hyp: Hypothesis) -> CriticReport:
        verdict = next(verdicts)
        return CriticReport(
            job_id=result.job_id, test="t", verdict=verdict, explanation=f"{verdict}: seeds",
        )

    state = OrchestratorWorkflow(config=cfg, run_code_fn=sandbox, critic_fn=critic).run(
        "Seed growth", run_id="seed01"
    )
    assert state["status"] == "completed"
    assert [job.seeds for job in jobs] == [
        [42, 43, 44],
        [42, 43, 44, 45, 46, 47],  # first need_more_runs: 3 new seeds
        [42, 43, 44, 45, 46, 47],  # retry after the failed run: same seeds, none lost
        [42, 43, 44, 45, 46, 47, 48, 49, 50],  # second need_more_runs: 3 more new seeds
    ]
