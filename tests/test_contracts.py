"""Unit tests for Section 4 shared Pydantic contracts and .env config."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from orchestrator.config import load_config
from orchestrator.contracts import (
    CodeJob,
    CriticEntryResult,
    CriticReport,
    ExecutionResult,
    Hypothesis,
    LogEvent,
    ResourceUsage,
    RetrievedChunk,
)


def test_retrieved_chunk_validation() -> None:
    chunk = RetrievedChunk(
        chunk_id="arxiv:2610.01234#c7",
        paper_id="arxiv:2610.01234",
        title="Sample Paper",
        source="arxiv",
        peer_reviewed=False,
        published="2026-10-02",
        text="Chunk content",
        score=0.83,
        url="https://arxiv.org/abs/2610.01234",
    )
    assert chunk.source == "arxiv"

    with pytest.raises(ValidationError):
        RetrievedChunk(
            chunk_id="c1",
            paper_id="p1",
            title="Bad Score",
            source="pubmed",
            peer_reviewed=True,
            published="2026-10-02",
            text="Text",
            score=1.5,
            url="https://example.com",
        )


def test_hypothesis_and_code_job_contracts() -> None:
    hyp = Hypothesis(
        hypothesis_id="h-001",
        statement="Method A improves accuracy over Method B.",
        rationale="Based on [arxiv:2610.01234#c7].",
        supporting_chunks=["arxiv:2610.01234#c7"],
        experiment_plan="Compare A and B over 10 seeds.",
    )
    job = CodeJob(
        job_id="j-001",
        hypothesis_id=hyp.hypothesis_id,
        code="print('ok')",
        timeout_s=60,
        requirements=["numpy"],
    )
    assert job.hypothesis_id == "h-001"


def test_execution_result_and_critic_report_validation() -> None:
    result = ExecutionResult(
        job_id="j-001",
        status="success",
        stdout="done",
        stderr="",
        exit_code=0,
        duration_s=1.5,
        attempts=2,
        metrics={"group_a": [0.8, 0.82], "group_b": [0.75, 0.76]},
        artifacts=["outputs/j-001/plot.png"],
    )
    assert result.attempts == 2

    report = CriticReport(
        job_id="j-001",
        test="welch_t_test",
        p_value=0.012,
        ci_95=(0.004, 0.031),
        effect_size=0.9,
        verdict="accept",
        explanation="Significant difference.",
    )
    assert report.verdict == "accept"

    with pytest.raises(ValidationError):
        CriticReport(
            job_id="j-001",
            test="welch_t_test",
            p_value=0.01,
            ci_95=(0.5, 0.1),
            effect_size=0.4,
            verdict="accept",
            explanation="Invalid CI order",
        )


def test_critic_report_optional_fields_are_backward_compatible() -> None:
    """Old-style construction still works; the new fields have safe defaults."""
    report = CriticReport(
        job_id="j-001",
        test="welch_t_test",
        verdict="need_more_runs",
        explanation="Not enough seeds.",
    )
    assert (report.p_value_operator, report.primary_target, report.results) == ("=", None, [])

    with_entry = CriticReport(
        job_id="j-002",
        test="z",
        p_value=0.001,
        p_value_operator="<",
        verdict="need_more_runs",
        explanation="Reported only as a bound.",
        primary_target="comparison:z_only",
        results=[
            CriticEntryResult(
                target="comparison:z_only",
                kind="comparison",
                p_value=0.001,
                p_value_operator="<",
                ci_level=0.9,
            )
        ],
    )
    assert with_entry.results[0].ci_level == 0.9

    with pytest.raises(ValidationError):
        CriticReport(
            job_id="j-003",
            test="z",
            p_value=0.04,
            p_value_operator="~",
            verdict="accept",
            explanation="Unknown operator.",
        )


def test_log_event_and_env_config(tmp_path: pytest.TempPathFactory) -> None:
    event = LogEvent(
        event_id="e-0001",
        parent_id=None,
        agent="literature_reviewer",
        action="retrieve",
        tokens_in=10,
        tokens_out=20,
        cost_usd=0.0,
        duration_s=0.1,
    )
    assert event.timestamp.endswith("Z")

    env_file = tmp_path / ".env"  # type: ignore[operator]
    env_file.write_text("LLM_PROVIDER=mock\nMAX_ITERATIONS=7\n", encoding="utf-8")
    cfg = load_config(env_file)
    assert cfg.llm_provider == "mock"
    assert cfg.max_iterations == 7


# --- Module 3 real output (j-005, 2026-12-15) and the three-verdict CriticReport ---

_J005 = Path(__file__).resolve().parent / "fixtures" / "module3" / "j005_rev2_execution_result.json"


def _j005() -> dict:
    return json.loads(_J005.read_text(encoding="utf-8"))


def test_real_module3_j005_validates_and_round_trips_exactly() -> None:
    raw = _j005()
    result = ExecutionResult.model_validate(raw)
    assert result.status == "success"
    assert result.duration_s == 22.033
    assert result.paper_id == "j-005" and result.hypothesis_id == "h-005"
    assert result.total_reward == 0.0
    assert result.resource_usage is not None
    assert result.resource_usage.peak_memory_bytes == 123312537
    assert result.resource_usage.peak_cpu_percent == 68.97
    assert result.resource_usage.resource_monitoring_available is True
    assert len(result.history) == 3
    assert result.metrics["total_runs"] == 3
    assert len(result.metrics["runs"]) == 3
    assert result.model_dump(mode="json", exclude_unset=True) == raw


def test_unknown_module3_fields_are_kept_not_dropped() -> None:
    raw = _j005()
    raw["future_field"] = {"x": 1}
    raw["resource_usage"]["gpu_memory_bytes"] = 5
    dumped = ExecutionResult.model_validate(raw).model_dump(mode="json", exclude_unset=True)
    assert dumped["future_field"] == {"x": 1}
    assert dumped["resource_usage"]["gpu_memory_bytes"] == 5
    assert dumped == raw


def test_partial_status_is_accepted_and_unknown_status_rejected() -> None:
    assert ExecutionResult(job_id="j", status="partial", exit_code=0, duration_s=1).status == (
        "partial"
    )
    with pytest.raises(ValidationError):
        ExecutionResult(job_id="j", status="unknown", exit_code=0, duration_s=1)


def test_defaults_are_not_marked_as_given() -> None:
    result = ExecutionResult(job_id="j", status="success", exit_code=0, duration_s=1)
    dumped = result.model_dump(exclude_unset=True)
    assert "history" not in dumped and "paper_id" not in dumped
    assert "resource_usage" not in dumped
    assert result.history == [] and result.resource_usage is None


@pytest.mark.parametrize(
    "usage",
    [
        {"peak_memory_bytes": True},
        {"peak_memory_bytes": -1},
        {"peak_memory_bytes": 1.5},
        {"peak_memory_bytes": "100"},
        {"peak_cpu_percent": -0.1},
        {"peak_cpu_percent": False},
        {"peak_cpu_percent": "50"},
        {"resource_monitoring_available": "yes"},
        {"resource_monitoring_available": 1},
    ],
)
def test_resource_usage_rejects_wrong_types_and_negatives(usage: dict) -> None:
    with pytest.raises(ValidationError):
        ResourceUsage.model_validate(usage)


def test_resource_usage_cpu_is_not_capped_at_100() -> None:
    usage = ResourceUsage.model_validate({"peak_cpu_percent": 250.0, "peak_memory_bytes": 0})
    assert usage.peak_cpu_percent == 250.0


def test_code_job_paper_id_is_optional_and_not_empty() -> None:
    job = CodeJob(job_id="j-1", hypothesis_id="h-1", code="print(1)")
    assert job.paper_id is None
    with_paper = CodeJob(job_id="j", hypothesis_id="h", code="x", paper_id="arxiv:1")
    assert with_paper.paper_id == "arxiv:1"
    with pytest.raises(ValidationError):
        CodeJob(job_id="j", hypothesis_id="h", code="x", paper_id="")


def test_critic_report_keeps_routing_and_module4_verdicts_apart() -> None:
    report = CriticReport(
        job_id="j-005",
        test="metric_check:accuracy",
        verdict="need_more_runs",
        explanation="x",
        module4_verdict="inconclusive",
        module4_outcome="reviewed",
    )
    assert report.verdict == "need_more_runs"
    assert report.reporting_verdict == "inconclusive"

    plain = CriticReport(job_id="j", test="t", verdict="accept", explanation="x")
    assert plain.module4_verdict is None and plain.reporting_verdict == "accept"

    failed = CriticReport(job_id="j", test="t", verdict="review_failed", explanation="x")
    assert failed.verdict == "review_failed"
    with pytest.raises(ValidationError):
        CriticReport(job_id="j", test="t", verdict="inconclusive", explanation="x")


def test_exit_code_none_is_kept_but_still_required() -> None:
    result = ExecutionResult(job_id="j", status="timeout", exit_code=None, duration_s=1)
    assert result.exit_code is None
    assert result.model_dump(exclude_unset=True)["exit_code"] is None
    with pytest.raises(ValidationError):
        ExecutionResult.model_validate({"job_id": "j", "status": "error", "duration_s": 1})


def test_code_job_job_type_and_seeds() -> None:
    job = CodeJob(job_id="j", hypothesis_id="h", code="x", job_type="ml_experiment", seeds=[42, 43])
    assert (job.job_type, job.seeds) == ("ml_experiment", [42, 43])
    plain = CodeJob(job_id="j", hypothesis_id="h", code="x")
    assert (plain.job_type, plain.seeds) == (None, None)
    for bad in ([], [1, 1], [True, 2], ["1"]):
        with pytest.raises(ValidationError):
            CodeJob(job_id="j", hypothesis_id="h", code="x", seeds=bad)
