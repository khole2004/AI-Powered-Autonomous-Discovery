"""Unit tests for Section 4 shared Pydantic contracts and .env config."""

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
