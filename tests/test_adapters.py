"""Unit tests for Module 4 Critic adapter and fallback statistical critic."""

from orchestrator.adapters import default_mock_critic, map_module4_report_to_critic_report
from orchestrator.contracts import ExecutionResult, Hypothesis


def test_map_module4_report_variants() -> None:
    sample_m4_accept = {
        "outcome": "reviewed",
        "verdict": "no_issues_detected",
        "message": "Checks passed.",
        "critic_report": {
            "entries": [
                {
                    "test_name": "welch_t",
                    "p_value": {"recomputed": 0.008},
                    "confidence_interval": {"low": 0.01, "high": 0.05},
                    "effect_size": {"value": 0.85},
                    "explanation": "No issues detected.",
                }
            ]
        },
    }
    report = map_module4_report_to_critic_report(sample_m4_accept, job_id="j-001")
    assert report.verdict == "accept"
    assert report.p_value == 0.008
    assert report.ci_95 == (0.01, 0.05)
    assert report.effect_size == 0.85

    m4_reject = {
        "outcome": "reviewed",
        "verdict": "issues_found",
        "message": "Reported p mismatch.",
        "critic_report": {"entries": []},
    }
    assert map_module4_report_to_critic_report(m4_reject, job_id="j-002").verdict == "reject"

    m4_more = {
        "outcome": "reviewed",
        "verdict": "inconclusive",
        "message": "Need more checks.",
        "critic_report": {"entries": []},
    }
    assert map_module4_report_to_critic_report(m4_more, job_id="j-003").verdict == "need_more_runs"


def test_fallback_critic_verdicts() -> None:
    hyp = Hypothesis(
        hypothesis_id="h-001",
        statement="A beats B",
        rationale="Based on [c1].",
        supporting_chunks=["c1"],
        experiment_plan="Run 8 seeds.",
    )
    small_sample = ExecutionResult(
        job_id="j-small",
        status="success",
        exit_code=0,
        duration_s=0.5,
        metrics={"group_a": [0.8, 0.81], "group_b": [0.7, 0.71]},
    )
    assert default_mock_critic(small_sample, hyp).verdict == "need_more_runs"

    no_effect = ExecutionResult(
        job_id="j-flat",
        status="success",
        exit_code=0,
        duration_s=0.5,
        metrics={
            "group_a": [0.80, 0.81, 0.79, 0.80, 0.82, 0.79],
            "group_b": [0.80, 0.81, 0.79, 0.80, 0.82, 0.79],
        },
    )
    assert default_mock_critic(no_effect, hyp).verdict == "reject"
