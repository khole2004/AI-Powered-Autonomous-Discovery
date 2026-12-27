"""Unit tests for the Module 4 Critic adapter and the fallback statistical critic.

The Module 4 tests use real CriticAgent output captured from the Module4 branch
(see tests/fixtures/module4/README.md), not hand-written guesses of its format.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters import default_mock_critic, map_module4_report_to_critic_report
from orchestrator.contracts import CriticReport, ExecutionResult, Hypothesis

MODULE4_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "module4"


def _module4(name: str) -> dict[str, Any]:
    return json.loads((MODULE4_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _only_entries(agent_output: dict[str, Any], kind: str) -> dict[str, Any]:
    """Copy of a real Module 4 result keeping only one entry kind (verdicts unchanged)."""
    trimmed = copy.deepcopy(agent_output)
    report = trimmed["critic_report"]
    report["entries"] = [e for e in report["entries"] if e["kind"] == kind]
    return trimmed


def _result(report: CriticReport, target: str):
    return next(r for r in report.results if r.target == target)


# --- confidence interval: Module 4's real `lower` / `upper` / `level` keys --------------


def test_ci_95_read_from_lower_upper_keys() -> None:
    """A metric-only report: the 95% interval reaches ci_95 (was always None before)."""
    output = _only_entries(_module4("module4_completed_clean"), "metric")
    report = map_module4_report_to_critic_report(output, job_id="j-ci")

    assert report.primary_target == "metric:accuracy"
    assert report.ci_95 == (0.87, 0.95)
    assert report.test == "metric_check:accuracy"
    assert report.p_value is None
    assert report.verdict == "accept"


def test_non_95_interval_level_is_preserved_not_relabelled() -> None:
    """A 90% interval must not be stored as ci_95; its level is kept in results."""
    output = _only_entries(_module4("module4_operators_and_levels"), "metric")
    output["critic_report"]["verdict"] = output["verdict"] = "no_issues_detected"
    report = map_module4_report_to_critic_report(output, job_id="j-90")

    assert report.ci_95 is None
    auc = _result(report, "metric:auc")
    assert (auc.ci_lower, auc.ci_upper, auc.ci_level) == (0.84, 0.92, 0.9)
    assert auc.ci_estimate == 0.88
    assert "level 0.9, not 0.95" in report.explanation


def test_interval_without_level_or_with_reversed_bounds_is_not_used() -> None:
    output = _only_entries(_module4("module4_completed_clean"), "metric")
    ci = output["critic_report"]["entries"][0]["confidence_interval"]

    ci["level"] = None
    no_level = map_module4_report_to_critic_report(output, job_id="j-nolevel")
    assert no_level.ci_95 is None
    assert "no reported level" in no_level.explanation

    ci["level"], ci["lower"], ci["upper"] = 0.95, 0.95, 0.87
    reversed_bounds = map_module4_report_to_critic_report(output, job_id="j-rev")
    assert reversed_bounds.ci_95 is None
    assert "reversed" in reversed_bounds.explanation


def test_every_metric_interval_is_kept_in_results() -> None:
    report = map_module4_report_to_critic_report(
        _module4("module4_example_multi_comparison"), job_id="j-all"
    )
    accuracy = _result(report, "metric:accuracy")
    f1 = _result(report, "metric:f1_score")
    assert (accuracy.ci_lower, accuracy.ci_upper, accuracy.ci_level) == (0.87, 0.95, 0.95)
    assert (f1.ci_lower, f1.ci_upper, f1.verdict) == (0.8, 0.94, "issues_found")


# --- multiple comparison entries ------------------------------------------------------------


def test_multiple_comparisons_primary_is_the_one_explaining_the_verdict() -> None:
    """Module 4 example: 2 metrics + 3 comparisons; model_b_vs_baseline failed its check."""
    report = map_module4_report_to_critic_report(
        _module4("module4_example_multi_comparison"), job_id="j-multi"
    )

    assert report.verdict == "reject"
    assert report.primary_target == "comparison:model_b_vs_baseline"
    assert report.test == "two_sample_t"
    assert report.p_value == 0.237568  # Module 4's recomputation, not the reported 0.03
    assert report.p_value_operator == "="
    assert report.effect_size == 0.3795
    assert report.ci_95 is None  # Module 4 never attaches an interval to a comparison
    assert [r.target for r in report.results] == [
        "metric:accuracy",
        "metric:f1_score",
        "comparison:model_a_vs_baseline",
        "comparison:model_b_vs_baseline",
        "comparison:ablation_chi2",
    ]
    model_b = _result(report, "comparison:model_b_vs_baseline")
    assert (model_b.reported_p_value, model_b.p_value_source) == (0.03, "recomputed")
    assert "Primary result: comparison:model_b_vs_baseline" in report.explanation
    assert "5 result(s) reviewed, 3 comparison(s)" in report.explanation


def test_clean_report_prefers_the_comparison_over_the_metric() -> None:
    report = map_module4_report_to_critic_report(
        _module4("module4_completed_clean"), job_id="j-clean"
    )
    assert report.verdict == "accept"
    assert report.primary_target == "comparison:model_vs_baseline"
    assert report.test == "two_sample_t"
    assert report.p_value == 0.013704
    assert report.effect_size == 0.4419
    assert len(report.results) == 2


def test_primary_falls_back_to_first_comparison_when_none_matches_verdict() -> None:
    """Overall verdict 'incomplete' matches no single entry."""
    report = map_module4_report_to_critic_report(
        _module4("module4_operators_and_levels"), job_id="j-incomplete"
    )
    assert report.verdict == "need_more_runs"
    assert report.primary_target == "comparison:z_reported_only"


# --- p-value operators ------------------------------------------------------------------


def test_reported_p_value_operators_are_preserved() -> None:
    report = map_module4_report_to_critic_report(
        _module4("module4_operators_and_levels"), job_id="j-ops"
    )
    assert (report.p_value, report.p_value_operator) == (0.001, "<")

    below = _result(report, "comparison:z_reported_only")
    above = _result(report, "comparison:ns_reported_only")
    exact = _result(report, "comparison:consistent_t")
    assert (below.p_value, below.p_value_operator, below.p_value_source) == (0.001, "<", "reported")
    assert (above.p_value, above.p_value_operator, above.p_value_source) == (0.5, ">", "reported")
    assert (exact.p_value, exact.p_value_operator, exact.p_value_source) == (
        0.002388,
        "=",
        "recomputed",
    )


def test_recomputed_p_value_is_exact_but_reported_operator_is_kept() -> None:
    """'p < 0.001' recomputed by Module 4 as 9.7e-05: exact value, original claim kept."""
    report = map_module4_report_to_critic_report(
        _module4("module4_example_multi_comparison"), job_id="j-chi2"
    )
    chi2 = _result(report, "comparison:ablation_chi2")
    assert (chi2.p_value, chi2.p_value_operator) == (9.7e-05, "=")
    assert (chi2.reported_p_value, chi2.reported_p_value_operator) == (0.001, "<")


def test_out_of_range_primary_p_value_is_not_copied_to_top_level() -> None:
    output = _module4("module4_operators_and_levels")
    entry = output["critic_report"]["entries"][1]
    assert entry["target"] == "comparison:z_reported_only"
    entry["p_value"]["reported"] = 1.7
    report = map_module4_report_to_critic_report(output, job_id="j-range")
    assert report.p_value is None
    assert _result(report, "comparison:z_reported_only").p_value == 1.7


# --- real Module 3 job and non-reviewed outcomes ----------------------------------------


def test_real_module3_job_reviewed_by_module4() -> None:
    """Module 3 job j-005 through Module 4: metric entries only, no test, no interval."""
    report = map_module4_report_to_critic_report(_module4("module4_module3_j005"), job_id="j-005")
    assert report.verdict == "need_more_runs"
    assert report.primary_target == "metric:accuracy"
    assert (report.p_value, report.ci_95, report.effect_size) == (None, None, None)
    assert [r.target for r in report.results] == [
        "metric:accuracy",
        "metric:f1_score",
        "metric:precision",
        "metric:recall",
    ]


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [("module4_failed_run", "need_more_runs"), ("module4_invalid_input", "reject")],
)
def test_not_reviewed_outcomes_keep_current_mapping(fixture: str, expected: str) -> None:
    """Current behaviour, unchanged here (invalid_input -> reject is an open team question)."""
    output = _module4(fixture)
    report = map_module4_report_to_critic_report(output, job_id="j-x")
    assert report.verdict == expected
    assert report.explanation == output["message"]
    assert report.results == []


def test_mapper_does_not_modify_module4_output() -> None:
    output = _module4("module4_example_multi_comparison")
    before = copy.deepcopy(output)
    map_module4_report_to_critic_report(output, job_id="j-ro")
    assert output == before


def test_reviewed_output_without_entries() -> None:
    output = _module4("module4_completed_clean")
    output["critic_report"]["entries"] = []
    report = map_module4_report_to_critic_report(output, job_id="j-empty")
    assert (report.test, report.verdict, report.primary_target) == (
        "module4_critic",
        "accept",
        None,
    )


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
