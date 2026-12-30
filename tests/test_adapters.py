"""Unit tests for the Module 4 Critic adapter and the fallback statistical critic.

The Module 4 tests use real CriticAgent output captured from the Module4 branch
(see tests/fixtures/module4/README.md), not hand-written guesses of its format.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters import (
    code_job_to_module3_input,
    default_mock_critic,
    default_mock_synthesize,
    execution_result_from_module3,
    execution_result_to_module3_dict,
    make_module4_critic_fn,
    map_module4_report_to_critic_report,
    metric_values,
)
from orchestrator.contracts import CodeJob, CriticReport, ExecutionResult, Hypothesis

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
    [("module4_failed_run", "need_more_runs"), ("module4_invalid_input", "review_failed")],
)
def test_not_reviewed_outcomes_mapping(fixture: str, expected: str) -> None:
    """experiment_failed -> need_more_runs (bounded retry); invalid_input -> review_failed.

    Decision D3 (2026-12-30): a review that could not be done is not a rejection of the
    hypothesis, so invalid_input / internal_error no longer map to "reject".
    """
    output = _module4(fixture)
    report = map_module4_report_to_critic_report(output, job_id="j-x")
    assert report.verdict == expected
    assert report.explanation == output["message"]
    assert report.results == []
    assert report.module4_outcome == output["outcome"]
    assert report.module4_verdict is None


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


# --- Module 3 -> Module 4 integration (real j-005, 2026-12-15 revision) ---

MODULE3_J005 = (
    Path(__file__).resolve().parent / "fixtures" / "module3" / "j005_rev2_execution_result.json"
)


def _j005_raw() -> dict[str, Any]:
    return json.loads(MODULE3_J005.read_text(encoding="utf-8"))


def _hyp() -> Hypothesis:
    return Hypothesis(
        hypothesis_id="h-005",
        statement="Model accuracy is stable across seeds.",
        rationale="Seeds should not change results much.",
        supporting_chunks=["c1"],
        experiment_plan="Train with three seeds.",
    )


def test_metric_values_reads_lists_and_skips_module3_structures() -> None:
    result = execution_result_from_module3(MODULE3_J005)
    assert metric_values(result, "accuracy") == [0.9, 0.9666666666666667, 0.9666666666666667]
    assert metric_values(result, "summary") == []
    assert metric_values(result, "runs") == []
    assert metric_values(result, "total_runs") == []
    assert metric_values(result, "missing") == []
    odd = ExecutionResult(
        job_id="j", status="success", exit_code=0, duration_s=1,
        metrics={"a": [1, True], "b": [1.0, float("nan")], "c": [1, 2.5]},
    )
    assert metric_values(odd, "a") == [] and metric_values(odd, "b") == []
    assert metric_values(odd, "c") == [1.0, 2.5]


def test_execution_result_module3_round_trip_from_path_and_dict() -> None:
    raw = _j005_raw()
    from_path = execution_result_from_module3(MODULE3_J005)
    from_str = execution_result_from_module3(str(MODULE3_J005))
    from_dict = execution_result_from_module3(raw)
    for result in (from_path, from_str, from_dict):
        assert execution_result_to_module3_dict(result) == raw


def test_to_module3_dict_adds_no_defaults() -> None:
    result = ExecutionResult(job_id="j", status="success", exit_code=0, duration_s=1.0)
    assert execution_result_to_module3_dict(result) == {
        "job_id": "j", "status": "success", "exit_code": 0, "duration_s": 1.0,
    }


def test_code_job_to_module3_input_omits_unknown_paper_id() -> None:
    job = CodeJob(job_id="j-001-1", hypothesis_id="h-001", code="print(1)")
    payload = code_job_to_module3_input(job)
    assert "paper_id" not in payload
    assert payload["job_id"] == "j-001-1" and payload["hypothesis_id"] == "h-001"
    with_paper = code_job_to_module3_input(job.model_copy(update={"paper_id": "pubmed:1"}))
    assert with_paper["paper_id"] == "pubmed:1"


def test_real_j005_rev2_keeps_module4_inconclusive_beside_routing_verdict() -> None:
    output = _module4("module4_module3_j005_rev2")
    assert (output["outcome"], output["verdict"]) == ("reviewed", "inconclusive")
    report = map_module4_report_to_critic_report(output, job_id="j-005")
    assert report.verdict == "need_more_runs"
    assert report.module4_verdict == "inconclusive"
    assert report.module4_outcome == "reviewed"
    assert report.reporting_verdict == "inconclusive"
    assert report.primary_target == "metric:accuracy"
    assert [r.verdict for r in report.results] == ["inconclusive"] * 4
    assert (report.p_value, report.ci_95, report.effect_size) == (None, None, None)


def test_incomplete_keeps_need_more_runs_routing() -> None:
    report = map_module4_report_to_critic_report(
        _module4("module4_operators_and_levels"), job_id="j-inc"
    )
    assert (report.verdict, report.module4_verdict) == ("need_more_runs", "incomplete")


def test_internal_error_is_review_failed_not_reject() -> None:
    output = copy.deepcopy(_module4("module4_invalid_input"))
    output["outcome"] = "internal_error"
    output["message"] = "Module 4 crashed while checking."
    report = map_module4_report_to_critic_report(output, job_id="j-x")
    assert report.verdict == "review_failed"
    assert report.module4_outcome == "internal_error"
    assert report.explanation == "Module 4 crashed while checking."


def test_unrecognised_module4_verdict_is_kept_and_noted() -> None:
    output = copy.deepcopy(_module4("module4_completed_clean"))
    output["verdict"] = "brand_new_verdict"
    report = map_module4_report_to_critic_report(output, job_id="j-new")
    assert report.verdict == "need_more_runs"
    assert report.module4_verdict == "brand_new_verdict"
    assert "Unrecognised Module 4 verdict 'brand_new_verdict'" in report.explanation


def test_module4_critic_fn_sends_original_module3_structure() -> None:
    received: list[dict[str, Any]] = []
    m4_output = _module4("module4_module3_j005_rev2")

    def fake_review(data: dict[str, Any]) -> dict[str, Any]:
        received.append(copy.deepcopy(data))
        return m4_output

    critic = make_module4_critic_fn(fake_review)
    report = critic(execution_result_from_module3(MODULE3_J005), _hyp())
    assert received == [_j005_raw()]
    assert report.job_id == "j-005"
    assert (report.verdict, report.module4_verdict) == ("need_more_runs", "inconclusive")


def test_module4_critic_fn_turns_crash_or_bad_output_into_review_failed() -> None:
    result = execution_result_from_module3(MODULE3_J005)

    def boom(_data: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("disk full")

    crashed = make_module4_critic_fn(boom)(result, _hyp())
    assert crashed.verdict == "review_failed"
    assert crashed.module4_outcome == "internal_error"
    assert "RuntimeError: disk full" in crashed.explanation

    bad = make_module4_critic_fn(lambda _d: None)(result, _hyp())  # type: ignore[arg-type,return-value]
    assert bad.verdict == "review_failed"
    assert "NoneType" in bad.explanation


def test_mock_critic_does_not_crash_on_module3_output() -> None:
    report = default_mock_critic(execution_result_from_module3(MODULE3_J005), _hyp())
    assert report.verdict == "need_more_runs"
    assert report.test == "sample_size_check"


def test_synthesis_payload_has_three_verdicts_and_deprecated_alias() -> None:
    critic = map_module4_report_to_critic_report(
        _module4("module4_module3_j005_rev2"), job_id="j-005"
    )
    result = execution_result_from_module3(MODULE3_J005)
    payload = default_mock_synthesize(_hyp(), result, critic, ["c1"])
    assert payload["routing_verdict"] == "need_more_runs"
    assert payload["verdict"] == payload["routing_verdict"]
    assert payload["module4_verdict"] == "inconclusive"
    assert payload["reporting_verdict"] == "inconclusive"
    assert payload["paper_id"] == "j-005"
    assert "verdict=inconclusive" in payload["abstract_text"]
