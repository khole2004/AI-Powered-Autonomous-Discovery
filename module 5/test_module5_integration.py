import json
from pathlib import Path

import pytest

from synthesis import generate_synthesis
from evaluation import evaluate_research


VERDICTS = [
    "issues_found",
    "concerns",
    "no_issues_detected",
    "incomplete",
    "inconclusive",
]


def make_handoff(verdict="inconclusive", status="success"):
    critic_report = None

    if verdict is not None:
        critic_report = {
            "verdict": verdict,
            "explanation": "Test explanation",
            "summary": {"entries": 0},
            "entries": []
        }

    return {
        "schema_version": "module5-handoff-v1",
        "job_id": "j-005",
        "paper_id": "j-005",
        "extracted_content": {
            "available": False,
            "text": None,
            "pages": [],
            "images": [],
            "tables": []
        },
        "execution_result": {
            "status": status,
            "exit_code": 0 if status == "success" else 1,
            "duration_s": 2.5,
            "attempts": 1,
            "stderr": None,
            "artifacts": []
        },
        "raw_metrics": {},
        "critic_report": critic_report
    }


@pytest.mark.parametrize("verdict", VERDICTS)
def test_all_five_verdicts_are_preserved(verdict):
    handoff = make_handoff(verdict)

    synthesis = generate_synthesis(handoff)
    evaluation = evaluate_research(synthesis)

    assert evaluation["verdict"] == verdict
    assert evaluation["job_id"] == "j-005"
    assert evaluation["paper_id"] == "j-005"


def test_null_critic_report():
    handoff = make_handoff(None)

    synthesis = generate_synthesis(handoff)
    evaluation = evaluate_research(synthesis)

    assert evaluation["verdict"] is None
    assert evaluation["evaluation_status"] == "No review run"


@pytest.mark.parametrize("status", ["failed", "timeout"])
def test_failed_or_timed_out_execution(status):
    handoff = make_handoff("inconclusive", status)

    synthesis = generate_synthesis(handoff)
    evaluation = evaluate_research(synthesis)

    assert synthesis["execution_summary"]["status"] == status
    assert evaluation["verdict"] == "inconclusive"


def test_actual_j005_handoff_integration():
    """
    Validate the actual j-005 handoff through synthesis
    and evaluation, including runs, resources and critic verdict.
    """

    handoff_path = (
        Path(__file__).parent / "module5_handoff_v1.json"
    )

    with open(handoff_path, "r", encoding="utf-8") as file:
        handoff = json.load(file)

    synthesis = generate_synthesis(handoff)
    evaluation = evaluate_research(synthesis)

    # Verify actual execution identity and status
    assert synthesis["job_id"] == "j-005"
    assert synthesis["paper_id"] == "j-005"
    assert synthesis["execution_summary"]["status"] == "success"
    assert synthesis["execution_summary"]["attempts"] == 3
    assert synthesis["execution_summary"]["duration_s"] == 22.033

    # Verify the three actual experiment runs
    runs = synthesis["metrics_summary"]["runs"]

    assert len(runs) == 3
    assert [run["seed"] for run in runs] == [42, 43, 44]

    # Verify resource usage preservation
    resources = synthesis["execution_summary"]["resource_usage"]

    assert resources["peak_memory_bytes"] == 123312537
    assert resources["peak_cpu_percent"] == 68.97
    assert resources["resource_monitoring_available"] is True

    # Verify the original Module 4 verdict is preserved
    assert synthesis["evaluation_summary"]["verdict"] == "inconclusive"
    assert evaluation["verdict"] == "inconclusive"

    # Verify all four critic entries
    entries = synthesis["evaluation_summary"]["entries"]

    assert len(entries) == 4

    # Statistical values must remain unavailable
    for entry in entries:
        assert entry["p_value"] is None
        assert entry["confidence_interval"] is None
        assert entry["effect_size"] is None

        assert entry["verdict"] == "inconclusive"
