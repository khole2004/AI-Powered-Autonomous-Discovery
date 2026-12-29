import json
from pathlib import Path

import run_job


def test_run_job_writes_cost_tracking_fields(monkeypatch):
    project_dir = Path(__file__).resolve().parents[1]

    test_input = project_dir / "inputs" / "cost_test_job.json"

    output_dir = project_dir / "outputs"
    log_dir = project_dir / "logs"

    output_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    test_output = output_dir / "cost_test_execution_result.json"
    test_log = log_dir / "cost_test_execution_logs.jsonl"

    # Start with a fresh test log, without touching the main log.
    if test_log.exists():
        test_log.unlink()

    monkeypatch.setattr(run_job, "INPUT_FILE", test_input)
    monkeypatch.setattr(run_job, "OUTPUT_FILE", test_output)
    monkeypatch.setattr(run_job, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(run_job, "LOG_DIR", log_dir)
    monkeypatch.setattr(run_job, "LOG_FILE", test_log)

    run_job.execute_job()

    assert test_output.exists()
    assert test_log.exists()

    events = [
        json.loads(line)
        for line in test_log.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(events) >= 1

    for event in events:
        assert event["paper_id"] == "cost-test-001"
        assert event["cost"] == 0.0
        assert event["cost_status"] == "not_calculated"
        assert event["llm_usage"]["input_tokens"] == 0
        assert event["llm_usage"]["output_tokens"] == 0
        assert event["llm_usage"]["total_tokens"] == 0