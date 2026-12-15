import json

from src.log_event import create_log_event, save_log_event


def test_log_event_records_llm_usage(tmp_path):
    event = create_log_event(
        paper_id="cost-test-001",
        execution_status="success",
        execution_time=2.5,
        llm_input_tokens=100,
        llm_output_tokens=50
    )

    assert event["llm_usage"]["input_tokens"] == 100
    assert event["llm_usage"]["output_tokens"] == 50
    assert event["llm_usage"]["total_tokens"] == 150
    assert event["cost"] == 0.0
    assert event["cost_status"] == "not_calculated"

    log_file = tmp_path / "test_logs.jsonl"
    save_log_event(event, log_file)

    saved_event = json.loads(
        log_file.read_text(encoding="utf-8").strip()
    )

    assert saved_event["llm_usage"]["total_tokens"] == 150


def test_log_event_defaults_to_zero_tokens():
    event = create_log_event(
        paper_id="cost-test-002",
        execution_status="success"
    )

    assert event["llm_usage"]["input_tokens"] == 0
    assert event["llm_usage"]["output_tokens"] == 0
    assert event["llm_usage"]["total_tokens"] == 0