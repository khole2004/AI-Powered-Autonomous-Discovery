import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def create_log_event(
    paper_id,
    execution_status,
    attempt=1,
    execution_time=0.0,
    reward=0.0,
    cost=0.0,
    details=None,
    event_type="execution",
    llm_input_tokens=0,
    llm_output_tokens=0,
    cost_status="not_calculated"
):
    """Create a structured execution log event."""

    llm_total_tokens = (
        llm_input_tokens + llm_output_tokens
    )

    event = {
        "event_id": str(uuid.uuid4()),
        "paper_id": paper_id,
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "execution_status": execution_status,
        "attempt": attempt,
        "execution_time": execution_time,
        "reward": reward,
        "cost": cost,
        "cost_status": cost_status,
        "llm_usage": {
            "input_tokens": llm_input_tokens,
            "output_tokens": llm_output_tokens,
            "total_tokens": llm_total_tokens
        },
        "details": details or {}
    }

    return event


def save_log_event(event, log_file="execution_logs.jsonl"):
    """Append an event to a JSON Lines file."""

    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")

    return True