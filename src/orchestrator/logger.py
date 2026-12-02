"""JSONL structured logger emitting LogEvent records for Module 5."""

from pathlib import Path

from orchestrator.contracts import LogEvent


class RunLogger:
    """Writes one validated LogEvent JSON line per step into logs/run_<id>.jsonl."""

    def __init__(self, run_id: str, log_dir: str | Path = "logs") -> None:
        self.run_id = run_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"run_{run_id}.jsonl"
        self._counter = self._existing_event_count()

    def _existing_event_count(self) -> int:
        if not self.log_path.exists():
            return 0
        with self.log_path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())

    def next_event_id(self) -> str:
        self._counter += 1
        return f"e-{self._counter:04d}"

    def log(
        self,
        *,
        agent: str,
        action: str,
        parent_id: str | None = None,
        input_summary: str = "",
        output_summary: str = "",
        citations: list[str] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        duration_s: float = 0.0,
    ) -> LogEvent:
        """Validate and append a LogEvent to the run's JSONL file."""
        event = LogEvent(
            event_id=self.next_event_id(),
            parent_id=parent_id,
            agent=agent,
            action=action,
            input_summary=input_summary[:500],
            output_summary=output_summary[:500],
            citations=citations or [],
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=round(cost_usd, 6),
            duration_s=round(duration_s, 4),
        )
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")
        return event

    def read_events(self) -> list[LogEvent]:
        """Load and validate all logged events for this run."""
        if not self.log_path.exists():
            return []
        events: list[LogEvent] = []
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    events.append(LogEvent.model_validate_json(stripped))
        return events


def log_event(
    run_id: str,
    *,
    agent: str,
    action: str,
    log_dir: str | Path = "logs",
    **kwargs: object,
) -> LogEvent:
    """Convenience helper matching Module 5's shared logging signature."""
    logger = RunLogger(run_id=run_id, log_dir=log_dir)
    return logger.log(agent=agent, action=action, **kwargs)  # type: ignore[arg-type]
