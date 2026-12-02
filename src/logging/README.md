# Shared Logging Package

The canonical `LogEvent` schema and `RunLogger` helper live in:
- `src/orchestrator/contracts.py` (`LogEvent`)
- `src/orchestrator/logger.py` (`RunLogger`, `log_event`)

> Note: This directory intentionally omits `__init__.py` so `src/` on `PYTHONPATH` never shadows Python's built-in `logging` module.
