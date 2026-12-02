"""Disk checkpoint manager enabling pause and resume of discovery runs."""

import json
from pathlib import Path
from typing import Any

from orchestrator.state import PipelineState


class CheckpointManager:
    """Persists PipelineState snapshots to .checkpoints/<run_id>.json."""

    def __init__(self, checkpoint_dir: str | Path = ".checkpoints") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, run_id: str) -> Path:
        return self.checkpoint_dir / f"{run_id}.json"

    def save(self, state: PipelineState) -> Path:
        """Atomically persist the latest state snapshot for the run."""
        run_id = state.get("run_id")
        if not run_id:
            raise ValueError("Cannot save checkpoint without 'run_id' in state.")
        target = self.path_for(run_id)
        tmp_path = target.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")
        tmp_path.replace(target)
        return target

    def load(self, run_id: str) -> PipelineState:
        """Load a previously saved PipelineState snapshot."""
        target = self.path_for(run_id)
        if not target.exists():
            raise FileNotFoundError(f"No checkpoint found for run_id='{run_id}' at {target}")
        data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
        return PipelineState(**data)

    def exists(self, run_id: str) -> bool:
        return self.path_for(run_id).exists()
