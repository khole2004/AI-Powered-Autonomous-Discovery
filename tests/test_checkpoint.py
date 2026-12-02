"""Unit tests for disk checkpointing and resuming interrupted pipeline runs."""

from pathlib import Path

from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import Hypothesis, RetrievedChunk
from orchestrator.state import create_initial_state
from orchestrator.workflow import OrchestratorWorkflow


def test_checkpoint_save_and_resume_skips_completed_nodes(tmp_path: Path) -> None:
    cfg = OrchestratorConfig(
        llm_provider="mock",
        log_dir=tmp_path / "logs",
        checkpoint_dir=tmp_path / "ckpts",
    )

    retrieve_calls = 0

    def counting_retrieve(
        query: str,
        k: int = 5,
        filters: dict | None = None,
    ) -> list[RetrievedChunk]:
        nonlocal retrieve_calls
        retrieve_calls += 1
        return [
            RetrievedChunk(
                chunk_id="pubmed:1#c1",
                paper_id="pubmed:1",
                title="Saved Literature",
                source="pubmed",
                peer_reviewed=True,
                published="2026-10-01",
                text="Prior run already retrieved this chunk.",
                score=0.95,
                url="https://pubmed.ncbi.nlm.nih.gov/1/",
            )
        ]

    wf = OrchestratorWorkflow(config=cfg, retrieve_fn=counting_retrieve)

    # Simulate a run interrupted right after hypothesis_generation
    hyp = Hypothesis(
        hypothesis_id="h-001",
        statement="Pre-checkpoint hypothesis",
        rationale="Based on [pubmed:1#c1].",
        supporting_chunks=["pubmed:1#c1"],
        experiment_plan="Run 8 seeds.",
    )
    saved = create_initial_state(run_id="resume99", topic="checkpoint test")
    saved["current_step"] = "code_execution"
    saved["iteration"] = 1
    saved["citations"] = ["pubmed:1#c1"]
    saved["hypothesis"] = hyp.model_dump()
    saved["hypothesis_history"] = [hyp.model_dump()]
    wf.checkpoints.save(saved)

    resumed = wf.resume("resume99")
    assert resumed["status"] == "completed"
    assert retrieve_calls == 0
    assert resumed["final_abstract"] is not None
    assert resumed["final_abstract"]["hypothesis_id"] == "h-001"
