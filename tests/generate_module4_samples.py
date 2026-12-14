"""
Regenerate the documented Module 4 sample outputs in src/schemas/:

    module4_sample_output.json     (module4_output.json, module4-output-v0)
    module5_sample_handoff.json    (module5_handoff.json, module4-to-module5-v0)

The samples are REAL orchestrator output, not hand-written: a small synthetic
3-page PDF (vector figure / text table / image-only table, built with the
test helpers in pdf_fixtures.py) plus the mock ExecutionResult
tests/fixtures/mock_execution_results/mock_completed_clean.json, run in
MOCK VLM mode (so the figure analysis is a labelled placeholder - no model).

Run from the project root:

    python tests/generate_module4_samples.py

Not a test module (its name does not start with "test"); the tests import
`build_sample_inputs` from it to check freshly generated output too.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pdf_fixtures as fx  # noqa: E402  (also puts src/ on sys.path)

import module4_orchestrator as orch  # noqa: E402

SCHEMA_DIR = fx.PROJECT_ROOT / "src" / "schemas"
MOCK_RESULTS = fx.PROJECT_ROOT / "tests" / "fixtures" / "mock_execution_results"
SAMPLE_TIME = "2026-12-07T00:00:00+00:00"


def build_sample_pdf(path, work_dir):
    """Three pages: a vector figure, a ruled text table, an image-only table."""
    work_dir = Path(work_dir)
    parts = [
        fx.make_vector_figure_pdf(work_dir / "p1.pdf"),
        fx.make_grid_table_pdf(work_dir / "p2.pdf",
                               [["Model", "Accuracy", "F1"],
                                ["Baseline", "0.82", "0.79"],
                                ["Proposed", "0.91", "87.9%"]]),
        fx.make_image_table_pdf(work_dir / "p3.pdf", work_dir),
    ]
    doc = pymupdf.open()
    for part in parts:
        with pymupdf.open(part) as src:
            doc.insert_pdf(src)
    doc.save(str(path))
    doc.close()
    return Path(path)


def build_sample_inputs(work_dir):
    """Create example_paper.pdf and execution_result.json inside work_dir."""
    work_dir = Path(work_dir)
    pdf = build_sample_pdf(work_dir / "example_paper.pdf", work_dir)
    result = work_dir / "execution_result.json"
    shutil.copy(MOCK_RESULTS / "mock_completed_clean.json", result)
    return pdf, result


def generate(out_dir=SCHEMA_DIR):
    """Run the orchestrator in a temporary folder and copy its two JSON files."""
    out_dir = Path(out_dir)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)                      # relative paths -> portable sample
        try:
            build_sample_inputs(".")
            output = orch.run_module4(
                "example_paper.pdf", "execution_result.json", "module4_output",
                job_id="job-sample-001", vlm_mode="mock",
                generated_at=SAMPLE_TIME)
            handoff = orch.build_module5_handoff(output)
        finally:
            os.chdir(previous)
    # Mock "duration" is a timing measurement; fix it so the sample is stable.
    for result in output["figure_analysis"]["results"]:
        if result["duration_seconds"] is not None:
            result["duration_seconds"] = 0.0
    paths = (orch.save_json(output, out_dir / "module4_sample_output.json"),
             orch.save_json(handoff, out_dir / "module5_sample_handoff.json"))
    return paths


if __name__ == "__main__":
    for written in generate():
        print(f"Wrote {written}")
