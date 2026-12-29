import json
from pathlib import Path


def generate_synthesis(input_data):
    """
    Generate research synthesis from Module 5 v1 handoff.
    Preserve the original critic verdict without modification.
    """

    schema_version = input_data.get("schema_version")

    if schema_version != "module5-handoff-v1":
        raise ValueError(
            f"Unsupported schema_version: {schema_version!r}. "
            "Expected 'module5-handoff-v1'."
        )

    # Preserve identifiers exactly as supplied.
    paper_id = input_data.get("paper_id")
    job_id = input_data.get("job_id")

    # Extract research content.
    content = input_data.get("extracted_content") or {}

    content_available = content.get("available", False)
    text = content.get("text") if content_available else None
    pages = content.get("pages", []) if content_available else []
    images = content.get("images", []) if content_available else []
    tables = content.get("tables", []) if content_available else []

    # Extract Module 4 critic report.
    critic_report = input_data.get("critic_report")

    if critic_report is None:
        verdict = None
        explanation = "No critic review was run."
        critic_summary = None
        critic_entries = []
    else:
        # Do not map or rename any of the five verdicts.
        verdict = critic_report.get("verdict")
        explanation = critic_report.get("explanation")
        critic_summary = critic_report.get("summary")
        critic_entries = critic_report.get("entries", [])

    # Extract Module 3 data without recalculating reported metrics.
    raw_metrics = input_data.get("raw_metrics") or {}
    execution_result = input_data.get("execution_result") or {}

    synthesis = {
        "schema_version": schema_version,
        "job_id": job_id,
        "paper_id": paper_id,

        "research_summary": {
            "available": content_available,
            "text": text,
            "page_count": content.get("page_count")
            if content_available else None,
            "total_images": len(images),
            "total_tables": len(tables),
            "pages": pages,
            "images": images,
            "tables": tables,
            "tables_requiring_review": (
                content.get("tables_requiring_review", [])
                if content_available else []
            )
        },

        "execution_summary": {
            "status": execution_result.get("status"),
            "exit_code": execution_result.get("exit_code"),
            "stdout": execution_result.get("stdout"),
            "stderr": execution_result.get("stderr"),
            "duration_s": execution_result.get("duration_s"),
            "attempts": execution_result.get("attempts"),
            "total_reward": execution_result.get("total_reward"),

            # Preserve resource usage from the original execution result.
            "resource_usage": execution_result.get("resource_usage"),

            "artifacts": execution_result.get("artifacts")
        },

        "metrics_summary": {
            "source": raw_metrics.get("source"),
            "runs": raw_metrics.get("runs", []),
            "summary": raw_metrics.get("summary", {}),
            "counts": raw_metrics.get("counts", {}),
            "std_convention": raw_metrics.get("std_convention"),
            "sample_size_per_run": raw_metrics.get(
                "sample_size_per_run"
            ),
            "comparison_metadata": raw_metrics.get(
                "comparison_metadata"
            ),
            "comparison_metadata_checked": raw_metrics.get(
                "comparison_metadata_checked"
            )
        },

        "evaluation_summary": {
            "verdict": verdict,
            "explanation": explanation,
            "summary": critic_summary,
            "entries": critic_entries,
            "critic_report": critic_report
        },

        "processing_status": "completed"
    }

    return synthesis


def validate_handoff(input_data, folder):
    """
    Validate the v1 handoff and its critic report using JSON schemas.
    """

    try:
        import jsonschema
    except ImportError as exc:
        raise RuntimeError(
            "jsonschema is required. Install it using: "
            "python -m pip install jsonschema"
        ) from exc

    handoff_schema_path = (
        folder / "module5_handoff_v1_schema.json"
    )

    critic_schema_path = (
        folder / "module4_critic_report_schema.json"
    )

    for schema_path in (
        handoff_schema_path,
        critic_schema_path
    ):
        if not schema_path.exists():
            raise FileNotFoundError(
                f"Required schema file not found: {schema_path}"
            )

    with open(handoff_schema_path, "r", encoding="utf-8") as file:
        handoff_schema = json.load(file)

    jsonschema.Draft202012Validator(
        handoff_schema
    ).validate(input_data)

    critic_report = input_data.get("critic_report")

    if critic_report is not None:
        with open(
            critic_schema_path, "r", encoding="utf-8"
        ) as file:
            critic_schema = json.load(file)

        jsonschema.Draft202012Validator(
            critic_schema
        ).validate(critic_report)


def main():

    folder = Path(__file__).parent

    # Prefer the actual v1 handoff.
    input_file = folder / "module5_handoff_v1.json"
    output_file = folder / "synthesis_output.json"

    if not input_file.exists():
        raise FileNotFoundError(
            f"V1 handoff not found: {input_file}"
        )

    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    # Validate before processing.
    validate_handoff(data, folder)

    result = generate_synthesis(data)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("Research Synthesis Generated Successfully!")
    print(f"Job ID: {result['job_id']}")
    print(f"Paper ID: {result['paper_id']}")
    print(
        "Critic verdict:",
        result["evaluation_summary"]["verdict"]
    )
    print(
        "Resource usage:",
        json.dumps(
            result["execution_summary"]["resource_usage"],
            indent=4
        )
    )
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()