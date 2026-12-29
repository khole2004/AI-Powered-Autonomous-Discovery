import json
from pathlib import Path


def evaluate_research(synthesis_data):
    """
    Evaluate Module 5 synthesis output while preserving
    the original Module 4 critic verdict.
    """

    evaluation = synthesis_data.get("evaluation_summary") or {}

    # Preserve the critic report exactly, including null.
    critic_report = evaluation.get("critic_report")

    if critic_report is None:
        verdict = None
        evaluation_status = "No review run"
        explanation = "Module 4 critic review was not available."
        summary = None
        entries = []
    else:
        verdict = critic_report.get("verdict")
        explanation = critic_report.get("explanation")
        summary = critic_report.get("summary")
        entries = critic_report.get("entries", [])

        if verdict == "inconclusive":
            evaluation_status = "Inconclusive"
        elif verdict == "incomplete":
            evaluation_status = "Incomplete"
        elif verdict in (
            "issues_found",
            "concerns",
            "no_issues_detected"
        ):
            evaluation_status = "Reviewed"
        else:
            raise ValueError(
                f"Invalid critic verdict: {verdict!r}"
            )

    # Collect unavailable statistical fields without
    # changing the critic verdict.
    missing_fields = []

    for entry in entries:
        for field in entry.get("unavailable_fields", []):
            if field not in missing_fields:
                missing_fields.append(field)

    report = {
        "schema_version": synthesis_data.get("schema_version"),
        "job_id": synthesis_data.get("job_id"),
        "paper_id": synthesis_data.get("paper_id"),

        "evaluation_status": evaluation_status,
        "verdict": verdict,
        "explanation": explanation,

        "summary": summary,
        "entries": entries,
        "critic_report": critic_report,

        "execution_summary": synthesis_data.get(
            "execution_summary", {}
        ),
        "metrics_summary": synthesis_data.get(
            "metrics_summary", {}
        ),

        "missing_fields": missing_fields
    }

    return report


def main():

    folder = Path(__file__).parent

    input_file = folder / "synthesis_output.json"
    output_file = folder / "evaluation_output.json"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Synthesis output not found: {input_file}"
        )

    with open(input_file, "r", encoding="utf-8") as file:
        synthesis_data = json.load(file)

    report = evaluate_research(synthesis_data)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("Evaluation Report Generated Successfully!")
    print(f"Job ID: {report['job_id']}")
    print(f"Paper ID: {report['paper_id']}")
    print(f"Verdict: {report['verdict']}")
    print(f"Status: {report['evaluation_status']}")

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()