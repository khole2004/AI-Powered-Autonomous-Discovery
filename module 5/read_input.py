import json
from pathlib import Path


# Module 5 folder
folder = Path(__file__).parent

# Prefer the new Module 4 -> Module 5 v1 handoff
v1_file = folder / "module5_handoff_v1.json"
v0_file = folder / "sample_input.json"


def load_input():
    """Load v1 handoff if available; otherwise load the v0 sample input."""

    if v1_file.exists():
        file_path = v1_file
    elif v0_file.exists():
        file_path = v0_file
    else:
        raise FileNotFoundError(
            "Neither module5_handoff_v1.json nor sample_input.json was found."
        )

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data, file_path.name


def display_summary():
    data, source_file = load_input()

    print("===== MODULE 5: INPUT SUMMARY =====")
    print("Source File:", source_file)
    print("Paper ID:", data.get("paper_id", "Not available"))

    # v1 handoff format
    if data.get("schema_version") == "module5-handoff-v1":

        execution = data.get("execution_result", {})
        raw_metrics = data.get("raw_metrics", {})
        critic = data.get("critic_report") or {}
        extracted = data.get("extracted_content", {})

        print("\n===== EXECUTION DETAILS =====")
        print("Job ID:", data.get("job_id"))
        print("Hypothesis ID:", data.get("hypothesis_id"))
        print("Execution Status:", execution.get("status"))
        print("Duration:", execution.get("duration_s"), "seconds")
        print("Attempts:", execution.get("attempts"))

        print("\n===== RAW METRICS =====")
        print("Total Runs:", len(raw_metrics.get("runs", [])))
        print("Run Counts:", raw_metrics.get("counts", {}))

        for metric, values in raw_metrics.get("summary", {}).items():
            print(
                f"{metric}: Mean={values.get('mean')}, "
                f"Std={values.get('std')}"
            )

        print("\n===== CRITIC REPORT =====")
        print("Verdict:", critic.get("verdict", "Not available"))
        print("Explanation:", critic.get("explanation", "Not available"))

        print("\n===== EXTRACTED CONTENT =====")
        print("Available:", extracted.get("available", False))
        print("Total Images:", len(extracted.get("images", [])))
        print("Total Tables:", len(extracted.get("tables", [])))

    # Older v0 sample format
    else:
        extracted = data.get("extracted_content", {})
        stats = data.get("statistical_evaluation", {})

        print("\n===== EXTRACTION DETAILS =====")
        print("Extracted Text:", extracted.get("text", ""))
        print("Total Images:", len(extracted.get("images", [])))
        print("Total Tables:", len(extracted.get("tables", [])))

        print("\n===== STATISTICAL EVALUATION =====")
        print("Test Name:", stats.get("test_name", "Not available"))
        print("P-value:", stats.get("p_value"))
        print("Confidence Interval:", stats.get("confidence_interval"))
        print("Verdict:", stats.get("verdict", "Not available"))


if __name__ == "__main__":
    display_summary()