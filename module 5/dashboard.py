import json
import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Research Synthesis Dashboard",
    page_icon="🔬",
    layout="wide"
)

# Folder paths
folder = Path(__file__).parent
v1_file = folder / "module5_handoff_v1.json"
synthesis_file = folder / "synthesis_output.json"
evaluation_file = folder / "evaluation_output.json"
logs_file = folder / "logs" / "sample_logs.jsonl"


# Load JSON safely
def load_json_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        st.error(f"File not found: {file_path.name}")
        st.stop()
    except json.JSONDecodeError as error:
        st.error(f"Invalid JSON in {file_path.name}: {error}")
        st.stop()


# Load JSONL logs safely
def load_log_events(file_path):
    events = []

    if not file_path.exists():
        return events

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if line.strip():
                    events.append(json.loads(line))

    except json.JSONDecodeError as error:
        st.error(f"Invalid JSON in log line {line_number}: {error}")
        st.stop()

    return events


# Load project data
is_v1 = v1_file.exists()

if is_v1:
    data = load_json_file(v1_file)
    evaluation = None
else:
    data = load_json_file(synthesis_file)
    evaluation = load_json_file(evaluation_file)


# Dashboard title
st.title("🔬 Research Synthesis Dashboard")
st.write("AI-Powered Autonomous Discovery System")
st.caption(
    "Data Source: " +
    ("Module 5 Handoff v1" if is_v1 else "Legacy Sample Output")
)

st.divider()


# ==================================================
# V1 HANDOFF DASHBOARD
# ==================================================

if is_v1:

    execution = data.get("execution_result", {})
    raw_metrics = data.get("raw_metrics", {})
    critic = data.get("critic_report") or {}
    extracted = data.get("extracted_content", {})

    # Research Paper Overview
    st.header("Research Paper Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Paper ID", data.get("paper_id", "Unknown"))

    with col2:
        st.metric("Job ID", data.get("job_id", "Unknown"))

    with col3:
        st.metric("Hypothesis ID", data.get("hypothesis_id", "Unknown"))

    st.divider()

    # Execution Details
    st.header("Execution Details")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Execution Status", execution.get("status", "Unknown"))

    with col2:
        st.metric("Duration (seconds)", execution.get("duration_s", 0))

    with col3:
        st.metric("Attempts", execution.get("attempts", 0))

    with col4:
        st.metric("Exit Code", execution.get("exit_code", "Unknown"))

    st.write("Standard Error:")
    st.code(execution.get("stderr") or "No errors reported.")

    st.divider()

    # Raw Metrics Summary
    st.header("Raw Metrics Summary")

    counts = raw_metrics.get("counts", {})

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Runs", counts.get("total_runs_reported", 0))

    with col2:
        st.metric("Successful Runs", counts.get("successful_runs_reported", 0))

    with col3:
        st.metric("Failed Runs", counts.get("failed", 0))

    metric_summary = raw_metrics.get("summary", {})

    if metric_summary:
        metric_rows = []

        for metric, values in metric_summary.items():
            metric_rows.append({
                "Metric": metric,
                "Mean": values.get("mean"),
                "Standard Deviation": values.get("std"),
                "Successful Runs": values.get("successful_runs_reported")
            })

        st.subheader("Metric Performance")
        st.dataframe(
            pd.DataFrame(metric_rows),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Metric Mean Comparison")
        chart_data = pd.DataFrame(
            {
                metric: [values.get("mean")]
                for metric, values in metric_summary.items()
            }
        )
        st.bar_chart(chart_data)

    st.caption(
        "Standard deviation convention: " +
        str(raw_metrics.get("std_convention", "Not available"))
    )

    st.divider()

    # Individual Experiment Runs
    st.header("Individual Experiment Runs")

    runs = raw_metrics.get("runs", [])

    if runs:
        run_rows = []

        for run in runs:
            metrics = run.get("metrics", {})

            run_rows.append({
                "Run ID": run.get("run_id"),
                "Seed": run.get("seed"),
                "Status": run.get("status"),
                "Reported Status": run.get("status_reported"),
                "Sample Size": run.get("sample_size"),
                "Accuracy": metrics.get("accuracy"),
                "Precision": metrics.get("precision"),
                "Recall": metrics.get("recall"),
                "F1 Score": metrics.get("f1_score")
            })

        st.dataframe(
            pd.DataFrame(run_rows),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No experiment runs available.")

    st.divider()

    # Critic Report
    st.header("Critic Report")

    verdict = critic.get("verdict", "Not available")

    st.metric("Critic Verdict", verdict)

    st.write("Explanation:")
    st.write(critic.get("explanation", "Not available"))

    critic_summary = critic.get("summary", {})

    if critic_summary:
        st.subheader("Critic Summary")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Issues Found", critic_summary.get("issues_found", 0))

        with col2:
            st.metric("Concerns", critic_summary.get("concerns", 0))

        with col3:
            st.metric("Inconclusive", critic_summary.get("inconclusive", 0))

        with col4:
            st.metric("Total Entries", critic_summary.get("entries", 0))

    critic_entries = critic.get("entries", [])

    if critic_entries:
        st.subheader("Metric Evaluation Details")

        critic_rows = []

        for entry in critic_entries:
            critic_rows.append({
                "Metric": entry.get("name"),
                "Verdict": entry.get("verdict"),
                "P-value": entry.get("p_value"),
                "Confidence Interval": entry.get("confidence_interval"),
                "Effect Size": entry.get("effect_size"),
                "Unavailable Fields": ", ".join(
                    entry.get("unavailable_fields", [])
                )
            })

        st.dataframe(
            pd.DataFrame(critic_rows),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # Extracted Content
    st.header("Extracted Content")

    st.metric(
        "PDF Content Available",
        "Yes" if extracted.get("available") else "No"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Images", len(extracted.get("images", [])))

    with col2:
        st.metric("Total Tables", len(extracted.get("tables", [])))

    if extracted.get("available"):
        st.write(extracted.get("text", "No text available"))
    else:
        st.info("PDF extraction data is not available in this handoff.")

    st.divider()

    # Execution result artifacts
    st.header("Execution Artifacts")

    artifacts = execution.get("artifacts", [])

    if artifacts:
        for artifact in artifacts:
            st.write("- ", artifact)
    else:
        st.info("No artifacts reported.")


# ==================================================
# LEGACY V0 DASHBOARD
# ==================================================

else:

    st.header("Research Paper Overview")

    st.metric("Paper ID", data.get("paper_id", "Unknown"))

    summary = data.get("research_summary", {})

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Images", summary.get("total_images", 0))

    with col2:
        st.metric("Total Tables", summary.get("total_tables", 0))

    st.subheader("Images and Tables Analysis")

    chart_data = {
        "Images": [summary.get("total_images", 0)],
        "Tables": [summary.get("total_tables", 0)]
    }

    st.bar_chart(chart_data)

    st.subheader("Research Content")
    st.write(summary.get("text", "No research content available"))

    st.divider()
    st.header("Statistical Evaluation")

    st.write("Evaluation Status:", evaluation.get("evaluation_status"))
    st.write("Test Name:", evaluation.get("test_name"))
    st.write("P-value:", evaluation.get("p_value"))
    st.write("Confidence Interval:", evaluation.get("confidence_interval"))
    st.write("Verdict:", evaluation.get("verdict"))

    st.subheader("Missing Fields")

    missing_fields = evaluation.get("missing_fields", [])

    if missing_fields:
        st.warning("Missing evaluation information:")
        for field in missing_fields:
            st.write("- ", field)
    else:
        st.success("All evaluation fields are available.")

    st.subheader("Evaluation Status Analysis")

    status = evaluation.get("evaluation_status", "Unknown")

    status_data = {
        "Pending": [1 if status == "Pending" else 0],
        "Incomplete": [1 if status == "Incomplete" else 0],
        "Available": [1 if status == "Available" else 0]
    }

    st.bar_chart(status_data)


# ==================================================
# EXECUTION LOGS DASHBOARD
# ==================================================

st.divider()
st.header("📋 Execution Logs Dashboard")

log_events = load_log_events(logs_file)

if log_events:

    st.caption("Sample log events for dashboard testing.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Events", len(log_events))

    with col2:
        st.metric(
            "Total Agents",
            len(set(event.get("agent", "Unknown") for event in log_events))
        )

    with col3:
        st.metric(
            "Total Actions",
            len(set(event.get("action", "Unknown") for event in log_events))
        )

    st.subheader("Log Events Table")

    log_dataframe = pd.DataFrame(log_events)
    st.dataframe(log_dataframe, use_container_width=True)

    st.subheader("Event Details")

    for event in log_events:
        with st.expander(
            f"{event.get('event_id', 'Unknown')} - {event.get('action', 'Unknown')}"
        ):
            st.json(event)

    st.download_button(
        label="Download Log Events",
        data="\n".join(
            json.dumps(event) for event in log_events
        ),
        file_name="log_events.jsonl",
        mime="application/jsonl",
        key="download_log_events"
    )

else:
    st.info("No log events found. Please add events to sample_logs.jsonl.")


# ==================================================
# DOWNLOAD REPORTS
# ==================================================

st.divider()
st.header("Download Reports")

if is_v1:

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Download Module 5 Handoff Report",
            data=json.dumps(data, indent=4),
            file_name="module5_handoff_report.json",
            mime="application/json",
            key="download_v1_handoff"
        )

    with col2:
        st.download_button(
            label="Download Critic Report",
            data=json.dumps(critic, indent=4),
            file_name="critic_report.json",
            mime="application/json",
            key="download_critic_report"
        )

else:

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="Download Synthesis Report",
            data=json.dumps(data, indent=4),
            file_name="synthesis_report.json",
            mime="application/json",
            key="download_synthesis_report"
        )

    with col2:
        st.download_button(
            label="Download Evaluation Report",
            data=json.dumps(evaluation, indent=4),
            file_name="evaluation_report.json",
            mime="application/json",
            key="download_evaluation_report"
        )