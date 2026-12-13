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
logs_file = folder / "logs" / "sample_logs.jsonl"


# Load JSON files safely
def load_json_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except FileNotFoundError:
        st.error(f"File not found: {file_path.name}")
        st.stop()

    except json.JSONDecodeError:
        st.error(f"Invalid JSON format: {file_path.name}")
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
                    event = json.loads(line)
                    events.append(event)

    except json.JSONDecodeError as error:
        st.error(f"Invalid JSON in log line {line_number}: {error}")
        st.stop()

    return events


data = load_json_file(folder / "synthesis_output.json")
evaluation = load_json_file(folder / "evaluation_output.json")

# Dashboard title
st.title("🔬 Research Synthesis Dashboard")
st.write("AI-Powered Autonomous Discovery System")

st.divider()

# Research Paper Overview
st.header("Research Paper Overview")

st.metric("Paper ID", data.get("paper_id", "Unknown"))

summary = data.get("research_summary", {})

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Images", summary.get("total_images", 0))

with col2:
    st.metric("Total Tables", summary.get("total_tables", 0))

# Images and Tables Chart
st.subheader("Images and Tables Analysis")

chart_data = {
    "Images": [summary.get("total_images", 0)],
    "Tables": [summary.get("total_tables", 0)]
}

st.bar_chart(chart_data)

# Research Content
st.subheader("Research Content")
st.write(summary.get("text", "No research content available"))

# Statistical Evaluation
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

# Evaluation Status Chart
st.divider()
st.subheader("Evaluation Status Analysis")

status = evaluation.get("evaluation_status", "Unknown")

status_data = {
    "Pending": [1 if status == "Pending" else 0],
    "Incomplete": [1 if status == "Incomplete" else 0],
    "Available": [1 if status == "Available" else 0]
}

st.bar_chart(status_data)

# Logs Dashboard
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
        mime="application/jsonl"
    )

else:
    st.info("No log events found. Please add events to sample_logs.jsonl.")

# Download Reports
st.divider()
st.header("Download Reports")

col1, col2 = st.columns(2)

with col1:
    st.download_button(
        label="Download Synthesis Report",
        data=json.dumps(data, indent=4),
        file_name="synthesis_report.json",
        mime="application/json"
    )

with col2:
    st.download_button(
        label="Download Evaluation Report",
        data=json.dumps(evaluation, indent=4),
        file_name="evaluation_report.json",
        mime="application/json"
    )

    # ==========================================
# MODULE 3 - EXECUTION RESULTS AND ML METRICS
# ==========================================

st.divider()
st.header("Module 3 - Execution Results and ML Metrics")

# Locate Module 3 outputs relative to this dashboard.
# Folder structure:
# New folder/
#   AI-Powered-Autonomous-Discovery/module 5/
#   Autonomous-scientific-agent/outputs/

project_root = Path(__file__).resolve().parents[2]
module3_outputs = (
    project_root / "Autonomous-scientific-agent" / "outputs"
)

execution_file = module3_outputs / "execution_result.json"
metrics_file = module3_outputs / "j-005" / "metrics.json"

if execution_file.exists() and metrics_file.exists():

    with open(execution_file, "r", encoding="utf-8") as file:
        execution_result = json.load(file)

    with open(metrics_file, "r", encoding="utf-8") as file:
        ml_metrics = json.load(file)

    # Execution overview
    st.subheader("Execution Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Job ID", execution_result.get("job_id", "Unknown"))

    with col2:
        st.metric("Execution Status", execution_result.get("status", "Unknown"))

    with col3:
        st.metric("Attempts", execution_result.get("attempts", 0))

    with col4:
        st.metric(
            "Execution Time",
            f"{execution_result.get('duration_s', 0):.2f} seconds"
        )

    st.write("Paper ID:", execution_result.get("paper_id", "Unknown"))
    st.write("Hypothesis ID:", execution_result.get("hypothesis_id", "Unknown"))
    st.write("Exit Code:", execution_result.get("exit_code", "Unknown"))

    # ML metrics summary
    st.subheader("Machine Learning Metrics")

    metric_summary = ml_metrics.get("summary", {})

    metric_names = ["accuracy", "precision", "recall", "f1_score"]

    metric_columns = st.columns(4)

    for column, metric_name in zip(metric_columns, metric_names):
        metric_info = metric_summary.get(metric_name, {})

        with column:
            st.metric(
                metric_name.replace("_", " ").title(),
                f"{metric_info.get('mean', 0):.4f}",
                f"Std: {metric_info.get('std', 0):.4f}"
            )

    # Results across seeds
    st.subheader("Individual Experiment Runs")

    runs = ml_metrics.get("runs", [])

    if runs:
        runs_dataframe = pd.DataFrame([
            {
                "Run ID": run.get("run_id"),
                "Seed": run.get("seed"),
                "Status": run.get("execution_status"),
                "Accuracy": run.get("metrics", {}).get("accuracy"),
                "Precision": run.get("metrics", {}).get("precision"),
                "Recall": run.get("metrics", {}).get("recall"),
                "F1 Score": run.get("metrics", {}).get("f1_score"),
                "Sample Size": run.get("sample_size")
            }
            for run in runs
        ])

        st.dataframe(runs_dataframe, use_container_width=True)

    # Metric comparison chart
    st.subheader("Metric Performance Across Runs")

    chart_data = pd.DataFrame({
        metric_name: ml_metrics.get(metric_name, [])
        for metric_name in metric_names
    })

    if not chart_data.empty:
        st.line_chart(chart_data)

    # Generated metric plots
    st.subheader("Generated Metric Plots")

    plot_names = [
        "metrics_accuracy.png",
        "metrics_precision.png",
        "metrics_recall.png",
        "metrics_f1_score.png"
    ]

    for plot_name in plot_names:
        plot_path = module3_outputs / "j-005" / plot_name

        if plot_path.exists():
            st.image(str(plot_path), caption=plot_name, use_container_width=True)

    # Download Module 3 reports
    st.subheader("Download Module 3 Reports")

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download Execution Result",
            data=json.dumps(execution_result, indent=4),
            file_name="execution_result.json",
            mime="application/json"
        )

    with col2:
        st.download_button(
            "Download ML Metrics",
            data=json.dumps(ml_metrics, indent=4),
            file_name="metrics.json",
            mime="application/json"
        )

else:
    st.warning(
        "Module 3 output files were not found. "
        "Please check the Module 3 output folder path."
    )