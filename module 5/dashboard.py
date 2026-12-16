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


# Load data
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


# Missing Fields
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


# Execution Logs Dashboard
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

    # Log Events Table
    st.subheader("Log Events Table")

    log_dataframe = pd.DataFrame(log_events)
    st.dataframe(log_dataframe, use_container_width=True)

    # Event Details
    st.subheader("Event Details")

    for event in log_events:
        with st.expander(
            f"{event.get('event_id', 'Unknown')} - {event.get('action', 'Unknown')}"
        ):
            st.json(event)

    # Download Log Events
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


# Download Reports
st.divider()
st.header("Download Reports")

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