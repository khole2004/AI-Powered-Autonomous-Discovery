import json
import streamlit as st
import pandas as pd
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Research Synthesis Dashboard",
    page_icon="🔬",
    layout="wide"
)

# ==========================================
# PROJECT PATHS
# ==========================================

folder = Path(__file__).resolve().parent
project_root = folder.parent

# Module 3
module3_root = project_root / "module 3"
module3_outputs = module3_root / "outputs"

execution_file = module3_outputs / "execution_result.json"
metrics_file = module3_outputs / "j-005" / "metrics.json"
logs_file = module3_root / "logs" / "execution_logs.jsonl"

# Module 5
synthesis_file = folder / "synthesis_output.json"
evaluation_file = folder / "evaluation_output.json"

# Module 4
module4_report_file = folder / "module4_critic_report.json"


# ==========================================
# SAFE JSON LOADER
# ==========================================

def load_json_file(file_path):

    if not file_path.exists():
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Could not read {file_path.name}: {error}")
        return None


# ==========================================
# SAFE JSONL LOADER
# ==========================================

def load_log_events(file_path):

    events = []

    if not file_path.exists():
        return events

    try:
        with open(file_path, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    events.append(json.loads(line))

                except json.JSONDecodeError as error:
                    st.warning(
                        f"Invalid JSON at log line {line_number}: {error}"
                    )

    except OSError as error:
        st.error(f"Could not read execution logs: {error}")

    return events


# ==========================================
# LOAD ALL MODULE DATA
# ==========================================

data = load_json_file(synthesis_file)
evaluation = load_json_file(evaluation_file)

standalone_module4_report = load_json_file(module4_report_file)

# Prefer the exact Module 4 report embedded in Module 5 evaluation.
# Fall back to the standalone report if the embedded report is unavailable.

module4_report = (
    evaluation.get("critic_report")
    if evaluation and evaluation.get("critic_report") is not None
    else standalone_module4_report
)


# ==========================================
# DASHBOARD TITLE
# ==========================================

st.title("🔬 Research Synthesis Dashboard")
st.write("AI-Powered Autonomous Discovery System")
st.divider()


# ==========================================
# RESEARCH PAPER OVERVIEW - MODULE 5
# ==========================================

if data is not None:

    st.header("Research Paper Overview")

    st.metric("Paper ID", data.get("paper_id", "Unknown"))

    summary = data.get("research_summary", {})

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Images", summary.get("total_images", 0))

    with col2:
        st.metric("Total Tables", summary.get("total_tables", 0))

    st.subheader("Images and Tables Analysis")

    chart_data = pd.DataFrame({
        "Images": [summary.get("total_images", 0)],
        "Tables": [summary.get("total_tables", 0)]
    })

    st.bar_chart(chart_data)

    st.subheader("Research Content")

    st.write(
        summary.get("text", "No research content available")
    )

else:
    st.info("Module 5 synthesis report is not available.")


# ==========================================
# MODULE 5 - EXISTING STATISTICAL EVALUATION
# ==========================================

if evaluation is not None:

    st.divider()
    st.header("Module 5 Statistical Evaluation")

    st.write(
        "Evaluation Status:",
        evaluation.get("evaluation_status", "Unknown")
    )

    st.write("Test Name:", evaluation.get("test_name"))
    st.write("P-value:", evaluation.get("p_value"))

    st.write(
        "Confidence Interval:",
        evaluation.get("confidence_interval")
    )

    st.write("Verdict:", evaluation.get("verdict"))

    # ======================================
    # MODULE 4 → MODULE 5 VERDICT VALIDATION
    # ======================================

    st.subheader("Module 4 → Module 5 Verdict Validation")

    evaluation_verdict = evaluation.get("verdict")

    critic_verdict = (
        module4_report.get("verdict")
        if module4_report is not None
        else None
    )

    st.write("Module 4 Original Verdict:", critic_verdict)
    st.write("Module 5 Evaluation Verdict:", evaluation_verdict)

    if critic_verdict is None:

        st.warning(
            "Module 4 critic verdict is unavailable."
        )

    elif critic_verdict == evaluation_verdict:

        st.success(
            f"Verdict preserved successfully: {evaluation_verdict}"
        )

    else:

        st.error(
            "Verdict mismatch detected! "
            f"Module 4: {critic_verdict}, "
            f"Module 5: {evaluation_verdict}"
        )

    # ======================================
    # MISSING EVALUATION FIELDS
    # ======================================

    st.subheader("Missing Fields")

    missing_fields = evaluation.get("missing_fields", [])

    if missing_fields:

        st.warning("Missing evaluation information:")

        for field in missing_fields:
            st.write("-", field)

    else:

        st.success("All evaluation fields are available.")

    # ======================================
    # EVALUATION STATUS ANALYSIS
    # ======================================

    st.subheader("Evaluation Status Analysis")

    status = evaluation.get(
        "evaluation_status",
        "Unknown"
    )

    # Include all supported evaluation statuses.
    supported_statuses = [
        "Pending",
        "Incomplete",
        "Available",
        "Inconclusive",
        "Reviewed",
        "No review run",
        "Unknown"
    ]

    # Build chart data without changing the original status.
    status_data = {
        item: [1 if status == item else 0]
        for item in supported_statuses
    }

    st.write(
        "Current Evaluation Status:",
        status
    )

    st.bar_chart(
        pd.DataFrame(status_data)
    )

    # Display status-specific explanation.
    if status == "Inconclusive":

        st.info(
            "The statistical critic could not draw a "
            "conclusive result from the available data."
        )

    elif status == "Incomplete":

        st.warning(
            "The evaluation contains incomplete information."
        )

    elif status == "Pending":

        st.info(
            "The evaluation is still pending."
        )

    elif status == "Reviewed":

        st.success(
            "The research has been reviewed by the critic."
        )

    elif status == "No review run":

        st.warning(
            "No Module 4 critic review was available."
        )


# ==========================================
# MODULE 4 - STATISTICAL CRITIC REPORT
# ==========================================

st.divider()
st.header("🧪 Module 4 - Statistical Critic Report")

if module4_report is not None:

    st.subheader("Critic Report Overview")

    st.write(
        "Report Version:",
        module4_report.get("report_version", "Unknown")
    )

    st.write(
        "Job ID:",
        module4_report.get("job_id", "Unknown")
    )

    st.write(
        "Generated At:",
        module4_report.get("generated_at", "Unknown")
    )

    st.write(
        "Input Schema:",
        module4_report.get("schema_version", "Unknown")
    )

    if module4_report.get("is_temporary_schema") is True:

        st.warning(
            "This report uses Module 4's temporary input schema. "
            "It is not yet confirmed as Module 3 ExecutionResult compatibility."
        )

    # Overall verdict

    verdict = module4_report.get("verdict", "Unknown")

    if verdict == "issues_found":

        st.error(f"Overall Verdict: {verdict}")

    elif verdict == "concerns":

        st.warning(f"Overall Verdict: {verdict}")

    elif verdict == "no_issues_detected":

        st.success(f"Overall Verdict: {verdict}")

    else:

        st.info(f"Overall Verdict: {verdict}")

    st.write(
        module4_report.get(
            "explanation",
            "No explanation available."
        )
    )

    # ======================================
    # CRITIC SUMMARY
    # ======================================

    st.subheader("Critic Summary")

    critic_summary = module4_report.get("summary", {})
    checks_summary = critic_summary.get("checks", {})

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Entries",
            critic_summary.get("entries", 0)
        )

    with col2:

        st.metric(
            "Issues Found",
            critic_summary.get("issues_found", 0)
        )

    with col3:

        st.metric(
            "Concerns",
            critic_summary.get("concerns", 0)
        )

    with col4:

        st.metric(
            "No Issues Detected",
            critic_summary.get("no_issues_detected", 0)
        )

    # ======================================
    # STATISTICAL CHECK SUMMARY
    # ======================================

    st.subheader("Statistical Check Summary")

    check_columns = st.columns(4)

    for column, check_name in zip(
        check_columns,
        ["pass", "warning", "fail", "skipped"]
    ):

        with column:

            st.metric(
                check_name.title(),
                checks_summary.get(check_name, 0)
            )

    if checks_summary:

        st.bar_chart(
            pd.DataFrame({
                "Checks": checks_summary
            })
        )

    # ======================================
    # INDIVIDUAL STATISTICAL RESULTS
    # ======================================

    st.subheader("Individual Statistical Results")

    entries = module4_report.get("entries", [])

    if entries:

        entry_rows = []

        for entry in entries:

            p_value = entry.get("p_value")
            confidence_interval = entry.get("confidence_interval")
            effect_size = entry.get("effect_size")

            reported_p = (
                p_value.get("reported")
                if isinstance(p_value, dict)
                else None
            )

            recomputed_p = (
                p_value.get("recomputed")
                if isinstance(p_value, dict)
                else None
            )

            ci_text = (
                f"{confidence_interval.get('lower')} - "
                f"{confidence_interval.get('upper')}"
                if isinstance(confidence_interval, dict)
                else "N/A"
            )

            effect_value = (
                effect_size.get("value")
                if isinstance(effect_size, dict)
                else None
            )

            entry_rows.append({
                "Target": entry.get("target"),
                "Kind": entry.get("kind"),
                "Name": entry.get("name"),
                "Test": entry.get("test_name"),
                "Reported P-value": reported_p,
                "Recomputed P-value": recomputed_p,
                "Confidence Interval": ci_text,
                "Effect Size": effect_value,
                "Verdict": entry.get("verdict")
            })

        st.dataframe(
            pd.DataFrame(entry_rows),
            use_container_width=True
        )

        # ==================================
        # DETAILED STATISTICAL CHECKS
        # ==================================

        st.subheader("Detailed Statistical Checks")

        for index, entry in enumerate(entries):

            with st.expander(
                f"{entry.get('kind', 'unknown').title()} | "
                f"{entry.get('name', 'Unknown')} | "
                f"{entry.get('verdict', 'Unknown')}"
            ):

                st.write("Target:", entry.get("target"))
                st.write("Test Name:", entry.get("test_name"))
                st.write("Explanation:", entry.get("explanation"))

                # P-value

                p_value = entry.get("p_value")

                st.write("P-value Information:")

                if isinstance(p_value, dict):

                    st.json(p_value)

                else:

                    st.info("P-value not available.")

                # Confidence interval

                confidence_interval = entry.get(
                    "confidence_interval"
                )

                st.write("Confidence Interval:")

                if isinstance(confidence_interval, dict):

                    st.json(confidence_interval)

                else:

                    st.info("Confidence interval not available.")

                # Effect size

                effect_size = entry.get("effect_size")

                st.write("Effect Size:")

                if isinstance(effect_size, dict):

                    st.json(effect_size)

                else:

                    st.info("Effect size not available.")

                # Problems

                problems = entry.get("problems", [])

                if problems:

                    st.error("Problems Found")

                    for problem in problems:
                        st.write("-", problem)

                # Concerns

                concerns = entry.get("concerns", [])

                if concerns:

                    st.warning("Concerns")

                    for concern in concerns:
                        st.write("-", concern)

                # Not checked

                not_checked = entry.get("not_checked", [])

                if not_checked:

                    st.info("Not Checked")

                    for item in not_checked:
                        st.write("-", item)

                # Check details

                st.write("Individual Checks")

                for check in entry.get("checks", []):

                    check_status = check.get("status", "unknown")

                    if check_status == "fail":

                        st.error(
                            f"{check.get('check')}: "
                            f"{check.get('message')}"
                        )

                    elif check_status == "warning":

                        st.warning(
                            f"{check.get('check')}: "
                            f"{check.get('message')}"
                        )

                    elif check_status == "pass":

                        st.success(
                            f"{check.get('check')}: "
                            f"{check.get('message')}"
                        )

                    else:

                        st.info(
                            f"{check.get('check')}: "
                            f"{check.get('message')}"
                        )

                    if check.get("details"):
                        st.json(check["details"])

    else:

        st.info("No individual critic entries found.")

    # ======================================
    # CRITIC REPORT NOTES
    # ======================================

    st.subheader("Critic Report Notes")

    notes = module4_report.get("notes", [])

    if notes:

        for note in notes:
            st.write("-", note)

    else:

        st.info("No additional notes.")

    # ======================================
    # DOWNLOAD MODULE 4 REPORT
    # ======================================

    st.subheader("Download Module 4 Report")

    st.download_button(
        label="Download Critic Report",
        data=json.dumps(module4_report, indent=4),
        file_name="module4_critic_report.json",
        mime="application/json"
    )

else:

    st.warning(
        "Module 4 Critic Report could not be loaded. "
        "Expected file: module4_critic_report.json "
        "inside the Module 5 directory."
    )


# ==========================================
# MODULE 3 - EXECUTION RESULTS
# ==========================================

st.divider()
st.header("🚀 Module 3 - Execution Results and ML Metrics")

execution_result = load_json_file(execution_file)
ml_metrics = load_json_file(metrics_file)

# Prefer the latest validated Module 5 execution summary.
# Evaluation is preferred, with synthesis as a fallback.

verified_execution_summary = (
    (evaluation or {}).get("execution_summary")
    or (data or {}).get("execution_summary")
    or {}
)

resource_usage = (
    verified_execution_summary.get("resource_usage") or {}
)

if execution_result is not None:

    st.subheader("Execution Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Job ID",
            execution_result.get("job_id", "Unknown")
        )

    with col2:

        st.metric(
            "Execution Status",
            execution_result.get("status", "Unknown")
        )

    with col3:

        st.metric(
            "Attempts",
            verified_execution_summary.get(
                "attempts",
                execution_result.get("attempts", 0)
            )
        )

    with col4:

        duration = verified_execution_summary.get(
            "duration_s",
            execution_result.get("duration_s", 0)
        )

        st.metric(
            "Execution Time",
            f"{duration:.3f} seconds"
            if isinstance(duration, (int, float))
            else "N/A"
        )

    st.write(
        "Paper ID:",
        execution_result.get("paper_id", "Unknown")
    )

    st.write(
        "Hypothesis ID:",
        execution_result.get("hypothesis_id", "Unknown")
    )

    st.write(
        "Exit Code:",
        verified_execution_summary.get(
            "exit_code",
            execution_result.get("exit_code", "Unknown")
        )
    )

    st.write(
        "Total Reward:",
        verified_execution_summary.get(
            "total_reward",
            execution_result.get("total_reward", 0)
        )
    )

    # ======================================
    # VERIFIED EXECUTION RESOURCE USAGE
    # ======================================

    st.subheader("Verified Execution Resource Usage")

    if resource_usage:

        memory_bytes = resource_usage.get("peak_memory_bytes")
        cpu_percent = resource_usage.get("peak_cpu_percent")
        monitoring_available = resource_usage.get(
            "resource_monitoring_available"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Peak Memory",
                f"{memory_bytes:,} bytes"
                if isinstance(memory_bytes, (int, float))
                else "N/A"
            )

        with col2:

            st.metric(
                "Peak CPU",
                f"{cpu_percent:.2f}%"
                if isinstance(cpu_percent, (int, float))
                else "N/A"
            )

        with col3:

            st.metric(
                "Resource Monitoring",
                "Available"
                if monitoring_available is True
                else "Unavailable"
            )

    else:

        st.warning(
            "Verified resource usage is not available "
            "in the Module 5 execution summary."
        )

    # Expandable execution output

    with st.expander("View Execution Output (stdout)"):

        stdout = verified_execution_summary.get(
            "stdout",
            execution_result.get("stdout", "")
        )

        if stdout:

            st.code(stdout, language="text")

        else:

            st.info("No execution output available.")

else:

    st.warning("Module 3 execution result could not be loaded.")


# ==========================================
# MODULE 3 - MACHINE LEARNING METRICS
# ==========================================

if ml_metrics is not None:

    st.divider()
    st.subheader("📊 Machine Learning Metrics")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    metric_summary = ml_metrics.get("summary", {})

    metric_columns = st.columns(4)

    for column, metric_name in zip(metric_columns, metric_names):

        metric_info = metric_summary.get(metric_name, {})

        with column:

            if isinstance(metric_info, dict):

                mean_value = metric_info.get("mean")
                std_value = metric_info.get("std")

            else:

                mean_value = metric_info
                std_value = None

            if isinstance(mean_value, (int, float)):

                st.metric(
                    metric_name.replace("_", " ").title(),
                    f"{mean_value:.4f}",
                    f"Std: {std_value:.4f}"
                    if isinstance(std_value, (int, float))
                    else None
                )

            else:

                st.metric(
                    metric_name.replace("_", " ").title(),
                    "N/A"
                )

    st.write(
        "Total Experiment Runs:",
        ml_metrics.get("total_runs", 0)
    )

    st.write(
        "Successful Experiment Runs:",
        ml_metrics.get("successful_runs", 0)
    )

    # ======================================
    # INDIVIDUAL EXPERIMENT RUNS
    # ======================================

    st.divider()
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

        st.dataframe(
            runs_dataframe,
            use_container_width=True
        )

    else:

        st.info("No individual experiment runs found.")

    # ======================================
    # METRIC PERFORMANCE CHART
    # ======================================

    st.subheader("Metric Performance Across Runs")

    metric_values = {

        metric_name: [
            run.get("metrics", {}).get(metric_name)
            for run in runs
        ]

        for metric_name in metric_names

    }

    chart_dataframe = pd.DataFrame(metric_values)

    if not chart_dataframe.empty:

        st.line_chart(chart_dataframe)

    else:

        st.info("No metric comparison data available.")

    # ======================================
    # GENERATED METRIC PLOTS
    # ======================================

    st.divider()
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

            st.image(
                str(plot_path),
                caption=plot_name,
                use_container_width=True
            )

        else:

            st.info(f"Plot not found: {plot_name}")

    # ======================================
    # DOWNLOAD MODULE 3 REPORTS
    # ======================================

    st.divider()
    st.subheader("Download Module 3 Reports")

    col1, col2 = st.columns(2)

    with col1:

        if execution_result is not None:

            st.download_button(
                label="Download Execution Result",
                data=json.dumps(execution_result, indent=4),
                file_name="execution_result.json",
                mime="application/json"
            )

    with col2:

        st.download_button(
            label="Download ML Metrics",
            data=json.dumps(ml_metrics, indent=4),
            file_name="metrics.json",
            mime="application/json"
        )

else:

    st.warning(
        "ML metrics could not be loaded. "
        "Please verify the metrics.json path."
    )


# ==========================================
# MODULE 3 - EXECUTION LOGS DASHBOARD
# ==========================================

st.divider()
st.header("📋 Module 3 - Execution Logs Dashboard")

log_events = load_log_events(logs_file)

if log_events:

    st.caption(
        "Actual execution events generated by Module 3."
    )

    available_ids = sorted({

        str(event.get("paper_id") or "unknown")

        for event in log_events

    })

    selected_id = st.selectbox(
        "Filter logs by Paper ID",
        ["All"] + available_ids,
        index=available_ids.index("j-005") + 1
        if "j-005" in available_ids else 0
    )

    if selected_id == "All":

        filtered_events = log_events

    else:

        filtered_events = [

            event for event in log_events

            if str(event.get("paper_id") or "unknown") == selected_id

        ]

    # ======================================
    # LOG SUMMARY
    # ======================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total Events",
            len(filtered_events)
        )

    with col2:

        st.metric(
            "Successful Events",
            sum(
                1 for event in filtered_events
                if event.get("execution_status") == "success"
            )
        )

    with col3:

        st.metric(
            "Failed Events",
            sum(
                1 for event in filtered_events
                if event.get("execution_status") in ["error", "timeout"]
            )
        )

    # ======================================
    # EXECUTION EVENTS TABLE
    # ======================================

    st.subheader("Execution Events Table")

    log_dataframe = pd.DataFrame(filtered_events)

    st.dataframe(
        log_dataframe,
        use_container_width=True
    )

    # ======================================
    # EVENT TYPE ANALYSIS
    # ======================================

    st.subheader("Event Type Analysis")

    event_type_counts = pd.Series([
        event.get("event_type", "Unknown")
        for event in filtered_events
    ]).value_counts()

    if not event_type_counts.empty:

        st.bar_chart(event_type_counts)

    # ======================================
    # EXECUTION EVENT DETAILS
    # ======================================

    st.subheader("Execution Event Details")

    for event in filtered_events:

        with st.expander(
            f"{event.get('event_type', 'Unknown')} | "
            f"{event.get('execution_status', 'Unknown')} | "
            f"Attempt {event.get('attempt', 'N/A')} | "
            f"{event.get('paper_id', 'Unknown')}"
        ):

            st.json(event)

    # ======================================
    # DOWNLOAD LOGS
    # ======================================

    st.download_button(
        label="Download Execution Logs",
        data="\n".join(
            json.dumps(event)
            for event in filtered_events
        ),
        file_name="execution_logs.jsonl",
        mime="application/jsonl"
    )

else:

    st.info(
        "No Module 3 execution events found in execution_logs.jsonl."
    )


# ==========================================
# DOWNLOAD MODULE 5 REPORTS
# ==========================================

st.divider()
st.header("Download Module 5 Reports")

col1, col2 = st.columns(2)

with col1:

    if data is not None:

        st.download_button(
            label="Download Synthesis Report",
            data=json.dumps(data, indent=4),
            file_name="synthesis_report.json",
            mime="application/json"
        )

with col2:

    if evaluation is not None:

        st.download_button(
            label="Download Evaluation Report",
            data=json.dumps(evaluation, indent=4),
            file_name="evaluation_report.json",
            mime="application/json"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Powered Autonomous Discovery System | "
    "Module 3 + Module 4 + Module 5 Integration"
)