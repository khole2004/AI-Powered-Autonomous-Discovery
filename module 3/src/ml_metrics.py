import json
import re
import math
from pathlib import Path
from statistics import mean, pstdev


COMPARISON_FIELDS = (
    "model",
    "model_name",
    "model_id",
    "group",
    "group_name",
    "group_id",
    "group_a",
    "group_b",
    "comparison_id",
    "comparison_type",
    "paired",
    "pairing_id"
)


def save_ml_metrics(
    job_id,
    runs,
    output_dir="outputs",
    paper_id=None,
    hypothesis_id=None,
    resource_usage=None
):

    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("Valid job_id is required.")

    if paper_id is not None:
        if not isinstance(paper_id, str) or not paper_id.strip():
            raise ValueError("Invalid paper_id.")

    if hypothesis_id is not None:
        if (
            not isinstance(hypothesis_id, str)
            or not hypothesis_id.strip()
        ):
            raise ValueError("Invalid hypothesis_id.")

    if resource_usage is not None and not isinstance(
        resource_usage, dict
    ):
        raise ValueError("resource_usage must be a dictionary.")

    if not isinstance(runs, list) or not runs:
        raise ValueError("At least one run is required.")

    output_path = Path(output_dir) / job_id
    output_path.mkdir(parents=True, exist_ok=True)

    normalized_runs = []
    seen_run_ids = set()

    for index, original_run in enumerate(runs, start=1):

        if not isinstance(original_run, dict):
            raise ValueError("Each run must be a dictionary.")

        run = dict(original_run)

        metrics = run.get("metrics", {})

        if not isinstance(metrics, dict):
            raise ValueError("Invalid metrics dictionary.")

        run_id = run.get(
            "run_id",
            f"{job_id}-run-{index:02d}"
        )

        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Every run needs a valid run_id.")

        if run_id in seen_run_ids:
            raise ValueError("Duplicate run_id detected.")

        seen_run_ids.add(run_id)
        run["run_id"] = run_id

        status = run.get(
            "execution_status",
            run.get("status")
        )

        if status is None:
            status = "success" if metrics else "unknown"

        run["execution_status"] = status

        normalized_runs.append(run)

    successful_runs = [
        run for run in normalized_runs
        if run["execution_status"] == "success"
    ]

    metric_names = set()

    for run in successful_runs:
        metric_names.update(run["metrics"].keys())

    summary = {}

    for metric in sorted(metric_names):

        values = []

        for run in successful_runs:

            value = run["metrics"].get(metric)

            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                values.append(value)

        if values:
            summary[metric] = {
                "mean": round(mean(values), 4),
                "std": round(pstdev(values), 4),
                "values": values,
                "successful_runs": len(values)
            }

    metric_values = {
        metric: data["values"]
        for metric, data in summary.items()
    }

    # Preserve group and comparison associations.
    comparison_metadata = []

    for run in normalized_runs:

        comparison = {
            "run_id": run["run_id"]
        }

        for field in COMPARISON_FIELDS:
            if field in run:
                comparison[field] = run[field]

        if len(comparison) > 1:
            comparison_metadata.append(comparison)

    metrics_file = output_path / "metrics.json"
    artifacts = [str(metrics_file)]

    if summary:

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            for metric, data in summary.items():

                values = data["values"]

                plt.figure(figsize=(8, 5))

                plt.plot(
                    range(1, len(values) + 1),
                    values,
                    marker="o"
                )

                plt.axhline(
                    data["mean"],
                    linestyle="--",
                    label="Mean"
                )

                plt.title(f"{metric} across ML runs")
                plt.xlabel("Training run")
                plt.ylabel(metric)
                plt.grid(True)
                plt.legend()

                safe_name = re.sub(
                    r"[^a-zA-Z0-9_-]+",
                    "_",
                    metric
                )

                plot_file = (
                    output_path /
                    f"metrics_{safe_name}.png"
                )

                plt.savefig(plot_file, bbox_inches="tight")
                plt.close()

                artifacts.append(str(plot_file))

        except ImportError:
            print(
                "Matplotlib unavailable. "
                "Metrics saved without plots."
            )

    report = {
        "job_id": job_id,
        "paper_id": paper_id,
        "hypothesis_id": hypothesis_id,
        "schema_version": "module3-ml-metrics-v2",
        "total_runs": len(normalized_runs),
        "successful_runs": len(successful_runs),
        "runs": normalized_runs,
        "metrics": metric_values,
        "summary": summary,
        "comparison_metadata": comparison_metadata,
        "resource_usage": resource_usage or {},
        "artifacts": artifacts
    }

    with metrics_file.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return report, artifacts