import json
import time
import re
from pathlib import Path

from src.self_debug.loop import self_debug_loop
from src.self_debug.llm_fixer import llm_fixer
from src.log_event import create_log_event, save_log_event

from src.ml_experiment_runner import run_ml_experiments
from src.ml_metrics import save_ml_metrics


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "inputs" / "code_job.json"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "execution_result.json"

LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "execution_logs.jsonl"


def execute_job():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        job = json.load(file)

    job_id = job["job_id"]
    paper_id = job.get("paper_id", job_id)
    hypothesis_id = job.get("hypothesis_id")

    code = job["code"]
    timeout = job.get("timeout_s", 30)

    start_time = time.perf_counter()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    is_ml_experiment = (
        job.get("job_type") == "ml_experiment"
        or bool(
            re.search(
                r"^\s*def\s+run_experiment\s*\(",
                code,
                re.MULTILINE
            )
        )
    )

    metrics = {}
    artifacts = []
    history = []
    resource_usage = {}

    if is_ml_experiment:

        print("\nRunning ML experiments...")

        seeds = job.get("seeds", [42, 43, 44])

        result = run_ml_experiments(
            code,
            seeds=seeds,
            timeout=timeout
        )

        resource_usage = result.get("resource_usage", {})

        runs = result.get("runs", [])

        if runs:

            report, artifact_paths = save_ml_metrics(
                job_id=job_id,
                paper_id=paper_id,
                hypothesis_id=hypothesis_id,
                runs=runs,
                output_dir=str(OUTPUT_DIR),
                resource_usage=resource_usage
            )

            metrics = dict(report["metrics"])
            metrics["summary"] = report["summary"]
            metrics["runs"] = report["runs"]

            metrics["comparison_metadata"] = (
                report["comparison_metadata"]
            )

            metrics["total_runs"] = report["total_runs"]
            metrics["successful_runs"] = (
                report["successful_runs"]
            )

            metrics["sample_sizes"] = [
                run.get("sample_size")
                for run in runs
            ]

            metrics["hypothesis_id"] = hypothesis_id
            metrics["resource_usage"] = resource_usage

            artifacts = [
                Path(path).resolve().relative_to(
                    BASE_DIR.resolve()
                ).as_posix()
                for path in artifact_paths
            ]

            for index, run in enumerate(runs, start=1):

                run_status = run.get(
                    "execution_status",
                    "unknown"
                )

                event = create_log_event(
                    paper_id=paper_id,
                    execution_status=run_status,
                    attempt=index,
                    execution_time=run.get(
                        "execution_time", 0.0
                    ),
                    reward=0.0,
                    cost=0.0,
                    llm_input_tokens=0,
                    llm_output_tokens=0,
                    cost_status="not_calculated",
                    details={
                        "job_id": job_id,
                        "hypothesis_id": hypothesis_id,
                        "run_id": run.get("run_id"),
                        "seed": run.get("seed"),
                        "metrics": run.get("metrics", {}),
                        "sample_size": run.get("sample_size"),
                        "resource_usage": resource_usage,
                        "comparison_metadata": {
                            key: value
                            for key, value in run.items()
                            if key in (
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
                        }
                    },
                    event_type="ml_experiment"
                )

                save_log_event(event, LOG_FILE)

                history.append({
                    **run,
                    "status": run_status
                })

            successful_count = report["successful_runs"]

            if successful_count == len(runs):
                status = "success"
                stderr = ""
                exit_code = 0

            elif successful_count > 0:
                status = "partial"
                stderr = result.get(
                    "error",
                    "Some experiment runs failed."
                )
                exit_code = 1

            else:
                status = "error"
                stderr = result.get(
                    "error",
                    "All experiment runs failed."
                )
                exit_code = 1

            attempts = len(runs)

        else:

            status = "error"
            stderr = result.get(
                "error",
                "Experiment execution failed."
            )
            exit_code = None
            attempts = 1

        stdout = result.get("output", "")

    else:

        result = self_debug_loop(
            code,
            fixer=llm_fixer,
            max_attempts=5,
            paper_id=paper_id,
            timeout=timeout
        )

        final_result = result.get("final_result") or {}

        resource_usage = result.get(
            "resource_usage",
            {}
        )

        for attempt_data in result.get("history", []):

            attempt_resource_usage = attempt_data.get(
                "resource_usage",
                {}
            )

            event = create_log_event(
                paper_id=paper_id,
                execution_status=attempt_data.get(
                    "status", "unknown"
                ),
                attempt=attempt_data.get("attempt", 1),
                execution_time=attempt_data.get(
                    "execution_time", 0.0
                ),
                reward=attempt_data.get("reward", 0.0),
                cost=0.0,
                llm_input_tokens=0,
                llm_output_tokens=0,
                cost_status="not_calculated",
                details={
                    "job_id": job_id,
                    "hypothesis_id": hypothesis_id,
                    "action": attempt_data.get("action"),
                    "state": attempt_data.get("state", {}),
                    "stop_reason": attempt_data.get(
                        "stop_reason"
                    ),
                    "resource_usage": attempt_resource_usage
                },
                event_type="execution_attempt"
            )

            save_log_event(event, LOG_FILE)

        if result["success"]:
            status = "success"

        elif final_result.get("status") == "timeout":
            status = "timeout"

        else:
            status = "error"

        stdout = result.get("output", "")
        stderr = final_result.get("error", "")
        exit_code = final_result.get("return_code")
        attempts = result["attempts"]
        history = result["history"]

    duration = round(
        time.perf_counter() - start_time,
        3
    )

    execution_result = {
        "job_id": job_id,
        "paper_id": paper_id,
        "hypothesis_id": hypothesis_id,
        "status": status,
        "stdout": stdout,
        "stderr": stderr,
        "exit_code": exit_code,
        "duration_s": duration,
        "attempts": attempts,
        "total_reward": (
            result.get("total_reward", 0.0)
            if not is_ml_experiment
            else 0.0
        ),
        "resource_usage": resource_usage,
        "history": history,
        "metrics": metrics,
        "artifacts": artifacts
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            execution_result,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nExecution completed!")
    print(json.dumps(execution_result, indent=4))

    print(f"\nSaved output to: {OUTPUT_FILE}")
    print(f"Execution logs saved to: {LOG_FILE}")


if __name__ == "__main__":
    execute_job()