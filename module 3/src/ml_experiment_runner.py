import json
import random
import time

from src.sandbox.runner import run_code

RESULT_PREFIX = "ML_EXPERIMENT_RESULT:"


def run_ml_experiments(code, seeds=None, timeout=120):

    if seeds is None:
        seeds = [42, 43, 44]

    if not isinstance(seeds, list) or not seeds:
        raise ValueError("Seeds must be a non-empty list.")

    if any(
        not isinstance(seed, int) or isinstance(seed, bool)
        for seed in seeds
    ):
        raise ValueError("Every seed must be an integer.")

    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique.")

    if not isinstance(code, str) or not code.strip():
        raise ValueError("Experiment code cannot be empty.")

    wrapper = f'''
import json
import random
import time
import numpy as np

USER_CODE = {code!r}

namespace = {{"__name__": "__main__"}}

exec(compile(USER_CODE, "<ml_experiment>", "exec"), namespace)

experiment = namespace.get("run_experiment")

if not callable(experiment):
    raise ValueError(
        "Submitted code must define run_experiment(seed)."
    )

seeds = {seeds!r}

for index, seed in enumerate(seeds, start=1):

    record = {{
        "run_id": f"run-{{index:02d}}-seed-{{seed}}",
        "seed": seed,
        "execution_status": "error"
    }}

    start_time = time.perf_counter()

    try:
        random.seed(seed)
        np.random.seed(seed)

        result = experiment(seed)

        if not isinstance(result, dict):
            raise ValueError(
                "Experiment result must be a dictionary."
            )

        metrics = result.get("metrics")
        sample_size = result.get("sample_size")

        if not isinstance(metrics, dict) or not metrics:
            raise ValueError(
                "Valid metrics dictionary is required."
            )

        if (
            not isinstance(sample_size, int)
            or isinstance(sample_size, bool)
            or sample_size <= 0
        ):
            raise ValueError(
                "sample_size must be a positive integer."
            )

        for name, value in metrics.items():

            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not np.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid metric value: {{name}}"
                )

        for key, value in result.items():
            if key not in ("metrics", "sample_size"):
                record[key] = value

        record["metrics"] = metrics
        record["sample_size"] = sample_size
        record["execution_status"] = "success"

    except Exception as exc:
        record["error"] = str(exc)

    finally:
        record["execution_time"] = round(
            time.perf_counter() - start_time,
            4
        )

    print(
        "{RESULT_PREFIX}" +
        json.dumps(record, allow_nan=False)
    )
'''

    execution = run_code(wrapper, timeout=timeout)

    # Docker resource measurements cover the entire experiment.
    resource_usage = {
        "peak_memory_bytes": execution.get("peak_memory_bytes"),
        "peak_cpu_percent": execution.get("peak_cpu_percent"),
        "resource_monitoring_available": execution.get(
            "resource_monitoring_available",
            False
        )
    }

    if not execution.get("success"):
        return {
            "success": False,
            "runs": [],
            "resource_usage": resource_usage,
            "error": execution.get(
                "error",
                "Experiment execution failed."
            ),
            "output": execution.get("output", "")
        }

    runs = []

    for line in execution.get("output", "").splitlines():

        if not line.startswith(RESULT_PREFIX):
            continue

        try:
            record = json.loads(
                line[len(RESULT_PREFIX):]
            )
            runs.append(record)

        except json.JSONDecodeError:
            return {
                "success": False,
                "runs": runs,
                "resource_usage": resource_usage,
                "error": "Invalid JSON experiment result.",
                "output": execution.get("output", "")
            }

    if len(runs) != len(seeds):
        return {
            "success": False,
            "runs": runs,
            "resource_usage": resource_usage,
            "error": "Some experiment runs did not return results.",
            "output": execution.get("output", "")
        }

    successful_runs = sum(
        run.get("execution_status") == "success"
        for run in runs
    )

    return {
        "success": successful_runs > 0,
        "runs": runs,
        "successful_runs": successful_runs,
        "total_runs": len(runs),
        "resource_usage": resource_usage,
        "error": (
            ""
            if successful_runs == len(runs)
            else "One or more experiment runs failed."
        ),
        "output": execution.get("output", "")
    }