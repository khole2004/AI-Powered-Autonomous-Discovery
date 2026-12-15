import json
import time
from pathlib import Path

from src.sandbox.runner import run_code
from src.self_debug.error_parser import parse_error
from src.self_debug.llm_fixer import llm_fixer
from src.self_debug.reward import calculate_reward


def self_debug_loop(
    code,
    fixer=None,
    max_attempts=5,
    paper_id="unknown",
    timeout=30
):
    history = []
    Path("logs").mkdir(parents=True, exist_ok=True)

    total_reward = 0
    result = None
    status = "error"

    # Track resource usage across all attempts.
    resource_usage = {
        "peak_memory_bytes": 0,
        "peak_cpu_percent": 0.0,
        "resource_monitoring_available": False
    }

    # Store previously encountered errors.
    seen_errors = set()

    for attempt in range(1, max_attempts + 1):

        print(f"\nAttempt {attempt}")

        start_time = time.perf_counter()
        result = run_code(code, timeout=timeout)

        execution_time = round(
            time.perf_counter() - start_time, 4
        )

        output = result.get("output", "")
        error = result.get("error", "")

        if result.get("success") is True:
            status = "success"
        elif "timed out" in error.lower():
            status = "timeout"
        else:
            status = "error"

        # Read resource measurements from sandbox.
        attempt_memory = result.get("peak_memory_bytes")
        attempt_cpu = result.get("peak_cpu_percent")
        monitoring_available = result.get(
            "resource_monitoring_available", False
        )

        if isinstance(attempt_memory, (int, float)):
            resource_usage["peak_memory_bytes"] = max(
                resource_usage["peak_memory_bytes"],
                attempt_memory
            )

        if isinstance(attempt_cpu, (int, float)):
            resource_usage["peak_cpu_percent"] = max(
                resource_usage["peak_cpu_percent"],
                attempt_cpu
            )

        if monitoring_available:
            resource_usage["resource_monitoring_available"] = True

        attempt_resource_usage = {
            "peak_memory_bytes": attempt_memory,
            "peak_cpu_percent": attempt_cpu,
            "resource_monitoring_available": monitoring_available
        }

        error_text = error or output

        if status == "success":
            error_info = {
                "error_type": "None",
                "message": "",
                "line_number": None
            }
        else:
            error_info = parse_error(error_text)

        reward = calculate_reward(status, attempt - 1)
        total_reward += reward

        record = {
            "attempt": attempt,
            "state": error_info,
            "action": "run_code",
            "reward": reward,
            "status": status,
            "execution_time": execution_time,
            "resource_usage": attempt_resource_usage,
            "stop_reason": None
        }

        history.append(record)

        print("Status:", status)
        print("Reward:", reward)
        print("Execution Time:", execution_time, "seconds")
        print("Resource Usage:", attempt_resource_usage)

        if status == "success":
            print("Success!")
            break

        if status == "timeout":
            record["stop_reason"] = "Execution timed out."
            break

        if fixer is None:
            record["stop_reason"] = (
                "No code correction available."
            )
            print(record["stop_reason"])
            break

        # Identify the same error appearing again.
        error_key = (
            error_info.get("error_type", ""),
            error_info.get("message", ""),
            error_info.get("line_number")
        )

        if error_key in seen_errors:
            record["stop_reason"] = (
                "Repeated identical error detected. "
                "Stopping to avoid unnecessary attempts."
            )
            print(record["stop_reason"])
            break

        seen_errors.add(error_key)

        # Ask fixer to correct the code.
        corrected_code = fixer(code, error_info)

        if not corrected_code:
            record["stop_reason"] = (
                "Fixer could not correct the code."
            )
            print(record["stop_reason"])
            break

        # Stop if fixer returns unchanged code.
        if corrected_code == code:
            record["stop_reason"] = (
                "Fixer did not change the code. "
                "Stopping to avoid repeated execution."
            )
            print(record["stop_reason"])
            break

        code = corrected_code
        record["action"] = "correct_code"

    if result is None:
        return {
            "success": False,
            "output": "",
            "attempts": 0,
            "history": history,
            "total_reward": total_reward,
            "resource_usage": resource_usage,
            "final_result": None
        }

    # Add aggregated resource usage to final result.
    result["status"] = status
    result["attempts"] = len(history)
    result["resource_usage"] = resource_usage

    # Save self-debug history.
    with open(
        "logs/self_debug.jsonl",
        "a",
        encoding="utf-8"
    ) as file:
        for item in history:
            file.write(json.dumps(item) + "\n")

    return {
        "success": status == "success",
        "output": result.get("output", ""),
        "attempts": len(history),
        "history": history,
        "total_reward": total_reward,
        "resource_usage": resource_usage,
        "final_result": result
    }


def test_fixer(code, error_info):

    if error_info["error_type"] == "NameError":
        if "undefined_variable" in error_info["message"]:
            return code.replace(
                "undefined_variable",
                "10"
            )

    return None


if __name__ == "__main__":

    code = """
print("Hello"
"""

    result = self_debug_loop(
        code,
        fixer=llm_fixer,
        max_attempts=5,
        paper_id="syntax-error-test"
    )

    print("\nFinal Result:", result)