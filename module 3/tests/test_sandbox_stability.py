import sys
from pathlib import Path

# Locate the main project folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.sandbox.runner import run_code


def main():

    total_runs = 5
    successful_runs = 0

    print("\nStarting sandbox stability test...")
    print(f"Total executions: {total_runs}\n")

    for run_number in range(1, total_runs + 1):

        print(f"Running test {run_number}...")

        code = (
            f"print('Stability test {run_number} passed')"
        )

        result = run_code(code, timeout=30)

        if (
            result.get("success") is True
            and result.get("output", "").strip()
            == f"Stability test {run_number} passed"
        ):
            successful_runs += 1
            print("Status: PASS")
        else:
            print("Status: FAIL")
            print("Error:", result.get("error", "Unknown error"))

        print("-" * 40)

    print("\n========== STABILITY TEST SUMMARY ==========")
    print("Total runs:", total_runs)
    print("Successful runs:", successful_runs)
    print("Failed runs:", total_runs - successful_runs)

    if successful_runs == total_runs:
        print("\nPASS: Sandbox remained stable across all executions.")
    else:
        print("\nFAIL: Sandbox stability needs investigation.")


if __name__ == "__main__":
    main()