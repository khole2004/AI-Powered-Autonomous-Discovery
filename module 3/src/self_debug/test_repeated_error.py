import sys
from pathlib import Path

# Add the main project folder to Python's import path.
PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from src.self_debug.loop import self_debug_loop


def repeat_same_error_fixer(code, error_info):
    """
    Add a harmless comment without fixing the original error.
    This helps test repeated-error detection.
    """
    return code + "\n# harmless comment"


def main():
    # Intentionally broken Python code.
    code = 'print("Hello"'

    # Run the self-debug loop.
    result = self_debug_loop(
        code,
        fixer=repeat_same_error_fixer,
        max_attempts=5,
        paper_id="repeated-error-test"
    )

    # Display test results.
    print("\nREPEATED ERROR TEST RESULT")
    print("Success:", result["success"])
    print("Attempts:", result["attempts"])
    print("Total reward:", result["total_reward"])

    for item in result["history"]:
        print("Attempt:", item["attempt"])
        print("Status:", item["status"])
        print("Stop reason:", item["stop_reason"])


if __name__ == "__main__":
    main()