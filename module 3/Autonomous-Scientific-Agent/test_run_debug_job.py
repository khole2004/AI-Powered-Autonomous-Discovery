import sys
from pathlib import Path

# Locate the main project folder.
# Move one level up from the nested test folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Add the main project folder to Python's import path.
sys.path.insert(0, str(PROJECT_DIR))

import run_job

# Use separate test input.
run_job.INPUT_FILE = (
    PROJECT_DIR / "inputs" / "debug_test.json"
)

# Preserve original ML output.
run_job.OUTPUT_FILE = (
    PROJECT_DIR / "outputs" / "debug_test_execution_result.json"
)

# Save logs separately.
run_job.LOG_FILE = (
    PROJECT_DIR / "logs" / "debug_test_execution_logs.jsonl"
)

# Execute the test job.
if __name__ == "__main__":
    run_job.execute_job()