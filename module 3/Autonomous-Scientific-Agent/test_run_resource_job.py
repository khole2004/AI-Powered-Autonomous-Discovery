import sys
from pathlib import Path

# Locate the main project folder.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Add project folder to Python import path.
sys.path.insert(0, str(PROJECT_DIR))

import run_job

# Use separate resource test input.
run_job.INPUT_FILE = (
    PROJECT_DIR / "inputs" / "resource_test.json"
)

# Save resource test output separately.
run_job.OUTPUT_FILE = (
    PROJECT_DIR / "outputs" / "resource_test_execution_result.json"
)

# Save resource test logs separately.
run_job.LOG_FILE = (
    PROJECT_DIR / "logs" / "resource_test_execution_logs.jsonl"
)

# Execute resource monitoring test.
if __name__ == "__main__":
    run_job.execute_job()