import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add the main project folder to Python's import path.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.sandbox.runner import run_code


def run_test(job_name, code):
    print(f"Starting {job_name}")

    result = run_code(
        code,
        timeout=30
    )

    return job_name, result


if __name__ == "__main__":

    jobs = [
        (
            "Job 1",
            "print('Concurrent job 1 completed')"
        ),
        (
            "Job 2",
            "print('Concurrent job 2 completed')"
        ),
        (
            "Job 3",
            "print('Concurrent job 3 completed')"
        )
    ]

    print("\nStarting 3 concurrent sandbox jobs...\n")

    results = []

    with ThreadPoolExecutor(max_workers=3) as executor:

        futures = [
            executor.submit(run_test, name, code)
            for name, code in jobs
        ]

        for future in as_completed(futures):
            job_name, result = future.result()
            results.append((job_name, result))

    print("\n========== CONCURRENT TEST RESULTS ==========\n")

    all_successful = True

    for job_name, result in sorted(results):

        print(job_name)
        print("Success:", result.get("success"))
        print("Output:", result.get("output", "").strip())
        print("Error:", result.get("error", ""))
        print("--------------------------------------------")

        if not result.get("success"):
            all_successful = False

    if all_successful and len(results) == 3:
        print("\nPASS: All 3 jobs completed successfully.")
    else:
        print("\nFAIL: One or more jobs did not complete.")