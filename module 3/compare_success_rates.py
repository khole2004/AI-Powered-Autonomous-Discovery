import json
from pathlib import Path

from src.sandbox.runner import run_code
from src.self_debug.loop import self_debug_loop
from src.self_debug.llm_fixer import llm_fixer


# Same test cases for both comparisons.
TEST_CASES = [
    {
        "name": "SyntaxError",
        "code": 'print("Hello"'
    },
    {
        "name": "NameError",
        "code": "print(undefined_variable)"
    },
    {
        "name": "ZeroDivisionError",
        "code": "print(10 / 0)"
    }
]


def compare_success_rates():
    baseline_successes = 0
    fixer_successes = 0
    results = []

    print("\nStarting success-rate comparison...")
    print("-" * 50)

    for index, test in enumerate(TEST_CASES, start=1):
        name = test["name"]
        code = test["code"]

        print(f"\nTest {index}: {name}")

        # Baseline: execute without automatic fixing.
        baseline = run_code(code, timeout=15)
        baseline_success = baseline.get("success", False)

        if baseline_success:
            baseline_successes += 1

        # With fixer: allow up to five debugging attempts.
        fixed = self_debug_loop(
            code,
            fixer=llm_fixer,
            max_attempts=5,
            paper_id=f"comparison-{index}",
            timeout=15
        )

        fixer_success = fixed.get("success", False)

        if fixer_success:
            fixer_successes += 1

        results.append({
            "test_name": name,
            "baseline_success": baseline_success,
            "fixer_success": fixer_success,
            "fixer_attempts": fixed.get("attempts", 0)
        })

        print("Without fixer:", baseline_success)
        print("With fixer:", fixer_success)

    total = len(TEST_CASES)

    baseline_rate = round(
        baseline_successes / total * 100, 2
    )

    fixer_rate = round(
        fixer_successes / total * 100, 2
    )

    report = {
        "total_tests": total,
        "baseline_successes": baseline_successes,
        "fixer_successes": fixer_successes,
        "baseline_success_rate_percent": baseline_rate,
        "fixer_success_rate_percent": fixer_rate,
        "improvement_percentage_points": round(
            fixer_rate - baseline_rate, 2
        ),
        "results": results
    }

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "success_rate_comparison.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 50)
    print("SUCCESS-RATE COMPARISON")
    print("=" * 50)
    print(f"Total tests: {total}")
    print(f"Without fixer: {baseline_rate}%")
    print(f"With fixer: {fixer_rate}%")
    print(
        "Improvement: "
        f"{report['improvement_percentage_points']} percentage points"
    )
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    compare_success_rates()