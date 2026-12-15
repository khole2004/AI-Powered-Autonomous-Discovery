import subprocess
from types import SimpleNamespace

import pytest

from src.sandbox import runner


def test_container_removed_after_successful_execution(monkeypatch):
    """
    Verify that Docker removes the sandbox container
    after successful execution.
    """

    container_name = "sandbox-cleanup-test"

    # Give the container a predictable name.
    monkeypatch.setattr(
        runner.uuid,
        "uuid4",
        lambda: SimpleNamespace(hex="cleanup-test-1234")
    )

    # Check whether Docker is available.
    try:
        docker_check = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=10
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pytest.skip("Docker is not available.")

    if docker_check.returncode != 0:
        pytest.skip("Docker is not running.")

    # Execute a simple Python program.
    result = runner.run_code(
        "print('Cleanup test passed')",
        timeout=15
    )

    assert result["success"] is True
    assert result["output"].strip() == "Cleanup test passed"

    # Check whether the container still exists.
    inspect_result = subprocess.run(
        ["docker", "inspect", container_name],
        capture_output=True,
        text=True
    )

    assert inspect_result.returncode != 0, (
        "Sandbox container was not removed after execution."
    )