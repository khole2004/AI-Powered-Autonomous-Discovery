from unittest.mock import patch, MagicMock
import subprocess

from src.sandbox.runner import run_code, parse_memory_bytes


def test_empty_code():
    result = run_code("")

    assert result["success"] is False
    assert result["error"] == "No Python code provided."


def test_invalid_code_input():
    result = run_code(None)

    assert result["success"] is False
    assert result["error"] == "No Python code provided."


def test_invalid_timeout():
    result = run_code("print(5)", timeout="abc")

    assert result["success"] is False
    assert result["error"] == "Timeout must be a number."


def test_timeout_out_of_range():
    result = run_code("print(5)", timeout=200)

    assert result["success"] is False
    assert "Timeout must be between" in result["error"]


@patch("src.sandbox.runner.threading.Thread")
@patch("src.sandbox.runner.subprocess.run")
def test_successful_execution(mock_run, mock_thread):

    mock_thread.return_value.is_alive.return_value = False

    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "5"
    mock_result.stderr = ""

    mock_run.return_value = mock_result

    result = run_code("print(5)")

    assert result["success"] is True
    assert result["output"] == "5"
    assert result["return_code"] == 0

    assert "peak_memory_bytes" in result
    assert "peak_cpu_percent" in result
    assert "resource_monitoring_available" in result


@patch("src.sandbox.runner.threading.Thread")
@patch("src.sandbox.runner.subprocess.run")
def test_execution_failure(mock_run, mock_thread):

    mock_thread.return_value.is_alive.return_value = False

    mock_result = MagicMock()
    mock_result.returncode = 1
    mock_result.stdout = ""
    mock_result.stderr = "Execution failed"

    mock_run.return_value = mock_result

    result = run_code("print(5)")

    assert result["success"] is False
    assert result["error"] == "Execution failed"
    assert result["return_code"] == 1


@patch("src.sandbox.runner.threading.Thread")
@patch("src.sandbox.runner.subprocess.run")
def test_docker_not_found(mock_run, mock_thread):

    mock_thread.return_value.is_alive.return_value = False
    mock_run.side_effect = FileNotFoundError

    result = run_code("print(5)")

    assert result["success"] is False
    assert result["error"] == "Docker command not found."


@patch("src.sandbox.runner.threading.Thread")
@patch("src.sandbox.runner.subprocess.run")
def test_execution_timeout(mock_run, mock_thread):

    mock_thread.return_value.is_alive.return_value = False

    mock_run.side_effect = subprocess.TimeoutExpired(
        cmd="docker run",
        timeout=30
    )

    result = run_code("print(5)")

    assert result["success"] is False
    assert result["error"] == "Execution timed out."


def test_parse_memory_bytes():

    assert parse_memory_bytes("100MiB") == 104857600
    assert parse_memory_bytes("1GiB") == 1073741824
    assert parse_memory_bytes("500MB") == 500000000
    assert parse_memory_bytes("invalid") is None


def test_resource_monitoring_fields_exist():

    with patch(
        "src.sandbox.runner.threading.Thread"
    ) as mock_thread:

        mock_thread.return_value.is_alive.return_value = False

        with patch(
            "src.sandbox.runner.subprocess.run"
        ) as mock_run:

            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = "Hello"
            mock_result.stderr = ""

            mock_run.return_value = mock_result

            result = run_code("print('Hello')")

            assert result["success"] is True
            assert result["peak_memory_bytes"] is None
            assert result["peak_cpu_percent"] is None
            assert result["resource_monitoring_available"] is False