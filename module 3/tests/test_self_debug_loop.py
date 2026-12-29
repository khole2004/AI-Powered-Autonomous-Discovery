from unittest.mock import patch

from src.self_debug.loop import self_debug_loop


def make_error_result():
    return {
        "success": False,
        "output": "",
        "error": "SyntaxError: invalid syntax"
    }


def make_success_result():
    return {
        "success": True,
        "output": "Hello",
        "error": "",
        "return_code": 0
    }


@patch("src.self_debug.loop.run_code")
def test_successful_execution(mock_run):
    mock_run.return_value = make_success_result()

    result = self_debug_loop(
        "print('Hello')",
        fixer=None,
        max_attempts=5,
        paper_id="test-success"
    )

    assert result["success"] is True
    assert result["attempts"] == 1
    assert result["history"][0]["status"] == "success"


@patch("src.self_debug.loop.parse_error")
@patch("src.self_debug.loop.run_code")
def test_fixer_corrects_error(mock_run, mock_parse):
    mock_run.side_effect = [
        make_error_result(),
        make_success_result()
    ]

    mock_parse.return_value = {
        "error_type": "SyntaxError",
        "message": "SyntaxError: invalid syntax",
        "line_number": 1
    }

    def fixer(code, error_info):
        return "print('Hello')"

    result = self_debug_loop(
        "print('Hello'",
        fixer=fixer,
        max_attempts=5,
        paper_id="test-fixer"
    )

    assert result["success"] is True
    assert result["attempts"] == 2
    assert result["history"][0]["action"] == "correct_code"
    assert result["history"][1]["status"] == "success"


@patch("src.self_debug.loop.parse_error")
@patch("src.self_debug.loop.run_code")
def test_repeated_error_stops_loop(mock_run, mock_parse):
    mock_run.return_value = make_error_result()

    mock_parse.return_value = {
        "error_type": "SyntaxError",
        "message": "Same syntax error",
        "line_number": 1
    }

    def fixer(code, error_info):
        return code + "\n# changed"

    result = self_debug_loop(
        "invalid code",
        fixer=fixer,
        max_attempts=5,
        paper_id="test-repeated-error"
    )

    assert result["success"] is False
    assert result["attempts"] == 2
    assert "Repeated identical error" in (
        result["history"][-1]["stop_reason"]
    )


@patch("src.self_debug.loop.parse_error")
@patch("src.self_debug.loop.run_code")
def test_no_fixer_stops_loop(mock_run, mock_parse):
    mock_run.return_value = make_error_result()

    mock_parse.return_value = {
        "error_type": "SyntaxError",
        "message": "Invalid syntax",
        "line_number": 1
    }

    result = self_debug_loop(
        "invalid code",
        fixer=None,
        max_attempts=5,
        paper_id="test-no-fixer"
    )

    assert result["success"] is False
    assert result["attempts"] == 1
    assert "No code correction available" in (
        result["history"][0]["stop_reason"]
    )


@patch("src.self_debug.loop.parse_error")
@patch("src.self_debug.loop.run_code")
def test_retry_limit_is_respected(mock_run, mock_parse):
    mock_run.return_value = make_error_result()

    mock_parse.side_effect = [
        {
            "error_type": "SyntaxError",
            "message": f"Error number {number}",
            "line_number": number
        }
        for number in range(1, 6)
    ]

    def fixer(code, error_info):
        return code + "\n# another change"

    result = self_debug_loop(
        "invalid code",
        fixer=fixer,
        max_attempts=5,
        paper_id="test-retry-limit"
    )

    assert result["success"] is False
    assert result["attempts"] == 5
    assert mock_run.call_count == 5