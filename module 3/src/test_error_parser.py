from src.self_debug.error_parser import parse_error


def test_parse_zero_division_error():

    error = """
    Traceback (most recent call last):
      File "main.py", line 2, in <module>
        print(10 / 0)
    ZeroDivisionError: division by zero
    """

    result = parse_error(error)

    assert result["error_type"] == "ZeroDivisionError"
    assert result["line_number"] == 2
    assert "division by zero" in result["message"]


def test_parse_name_error():

    error = "NameError: name 'x' is not defined"

    result = parse_error(error)

    assert result["error_type"] == "NameError"


def test_empty_error():

    result = parse_error("")

    assert result["error_type"] == "Unknown"
    assert result["line_number"] is None


def test_unknown_error():

    result = parse_error("Something went wrong")

    assert result["error_type"] == "Unknown"