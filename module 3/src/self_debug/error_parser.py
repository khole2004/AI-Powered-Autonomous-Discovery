import re


def parse_error(error_message):

    # Check whether error message is empty
    if not error_message:
        return {
            "error_type": "Unknown",
            "message": "No error message provided",
            "line_number": None
        }

    # Find error type
    error_match = re.search(
        r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):",
        error_message
    )

    error_type = (
        error_match.group(1)
        if error_match
        else "Unknown"
    )

    # Extract line number
    line_match = re.search(
        r'line (\d+)',
        error_message
    )

    line_number = (
        int(line_match.group(1))
        if line_match
        else None
    )

    # Extract error description
    message = error_message.strip().splitlines()[-1]

    return {
        "error_type": error_type,
        "message": message,
        "line_number": line_number
    }


if __name__ == "__main__":

    test_error = """
    Traceback (most recent call last):
      File "main.py", line 2, in <module>
        print(10 / 0)
    ZeroDivisionError: division by zero
    """

    result = parse_error(test_error)

    print("Error Report:")
    print(result)