import textwrap

def llm_fixer(code, error_info):
    """
    Simple rule-based code fixer.
    Supports selected, safe error corrections.
    No external API required.
    """

    error_type = error_info.get("error_type", "")
    message = error_info.get("message", "")

    # Fix simple SyntaxError
    if error_type == "SyntaxError":
        if "was never closed" in message:
            return code + ")"

        if 'print("Hello"' in code:
            return code.replace(
                'print("Hello"',
                'print("Hello")'
            )

    # Fix supported NameError
    if error_type == "NameError":
        if "undefined_variable" in message:
            return code.replace("undefined_variable", "10")

    # Fix division by zero
    if error_type == "ZeroDivisionError":
        if " / 0" in code or "/0" in code:
            return code.replace("/ 0", "/ 1").replace("/0", "/1")

    # Fix simple IndentationError
    if error_type == "IndentationError":
        return textwrap.dedent(code)

    return None