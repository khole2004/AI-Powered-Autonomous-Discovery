from src.self_debug.loop import self_debug_loop


def demo_fixer(code, error):

    if error["error_type"] == "NameError":
        return code.replace("undefined_variable", "5")

    return None


def test_self_debug_loop():

    code = "print(undefined_variable)"

    result = self_debug_loop(
        code,
        fixer=demo_fixer,
        max_attempts=5
    )

    assert result["success"] is True
    assert result["output"].strip() == "5"
    assert result["attempts"] == 2