from src.self_debug.reward import calculate_reward


def test_success_reward():
    assert calculate_reward("success", retries=0) == 1.0


def test_retry_reward():
    assert calculate_reward("success", retries=2) == 0.8


def test_timeout_reward():
    assert calculate_reward("timeout") == -1.0


def test_policy_violation():
    assert calculate_reward(
        "error",
        policy_violation=True
    ) == -1.0