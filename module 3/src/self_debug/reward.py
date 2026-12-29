def calculate_reward(
    status,
    retries=0,
    policy_violation=False
):
    """
    Calculate reward for a code execution attempt.

    Success: +1
    Each retry: -0.1
    Timeout: -1
    Policy violation: -1
    """

    if policy_violation:
        return -1.0

    if status == "timeout":
        return -1.0

    if status == "success":
        reward = 1.0 - (0.1 * retries)
        return round(reward, 2)

    return -0.1 * (retries + 1)


if __name__ == "__main__":

    print("Test 1: Successful execution")
    print(calculate_reward("success", retries=0))

    print("\nTest 2: Success after 2 retries")
    print(calculate_reward("success", retries=2))

    print("\nTest 3: Execution timeout")
    print(calculate_reward("timeout"))

    print("\nTest 4: Security violation")
    print(calculate_reward(
        "error",
        policy_violation=True
    ))