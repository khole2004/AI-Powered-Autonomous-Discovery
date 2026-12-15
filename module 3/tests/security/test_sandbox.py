from src.sandbox.policies import (
    MEMORY_LIMIT,
    CPU_LIMIT,
    PID_LIMIT,
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
    MAX_ATTEMPTS,
    NETWORK_MODE,
    READ_ONLY,
    DROP_CAPABILITIES,
    SECURITY_OPTIONS,
)


def test_memory_limit():
    assert MEMORY_LIMIT == "512m"


def test_cpu_limit():
    assert CPU_LIMIT == 1.0


def test_pid_limit():
    assert PID_LIMIT == 64


def test_timeout_limits():
    assert DEFAULT_TIMEOUT == 30
    assert MAX_TIMEOUT == 120


def test_max_attempts():
    assert MAX_ATTEMPTS == 5


def test_network_disabled():
    assert NETWORK_MODE == "none"


def test_read_only_filesystem():
    assert READ_ONLY is True


def test_capabilities_dropped():
    assert DROP_CAPABILITIES == ["ALL"]


def test_security_options():
    assert "no-new-privileges:true" in SECURITY_OPTIONS