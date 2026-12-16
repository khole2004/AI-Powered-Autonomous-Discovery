import tempfile
from pathlib import Path

from src.sandbox.runner import run_code


def test_container_cannot_access_internet():

    code = """
import urllib.request

try:
    urllib.request.urlopen(
        "https://example.com",
        timeout=3
    )
    print("NETWORK_ALLOWED")

except Exception:
    print("NETWORK_BLOCKED")
"""

    # Increased Docker execution timeout from 10 to 30 seconds.
    result = run_code(code, timeout=30)

    print("DOCKER RESULT:", result)

    assert result["success"] is True
    assert "NETWORK_BLOCKED" in result["output"]
    assert "NETWORK_ALLOWED" not in result["output"]


def test_container_cannot_read_host_file():

    with tempfile.TemporaryDirectory() as host_dir:

        host_file = Path(host_dir) / "host_secret.txt"

        host_file.write_text(
            "HOST_SECRET_12345",
            encoding="utf-8"
        )

        code = f"""
from pathlib import Path

host_file = Path({str(host_file)!r})

try:
    content = host_file.read_text()
    print("HOST_FILE_READ:", content)

except OSError:
    print("HOST_FILE_BLOCKED")
"""

        result = run_code(code, timeout=10)

        print("HOST FILE TEST RESULT:", result)

        assert result["success"] is True
        assert "HOST_FILE_BLOCKED" in result["output"]
        assert "HOST_SECRET_12345" not in result["output"]


def test_container_cannot_write_to_workspace():

    code = """
from pathlib import Path

try:
    Path("/workspace/unauthorized.txt").write_text(
        "UNAUTHORIZED_WRITE"
    )
    print("WRITE_ALLOWED")

except OSError:
    print("WRITE_BLOCKED")
"""

    result = run_code(code, timeout=10)

    print("WRITE TEST RESULT:", result)

    assert result["success"] is True
    assert "WRITE_BLOCKED" in result["output"]
    assert "WRITE_ALLOWED" not in result["output"]


def test_container_process_limit():

    code = """
import os

read_fd, write_fd = os.pipe()
children = []
limit_reached = False

try:
    for _ in range(100):

        try:
            pid = os.fork()

        except OSError:
            limit_reached = True
            break

        if pid == 0:
            os.close(write_fd)
            os.read(read_fd, 1)
            os._exit(0)

        children.append(pid)

finally:
    os.close(read_fd)
    os.close(write_fd)

    for pid in children:
        try:
            os.waitpid(pid, 0)
        except (ChildProcessError, OSError):
            pass

if limit_reached:
    print("PROCESS_LIMIT_ENFORCED")
else:
    print("PROCESS_LIMIT_NOT_ENFORCED")
"""

    result = run_code(code, timeout=10)

    print("PROCESS TEST RESULT:", result)

    assert result["success"] is True
    assert "PROCESS_LIMIT_ENFORCED" in result["output"]
    assert "PROCESS_LIMIT_NOT_ENFORCED" not in result["output"]


def test_container_memory_limit():

    code = """
from pathlib import Path

memory_files = [
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
]

for memory_file in memory_files:
    if memory_file.exists():
        value = memory_file.read_text().strip()

        if value != "max":
            print("MEMORY_LIMIT_BYTES:", value)
            break
else:
    print("MEMORY_LIMIT_NOT_FOUND")
"""

    result = run_code(code, timeout=10)

    print("MEMORY TEST RESULT:", result)

    assert result["success"] is True

    assert "MEMORY_LIMIT_BYTES:" in result["output"]

    limit = int(
        result["output"].split("MEMORY_LIMIT_BYTES:")[1].strip()
    )

    expected_limit = 512 * 1024 * 1024

    assert limit <= expected_limit, (
        f"Memory limit is too high: {limit} bytes"
    )

    assert limit > 0