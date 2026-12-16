import uuid
import subprocess
import tempfile
import threading
import time
import re
from pathlib import Path

from src.sandbox.policies import (
    MEMORY_LIMIT,
    CPU_LIMIT,
    PID_LIMIT,
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
    NETWORK_MODE,
    READ_ONLY,
    DROP_CAPABILITIES,
    SECURITY_OPTIONS,
)


DOCKER_IMAGE = "secure-sandbox"
MONITOR_INTERVAL = 0.5


def parse_memory_bytes(memory_text):
    """Convert Docker memory values into bytes."""

    match = re.match(
        r"^\s*([\d.]+)\s*([KMGT]?i?B)\s*$",
        memory_text,
        re.IGNORECASE
    )

    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2).upper()

    units = {
        "B": 1,
        "KB": 1000,
        "MB": 1000 ** 2,
        "GB": 1000 ** 3,
        "TB": 1000 ** 4,
        "KIB": 1024,
        "MIB": 1024 ** 2,
        "GIB": 1024 ** 3,
        "TIB": 1024 ** 4,
    }

    return int(value * units[unit])


def monitor_container(container_name, stop_event, measurements):
    """Sample Docker CPU and memory statistics."""

    while not stop_event.is_set():

        try:
            stats = subprocess.run(
                [
                    "docker",
                    "stats",
                    "--no-stream",
                    "--format",
                    "{{.CPUPerc}}|{{.MemUsage}}",
                    container_name
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False
            )

            if stats.returncode == 0 and stats.stdout.strip():

                parts = stats.stdout.strip().split("|")

                if len(parts) == 2:

                    cpu_text = parts[0].strip().replace("%", "")
                    memory_text = parts[1].split("/")[0].strip()

                    try:
                        cpu_value = float(cpu_text)

                        measurements["peak_cpu_percent"] = max(
                            measurements["peak_cpu_percent"] or 0.0,
                            cpu_value
                        )

                        memory_value = parse_memory_bytes(memory_text)

                        if memory_value is not None:
                            measurements["peak_memory_bytes"] = max(
                                measurements["peak_memory_bytes"] or 0,
                                memory_value
                            )

                        measurements["available"] = True

                    except (ValueError, TypeError):
                        pass

        except (subprocess.TimeoutExpired, OSError):
            pass

        stop_event.wait(MONITOR_INTERVAL)


def run_code(code, timeout=DEFAULT_TIMEOUT):

    if not isinstance(code, str) or not code.strip():
        return {
            "success": False,
            "output": "",
            "error": "No Python code provided."
        }

    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool):
        return {
            "success": False,
            "output": "",
            "error": "Timeout must be a number."
        }

    if timeout <= 0 or timeout > MAX_TIMEOUT:
        return {
            "success": False,
            "output": "",
            "error": f"Timeout must be between 1 and {MAX_TIMEOUT} seconds."
        }

    with tempfile.TemporaryDirectory() as temp_dir:

        code_file = Path(temp_dir) / "main.py"
        code_file.write_text(code, encoding="utf-8")

        # Allow the non-root Docker user to access the mounted files.
        code_file.chmod(0o644)
        Path(temp_dir).chmod(0o755)

        container_name = f"sandbox-{uuid.uuid4().hex[:12]}"

        command = [
            "docker", "run", "--rm",
            "--name", container_name,
            "--network", NETWORK_MODE,
            "--memory", MEMORY_LIMIT,
            "--cpus", str(CPU_LIMIT),
            "--pids-limit", str(PID_LIMIT),
            *(["--read-only"] if READ_ONLY else []),
            *[
                item
                for capability in DROP_CAPABILITIES
                for item in ("--cap-drop", capability)
            ],
            *[
                item
                for option in SECURITY_OPTIONS
                for item in ("--security-opt", option)
            ],
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--mount",
            f"type=bind,source={temp_dir},target=/workspace,readonly",
            "--workdir", "/workspace",
            DOCKER_IMAGE,
            "python", "/workspace/main.py"
        ]

        measurements = {
            "peak_memory_bytes": None,
            "peak_cpu_percent": None,
            "available": False
        }

        stop_event = threading.Event()

        monitor = threading.Thread(
            target=monitor_container,
            args=(container_name, stop_event, measurements),
            daemon=True
        )

        try:
            monitor.start()

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False
            )

            return {
                "success": result.returncode == 0,
                "output": result.stdout,
                "error": result.stderr,
                "return_code": result.returncode,
                "peak_memory_bytes": measurements["peak_memory_bytes"],
                "peak_cpu_percent": measurements["peak_cpu_percent"],
                "resource_monitoring_available": measurements["available"]
            }

        except subprocess.TimeoutExpired:

            try:
                subprocess.run(
                    ["docker", "stop", container_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False
                )
            except (subprocess.TimeoutExpired, OSError):
                pass

            return {
                "success": False,
                "output": "",
                "error": "Execution timed out.",
                "peak_memory_bytes": measurements["peak_memory_bytes"],
                "peak_cpu_percent": measurements["peak_cpu_percent"],
                "resource_monitoring_available": measurements["available"]
            }

        except FileNotFoundError:
            return {
                "success": False,
                "output": "",
                "error": "Docker command not found."
            }

        except OSError as exc:
            return {
                "success": False,
                "output": "",
                "error": str(exc)
            }

        finally:
            stop_event.set()

            if monitor.is_alive():
                monitor.join(timeout=2)


if __name__ == "__main__":

    print("\nTEST: Resource monitoring")

    result = run_code(
        "print('Hello from sandbox')",
        timeout=10
    )

    print(result)