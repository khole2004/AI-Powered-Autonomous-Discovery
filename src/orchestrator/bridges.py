"""Bridges to the real Module 3 sandbox and Module 4 critic (opt-in; the mocks stay default).

Module 3 (`Module3Sandbox`, a SandboxRunnerFn):
    Every job runs in a fresh temporary copy of Module 3's `run_job.py` and `src/`.
    The job is written there as `inputs/code_job.json` (`code_job_to_module3_input`),
    `python run_job.py` is run in that folder, and `outputs/execution_result.json` is
    read back unchanged. Module 3's own folder is only read: its tracked inputs,
    outputs and logs are never written. Whatever inputs, outputs and logs the copy has
    are kept under `<output_dir>/module3/<safe job id>-<random>/` (a new folder each
    time, so nothing is overwritten), also when the process times out or cannot start,
    together with
    `orchestrator_bridge.json` (the original job_id and why the files were kept). The
    folder name is made from the job_id with every character outside [A-Za-z0-9_-]
    replaced, and is checked to stay inside `<output_dir>/module3/`. If keeping the
    files fails (folder not created, metadata not written), that is logged and listed
    in `keep_failures`; the job's result is reported unchanged. The temporary
    folder is removed on success, failure, timeout and start failure.
    Module 3 runs each job in Docker (image `secure-sandbox`); Docker is checked first.

Module 4 (`make_module4_process_critic`, a CriticFn):
    Module 4's CriticAgent runs in a separate Python process (`MODULE4_PYTHON`, which
    has Module 4's packages) through `module4_review_entry.py`, so this package needs
    no new dependency. The result is mapped by `make_module4_critic_fn`; a failed,
    timed-out or unreadable review becomes `review_failed` (no automatic retry).

Nothing here computes or invents a result. When the bridge itself has to report a
failure (Module 3 process timed out, did not start, or wrote no readable result),
the ExecutionResult says so in `stderr` and in an extra `bridge_error` field.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orchestrator.adapters import (
    CriticFn,
    Module4ReviewFn,
    code_job_to_module3_input,
    execution_result_from_module3,
    make_module4_critic_fn,
)
from orchestrator.contracts import CodeJob, ExecutionResult

logger = logging.getLogger(__name__)

ProcessRunner = Callable[..., subprocess.CompletedProcess]
WhichFn = Callable[[str], str | None]

MODULE3_INPUT = Path("inputs") / "code_job.json"
MODULE3_OUTPUT = Path("outputs") / "execution_result.json"
MODULE4_ENTRY = Path(__file__).with_name("module4_review_entry.py")
KEPT_FOLDERS = ("inputs", "outputs", "logs")
BRIDGE_METADATA = "orchestrator_bridge.json"
_TAIL_CHARS = 2000
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_NAME_CHARS = 64


class IntegrationConfigError(ValueError):
    """Real Module 3 / Module 4 integration cannot start; the message says what to fix."""


class Module4ProcessError(RuntimeError):
    """The Module 4 review process failed or returned something that is not a result."""


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _tail(value: str | bytes | None, limit: int = _TAIL_CHARS) -> str:
    return _text(value)[-limit:]


def _find_program(program: str, which: WhichFn) -> str | None:
    return program if Path(program).is_file() else which(program)


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


# --------------------------------------------------------------------------- Module 3


def safe_folder_name(job_id: str) -> str:
    """A folder-name-safe form of job_id: no separators, dots, drive letters or traversal.

    Every run of characters outside [A-Za-z0-9_-] becomes "_" (so "../x", "..\\x",
    "a/b", "C:\\x" cannot name another folder); empty results become "job". The
    original job_id is kept in orchestrator_bridge.json, not in the name.
    """
    name = _UNSAFE_NAME_CHARS.sub("_", job_id).strip("_")[:_MAX_NAME_CHARS]
    return name or "job"


def check_module3_ready(
    module3_dir: str | Path, python: str, *, which: WhichFn | None = None
) -> None:
    """Raise IntegrationConfigError unless Module 3 can be started at all."""
    which = which or shutil.which
    folder = Path(module3_dir)
    problems = []
    if not (folder / "run_job.py").is_file():
        problems.append(f"MODULE3_DIR has no run_job.py: {folder}")
    if not (folder / "src").is_dir():
        problems.append(f"MODULE3_DIR has no src/ folder: {folder}")
    if _find_program(python, which) is None:
        problems.append(f"MODULE3_PYTHON was not found: {python}")
    if which("docker") is None:
        problems.append(
            "Docker was not found on PATH; Module 3 runs every job in a Docker container "
            "(image 'secure-sandbox')"
        )
    if problems:
        raise IntegrationConfigError("Module 3 sandbox cannot start: " + "; ".join(problems))


class Module3Sandbox:
    """SandboxRunnerFn running real Module 3 jobs in an isolated temporary copy."""

    def __init__(
        self,
        module3_dir: str | Path,
        *,
        python: str,
        process_timeout_s: int,
        output_dir: str | Path,
        runner: ProcessRunner | None = None,
    ) -> None:
        self.module3_dir = Path(module3_dir)
        self.python = python
        self.process_timeout_s = process_timeout_s
        self.output_dir = Path(output_dir)
        self.runner: ProcessRunner = runner or subprocess.run
        self.saved_outputs: list[Path] = []  # where each job's files were kept
        # Problems keeping files (folder not created, metadata not written); also logged.
        self.keep_failures: list[dict[str, str]] = []

    def __call__(self, job: CodeJob) -> ExecutionResult:
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="module3-job-", ignore_cleanup_errors=True) as tmp:
            work = Path(tmp) / "module3"
            self._prepare(work, job)
            try:
                process = self.runner(
                    [self.python, "run_job.py"],
                    cwd=work,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.process_timeout_s,
                    check=False,
                    env=_child_env(),
                )
            except subprocess.TimeoutExpired as exc:
                self._keep_files(work, job, reason="timeout")
                return self._bridge_failure(
                    job,
                    start,
                    kind="timeout",
                    message=(
                        f"Module 3 process exceeded {self.process_timeout_s} s and was stopped "
                        "by the orchestrator bridge"
                    ),
                    exit_code=None,
                    stderr_tail=_tail(exc.stderr),
                )
            except OSError as exc:
                self._keep_files(work, job, reason="start_failed")
                return self._bridge_failure(
                    job, start, kind="start_failed",
                    message=f"Module 3 process could not be started: {exc}",
                    exit_code=None,
                )

            self._keep_files(work, job, reason="completed")
            output_file = work / MODULE3_OUTPUT
            if not output_file.is_file():
                return self._bridge_failure(
                    job, start, kind="no_result",
                    message=(
                        f"Module 3 exited with code {process.returncode} without writing "
                        "outputs/execution_result.json"
                    ),
                    exit_code=process.returncode,
                    stderr_tail=_tail(process.stderr),
                )
            try:
                data = json.loads(output_file.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return self._bridge_failure(
                    job, start, kind="invalid_json",
                    message=f"Module 3's outputs/execution_result.json is not valid JSON: {exc}",
                    exit_code=process.returncode,
                    stderr_tail=_tail(process.stderr),
                )
            try:
                return execution_result_from_module3(data)
            except ValueError as exc:  # pydantic ValidationError
                return self._bridge_failure(
                    job, start, kind="contract_mismatch",
                    message=(
                        "Module 3's execution_result.json does not match the ExecutionResult "
                        f"contract: {exc}"
                    ),
                    exit_code=process.returncode,
                )

    def _prepare(self, work: Path, job: CodeJob) -> None:
        """Copy Module 3's code (read-only source) and write this job's input file."""
        work.mkdir(parents=True)
        shutil.copy2(self.module3_dir / "run_job.py", work / "run_job.py")
        shutil.copytree(
            self.module3_dir / "src",
            work / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (work / MODULE3_INPUT).parent.mkdir()
        (work / MODULE3_INPUT).write_text(
            json.dumps(code_job_to_module3_input(job), indent=2), encoding="utf-8"
        )

    def _keep_files(self, work: Path, job: CodeJob, *, reason: str) -> Path | None:
        """Keep whatever inputs/outputs/logs exist in a new folder under output_dir/module3.

        Missing folders are skipped; a folder that cannot be copied (for example a file
        still locked after a timeout) is listed in orchestrator_bridge.json instead of
        failing the job. Returns the folder, or None if there was nothing to keep.
        """
        present = [name for name in KEPT_FOLDERS if (work / name).is_dir()]
        if not present:
            return None
        root = (self.output_dir / "module3").resolve()
        destination = (root / f"{safe_folder_name(job.job_id)}-{uuid.uuid4().hex[:8]}").resolve()
        if destination.parent != root:  # cannot happen with safe_folder_name; checked anyway
            raise ValueError(f"unsafe Module 3 output folder for job_id {job.job_id!r}")
        try:
            destination.mkdir(parents=True, exist_ok=False)  # new folder: never overwrites
        except OSError as exc:
            self._record_keep_failure(job, reason, "create_folder", destination, exc)
            return None
        kept, not_copied = [], []
        for name in present:
            try:
                shutil.copytree(work / name, destination / name)
                kept.append(name)
            except (OSError, shutil.Error) as exc:
                not_copied.append({"folder": name, "error": str(exc)})
        self.saved_outputs.append(destination)
        try:
            (destination / BRIDGE_METADATA).write_text(
                json.dumps(
                    {
                        "job_id": job.job_id,
                        "reason": reason,
                        "kept": kept,
                        "not_copied": not_copied,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            self._record_keep_failure(job, reason, "write_metadata", destination, exc)
        return destination

    def _record_keep_failure(
        self, job: CodeJob, reason: str, step: str, destination: Path, exc: OSError
    ) -> None:
        """Note that keeping files failed; the Module 3 result itself is never changed."""
        failure = {
            "job_id": job.job_id,
            "reason": reason,
            "step": step,
            "destination": str(destination),
            "error": f"{type(exc).__name__}: {exc}",
        }
        self.keep_failures.append(failure)
        logger.warning("Could not keep Module 3 files: %s", json.dumps(failure))

    @staticmethod
    def _bridge_failure(
        job: CodeJob,
        start: float,
        *,
        kind: str,
        message: str,
        exit_code: int | None,
        stderr_tail: str = "",
    ) -> ExecutionResult:
        """A failure reported by the bridge itself (not Module 3 output), clearly marked."""
        stderr = message
        if stderr_tail.strip():
            stderr += "\n--- Module 3 process stderr (last lines) ---\n" + stderr_tail
        status = "timeout" if kind == "timeout" else "error"
        return ExecutionResult.model_validate(
            {
                "job_id": job.job_id,
                "status": status,
                "stdout": "",
                "stderr": stderr,
                "exit_code": exit_code,
                "duration_s": round(time.perf_counter() - start, 3),
                "bridge_error": {"source": "orchestrator.bridges", "kind": kind},
            }
        )


# --------------------------------------------------------------------------- Module 4


def check_module4_ready(
    module4_src_dir: str | Path, python: str, *, which: WhichFn | None = None
) -> None:
    """Raise IntegrationConfigError unless the Module 4 review process can be started."""
    which = which or shutil.which
    folder = Path(module4_src_dir)
    problems = []
    if not (folder / "critic" / "critic_agent.py").is_file():
        problems.append(f"MODULE4_SRC_DIR has no critic/critic_agent.py: {folder}")
    if _find_program(python, which) is None:
        problems.append(f"MODULE4_PYTHON was not found: {python}")
    if problems:
        raise IntegrationConfigError("Module 4 critic cannot start: " + "; ".join(problems))


def module4_review_process(
    module4_src_dir: str | Path,
    *,
    python: str,
    timeout_s: int,
    runner: ProcessRunner | None = None,
) -> Module4ReviewFn:
    """A Module4ReviewFn that runs CriticAgent.review(data) in a separate process.

    Raises Module4ProcessError (or subprocess.TimeoutExpired) on failure; used through
    make_module4_critic_fn, which turns any such error into `review_failed`.
    """
    src_dir = str(Path(module4_src_dir))
    run: ProcessRunner = runner or subprocess.run

    def review(data: dict[str, Any]) -> dict[str, Any]:
        process = run(
            [python, "-I", str(MODULE4_ENTRY), src_dir],
            input=json.dumps(data),  # ASCII-only JSON: safe whatever the child's encoding
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            env=_child_env(),
        )
        if process.returncode != 0:
            raise Module4ProcessError(
                f"Module 4 process exited with code {process.returncode}: "
                f"{_tail(process.stderr, 1000).strip() or '(no error output)'}"
            )
        try:
            output = json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            raise Module4ProcessError(
                f"Module 4 process did not return JSON ({exc.msg}); output starts with "
                f"{_text(process.stdout)[:200]!r}"
            ) from None
        if not isinstance(output, dict):
            raise Module4ProcessError(
                f"Module 4 process returned {type(output).__name__}, not a JSON object"
            )
        return output

    return review


def make_module4_process_critic(
    module4_src_dir: str | Path,
    *,
    python: str,
    timeout_s: int,
    runner: ProcessRunner | None = None,
) -> CriticFn:
    """CriticFn: original Module 3 structure -> Module 4 process -> mapped CriticReport."""
    return make_module4_critic_fn(
        module4_review_process(module4_src_dir, python=python, timeout_s=timeout_s, runner=runner)
    )
