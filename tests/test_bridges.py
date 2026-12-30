"""Tests for the real Module 3 / Module 4 bridges, their settings and CLI options.

No Docker, no network and no real Module 3 or Module 4 run here: Module 3 is a fake
folder plus a fake process runner that writes Module 3's real j-005 output; Module 4
is a fake process runner returning Module 4's real fa44ebc review of that output, or
(for the entry script) a stand-in `critic` package run in a real child process.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters import code_job_to_module3_input, execution_result_to_module3_dict
from orchestrator.bridges import (
    BRIDGE_METADATA,
    MODULE3_INPUT,
    MODULE3_OUTPUT,
    MODULE4_ENTRY,
    IntegrationConfigError,
    Module3Sandbox,
    check_module3_ready,
    check_module4_ready,
    make_module4_process_critic,
    safe_folder_name,
)
from orchestrator.cli import _resume_command, build_parser
from orchestrator.cli import main as cli_main
from orchestrator.config import OrchestratorConfig, load_config
from orchestrator.contracts import CodeJob, Hypothesis
from orchestrator.workflow import OrchestratorWorkflow

FIXTURES = Path(__file__).resolve().parent / "fixtures"
J005_TEXT = (FIXTURES / "module3" / "j005_rev2_execution_result.json").read_text(encoding="utf-8")
M4_TEXT = (FIXTURES / "module4" / "module4_module3_j005_rev2.json").read_text(encoding="utf-8")


def _hyp() -> Hypothesis:
    return Hypothesis(
        hypothesis_id="h-005",
        statement="Model accuracy is stable across seeds.",
        rationale="Seeds should not change results much.",
        supporting_chunks=["c1"],
        experiment_plan="Train with three seeds.",
    )


def _job(**extra: Any) -> CodeJob:
    return CodeJob(
        job_id="j-001-1", hypothesis_id="h-001", code="def run_experiment(seed): ...",
        timeout_s=120, job_type="ml_experiment", seeds=[42, 43, 44], **extra,
    )


def _fake_module3_dir(root: Path) -> Path:
    folder = root / "module 3"
    (folder / "src" / "sandbox").mkdir(parents=True)
    (folder / "run_job.py").write_text("# Module 3 run_job.py (fake)\n", encoding="utf-8")
    (folder / "src" / "__init__.py").write_text("", encoding="utf-8")
    (folder / "src" / "sandbox" / "runner.py").write_text("# fake\n", encoding="utf-8")
    for tracked in ("inputs/code_job.json", "outputs/execution_result.json", "logs/x.jsonl"):
        (folder / tracked).parent.mkdir(parents=True, exist_ok=True)
        (folder / tracked).write_text("TRACKED MODULE 3 FILE\n", encoding="utf-8")
    return folder


def _tree_hashes(folder: Path) -> dict[str, str]:
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


class FakeModule3:
    """Stands in for `python run_job.py` in the temporary copy."""

    def __init__(self, output: str | None = J005_TEXT, returncode: int = 0, stderr: str = ""):
        self.output, self.returncode, self.stderr = output, returncode, stderr
        self.calls: list[dict[str, Any]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        cwd = Path(kwargs["cwd"])
        self.calls.append(
            {
                "cmd": cmd,
                "kwargs": kwargs,
                "cwd": cwd,
                "input": json.loads((cwd / MODULE3_INPUT).read_text(encoding="utf-8")),
                "copied": sorted(p.name for p in cwd.iterdir()),
            }
        )
        (cwd / "logs").mkdir(exist_ok=True)
        (cwd / "logs" / "execution_logs.jsonl").write_text("{}\n", encoding="utf-8")
        if self.output is not None:
            (cwd / MODULE3_OUTPUT).parent.mkdir(exist_ok=True)
            (cwd / MODULE3_OUTPUT).write_text(self.output, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, self.returncode, stdout="", stderr=self.stderr)


def _sandbox(tmp_path: Path, runner: Any) -> Module3Sandbox:
    return Module3Sandbox(
        _fake_module3_dir(tmp_path), python="py-m3", process_timeout_s=660,
        output_dir=tmp_path / "out", runner=runner,
    )


# ------------------------------------------------------------------ Module 3 bridge


def test_module3_job_runs_in_isolated_copy_and_returns_output_unchanged(tmp_path: Path) -> None:
    fake = FakeModule3()
    sandbox = _sandbox(tmp_path, fake)
    before = _tree_hashes(sandbox.module3_dir)

    result = sandbox(_job(paper_id="pubmed:39120411"))

    assert execution_result_to_module3_dict(result) == json.loads(J005_TEXT)
    call = fake.calls[0]
    assert call["cmd"] == ["py-m3", "run_job.py"]
    assert call["kwargs"]["timeout"] == 660
    assert call["input"] == code_job_to_module3_input(_job(paper_id="pubmed:39120411"))
    assert call["input"]["job_type"] == "ml_experiment" and call["input"]["seeds"] == [42, 43, 44]
    assert call["copied"] == ["inputs", "run_job.py", "src"]
    assert call["cwd"] != sandbox.module3_dir
    assert _tree_hashes(sandbox.module3_dir) == before  # tracked Module 3 files untouched
    assert not call["cwd"].exists()  # temporary copy removed


def test_module3_files_are_kept_in_a_new_folder_each_time(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path, FakeModule3())
    sandbox(_job())
    sandbox(_job())
    first, second = sandbox.saved_outputs
    assert first != second and first.parent == second.parent == tmp_path / "out" / "module3"
    for kept in (first, second):
        assert json.loads((kept / MODULE3_OUTPUT).read_text(encoding="utf-8")) == json.loads(
            J005_TEXT
        )
        assert (kept / MODULE3_INPUT).is_file() and (kept / "logs").is_dir()


def test_module3_exit_code_none_is_kept(tmp_path: Path) -> None:
    error_output = json.dumps(
        {
            "job_id": "j-001-1", "paper_id": "j-001-1", "hypothesis_id": "h-001",
            "status": "error", "stdout": "", "stderr": "Experiment execution failed.",
            "exit_code": None, "duration_s": 1.2, "attempts": 1, "total_reward": 0.0,
            "resource_usage": {}, "history": [], "metrics": {}, "artifacts": [],
        }
    )
    result = _sandbox(tmp_path, FakeModule3(output=error_output))(_job())
    assert result.status == "error" and result.exit_code is None
    assert execution_result_to_module3_dict(result) == json.loads(error_output)


def test_module3_process_timeout_is_reported_and_cleaned_up(tmp_path: Path) -> None:
    seen: list[Path] = []

    def slow(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        seen.append(Path(kwargs["cwd"]))
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], stderr=b"still running")

    sandbox = _sandbox(tmp_path, slow)
    result = sandbox(_job())
    assert result.status == "timeout" and result.exit_code is None
    assert "exceeded 660 s" in result.stderr and "still running" in result.stderr
    assert result.model_dump()["bridge_error"] == {
        "source": "orchestrator.bridges", "kind": "timeout",
    }
    assert not seen[0].exists()
    (kept,) = sandbox.saved_outputs  # the job input is kept even though nothing else exists
    assert sorted(p.name for p in kept.iterdir()) == sorted([BRIDGE_METADATA, "inputs"])
    meta = json.loads((kept / BRIDGE_METADATA).read_text(encoding="utf-8"))
    assert meta == {"job_id": "j-001-1", "reason": "timeout", "kept": ["inputs"], "not_copied": []}


def test_module3_timeout_keeps_partial_outputs_and_logs(tmp_path: Path) -> None:
    seen: list[Path] = []

    def slow_after_writing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        cwd = Path(kwargs["cwd"])
        seen.append(cwd)
        (cwd / "logs").mkdir()
        (cwd / "logs" / "execution_logs.jsonl").write_text('{"attempt": 1}\n', encoding="utf-8")
        (cwd / "outputs" / "j-001-1").mkdir(parents=True)
        (cwd / "outputs" / "j-001-1" / "metrics_accuracy.png").write_bytes(b"partial")
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    sandbox = _sandbox(tmp_path, slow_after_writing)
    before = _tree_hashes(sandbox.module3_dir)
    result = sandbox(_job())

    assert result.status == "timeout"
    assert not seen[0].exists()  # temporary copy removed
    (kept,) = sandbox.saved_outputs
    assert kept.parent == (tmp_path / "out" / "module3").resolve()
    assert (kept / "logs" / "execution_logs.jsonl").read_text(encoding="utf-8") == (
        '{"attempt": 1}\n'
    )
    assert (kept / "outputs" / "j-001-1" / "metrics_accuracy.png").read_bytes() == b"partial"
    assert json.loads((kept / MODULE3_INPUT).read_text(encoding="utf-8"))["job_id"] == "j-001-1"
    meta = json.loads((kept / BRIDGE_METADATA).read_text(encoding="utf-8"))
    assert (meta["reason"], meta["kept"]) == ("timeout", ["inputs", "outputs", "logs"])
    assert _tree_hashes(sandbox.module3_dir) == before


def test_each_timeout_gets_its_own_folder(tmp_path: Path) -> None:
    def slow(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    sandbox = _sandbox(tmp_path, slow)
    sandbox(_job())
    sandbox(_job())
    first, second = sandbox.saved_outputs
    assert first != second and first.exists() and second.exists()


def test_completed_job_metadata_keeps_original_job_id(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path, FakeModule3())
    result = sandbox(_job())
    meta = json.loads((sandbox.saved_outputs[0] / BRIDGE_METADATA).read_text(encoding="utf-8"))
    assert meta == {
        "job_id": "j-001-1", "reason": "completed", "kept": ["inputs", "outputs", "logs"],
        "not_copied": [],
    }
    assert result.job_id == "j-005"  # Module 3's own output, unchanged


@pytest.mark.parametrize(
    "job_id",
    [
        "../../evil",  # POSIX traversal
        "..\\..\\evil",  # Windows traversal
        "a/b\\c",  # mixed separators
        "/etc/passwd",  # POSIX absolute
        "C:\\Windows\\System32",  # Windows drive
        "\\\\server\\share",  # Windows UNC
        "..",
        ".",
        "j:1*?<>|\"",
    ],
)
def test_output_folder_cannot_escape_module3_root(tmp_path: Path, job_id: str) -> None:
    sandbox = _sandbox(tmp_path, FakeModule3())
    outside_before = sorted(p.name for p in tmp_path.iterdir())
    job = CodeJob(job_id=job_id, hypothesis_id="h-001", code="x", timeout_s=120)

    sandbox(job)

    (kept,) = sandbox.saved_outputs
    root = (tmp_path / "out" / "module3").resolve()
    assert kept.resolve().parent == root
    name = kept.name
    assert "/" not in name and "\\" not in name and ".." not in name and ":" not in name
    assert json.loads((kept / BRIDGE_METADATA).read_text(encoding="utf-8"))["job_id"] == job_id
    # The only new top-level item is OUTPUT_DIR ("out"), and it holds just module3/<kept>.
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*outside_before, "out"])
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["module3"]
    assert [p.resolve() for p in root.iterdir()] == [kept.resolve()]
    assert all(root in p.resolve().parents for p in kept.rglob("*"))


@pytest.mark.parametrize(
    ("job_id", "expected"),
    [
        ("j-001-1", "j-001-1"),
        ("../../evil", "evil"),
        ("..\\..\\evil", "evil"),
        ("C:\\Windows", "C_Windows"),
        ("..", "job"),
        ("x" * 200, "x" * 64),
    ],
)
def test_safe_folder_name(job_id: str, expected: str) -> None:
    assert safe_folder_name(job_id) == expected


def test_module3_process_that_cannot_start_is_reported(tmp_path: Path) -> None:
    seen: list[Path] = []

    def missing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        seen.append(Path(kwargs["cwd"]))
        raise FileNotFoundError("py-m3")

    result = _sandbox(tmp_path, missing)(_job())
    assert result.status == "error" and "could not be started" in result.stderr
    assert result.model_dump()["bridge_error"]["kind"] == "start_failed"
    assert not seen[0].exists()


def test_module3_start_failure_keeps_input_and_removes_temporary_copy(tmp_path: Path) -> None:
    seen: list[Path] = []

    def missing(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        seen.append(Path(kwargs["cwd"]))
        raise FileNotFoundError("py-m3")

    sandbox = _sandbox(tmp_path, missing)
    result = sandbox(_job())
    assert result.status == "error" and result.exit_code is None
    assert result.model_dump()["bridge_error"] == {
        "source": "orchestrator.bridges", "kind": "start_failed",
    }
    assert not seen[0].exists()  # temporary copy removed
    (kept,) = sandbox.saved_outputs
    assert kept.parent == (tmp_path / "out" / "module3")
    assert sorted(p.name for p in kept.iterdir()) == sorted([BRIDGE_METADATA, "inputs"])
    kept_job = json.loads((kept / "inputs" / "code_job.json").read_text(encoding="utf-8"))
    assert kept_job["job_id"] == "j-001-1"
    meta = json.loads((kept / BRIDGE_METADATA).read_text(encoding="utf-8"))
    assert meta == {
        "job_id": "j-001-1", "reason": "start_failed", "kept": ["inputs"], "not_copied": [],
    }


def _timeout_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], stderr=b"still running")


def _start_failure_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    raise FileNotFoundError("py-m3")


def _check_outcome(result: Any, outcome: str) -> None:
    """The job's own result, unchanged by any problem keeping its files."""
    if outcome == "completed":
        assert execution_result_to_module3_dict(result) == json.loads(J005_TEXT)
    elif outcome == "timeout":
        assert result.status == "timeout" and "exceeded 660 s" in result.stderr
        assert result.model_dump()["bridge_error"]["kind"] == "timeout"
    else:
        assert result.status == "error" and "could not be started" in result.stderr
        assert result.model_dump()["bridge_error"]["kind"] == "start_failed"


KEEP_CASES = [
    pytest.param(FakeModule3, "completed", id="completed"),
    pytest.param(lambda: _timeout_runner, "timeout", id="timeout"),
    pytest.param(lambda: _start_failure_runner, "start_failed", id="start_failed"),
]


@pytest.mark.parametrize(("make_runner", "outcome"), KEEP_CASES)
def test_keep_folder_creation_failure_does_not_replace_result(
    tmp_path: Path, caplog: Any, make_runner: Any, outcome: str
) -> None:
    sandbox = _sandbox(tmp_path, make_runner())
    (tmp_path / "out").write_text("a file where OUTPUT_DIR should be\n", encoding="utf-8")
    seen: list[Path] = []
    original_prepare = sandbox._prepare

    def prepare(work: Path, job: CodeJob) -> None:
        seen.append(work)
        original_prepare(work, job)

    sandbox._prepare = prepare  # type: ignore[method-assign]
    with caplog.at_level("WARNING", logger="orchestrator.bridges"):
        result = sandbox(_job())

    _check_outcome(result, outcome)
    assert sandbox.saved_outputs == []
    (failure,) = sandbox.keep_failures
    assert (failure["job_id"], failure["reason"], failure["step"]) == (
        "j-001-1", outcome, "create_folder",
    )
    assert failure["error"]
    assert "Could not keep Module 3 files" in caplog.text and "create_folder" in caplog.text
    assert not seen[0].exists()  # temporary copy still removed
    assert (tmp_path / "out").is_file()  # nothing overwritten


@pytest.mark.parametrize(("make_runner", "outcome"), KEEP_CASES)
def test_keep_metadata_write_failure_does_not_replace_result(
    tmp_path: Path, caplog: Any, monkeypatch: Any, make_runner: Any, outcome: str
) -> None:
    sandbox = _sandbox(tmp_path, make_runner())
    original_write_text = Path.write_text

    def write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.name == BRIDGE_METADATA:
            raise PermissionError("metadata not writable")
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    with caplog.at_level("WARNING", logger="orchestrator.bridges"):
        result = sandbox(_job())
    monkeypatch.undo()

    _check_outcome(result, outcome)
    (kept,) = sandbox.saved_outputs  # the copied folders are still kept
    assert (kept / MODULE3_INPUT).is_file() and not (kept / BRIDGE_METADATA).exists()
    (failure,) = sandbox.keep_failures
    assert (failure["reason"], failure["step"]) == (outcome, "write_metadata")
    assert "metadata not writable" in failure["error"]
    assert "write_metadata" in caplog.text


def test_module3_failure_without_result_keeps_stderr(tmp_path: Path) -> None:
    fake = FakeModule3(output=None, returncode=1, stderr="Traceback: boom")
    result = _sandbox(tmp_path, fake)(_job())
    assert (result.status, result.exit_code) == ("error", 1)
    assert "without writing outputs/execution_result.json" in result.stderr
    assert "Traceback: boom" in result.stderr
    assert not fake.calls[0]["cwd"].exists()


def test_module3_invalid_json_output_is_reported(tmp_path: Path) -> None:
    fake = FakeModule3(output="{not json")
    result = _sandbox(tmp_path, fake)(_job())
    assert result.status == "error" and "is not valid JSON" in result.stderr
    assert result.model_dump()["bridge_error"]["kind"] == "invalid_json"
    assert not fake.calls[0]["cwd"].exists()


def test_module3_output_not_matching_contract_is_reported(tmp_path: Path) -> None:
    result = _sandbox(tmp_path, FakeModule3(output=json.dumps({"status": "success"})))(_job())
    assert result.status == "error"
    assert result.model_dump()["bridge_error"]["kind"] == "contract_mismatch"


def test_module3_temp_copy_removed_even_when_runner_crashes(tmp_path: Path) -> None:
    seen: list[Path] = []

    def crash(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        seen.append(Path(kwargs["cwd"]))
        raise RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        _sandbox(tmp_path, crash)(_job())
    assert not seen[0].exists()


def test_check_module3_ready_names_each_problem(tmp_path: Path) -> None:
    with pytest.raises(IntegrationConfigError) as err:
        check_module3_ready(tmp_path / "nowhere", "py-m3", which=lambda _name: None)
    message = str(err.value)
    assert "no run_job.py" in message and "no src/ folder" in message
    assert "MODULE3_PYTHON was not found" in message and "Docker was not found" in message
    check_module3_ready(_fake_module3_dir(tmp_path), "py-m3", which=lambda name: f"/bin/{name}")


# ------------------------------------------------------------------ Module 4 bridge


def _module4_runner(stdout: str = M4_TEXT, returncode: int = 0, stderr: str = ""):
    calls: list[dict[str, Any]] = []

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        calls.append({"cmd": cmd, **kwargs})
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stderr)

    return run, calls


def test_module4_process_critic_keeps_inconclusive(tmp_path: Path) -> None:
    run, calls = _module4_runner()
    critic = make_module4_process_critic(tmp_path, python="py-m4", timeout_s=300, runner=run)
    from orchestrator.adapters import execution_result_from_module3

    report = critic(execution_result_from_module3(json.loads(J005_TEXT)), _hyp())
    assert (report.verdict, report.module4_verdict) == ("need_more_runs", "inconclusive")
    assert report.reporting_verdict == "inconclusive"
    assert calls[0]["cmd"] == ["py-m4", "-I", str(MODULE4_ENTRY), str(tmp_path)]
    assert json.loads(calls[0]["input"]) == json.loads(J005_TEXT)
    assert calls[0]["timeout"] == 300


@pytest.mark.parametrize(
    ("runner_args", "expected"),
    [
        ({"returncode": 1, "stderr": "ModuleNotFoundError: scipy"}, "exited with code 1"),
        ({"stdout": "not json"}, "did not return JSON"),
        ({"stdout": "[1, 2]"}, "returned list, not a JSON object"),
    ],
)
def test_module4_process_failures_become_review_failed(
    tmp_path: Path, runner_args: dict, expected: str
) -> None:
    run, _ = _module4_runner(**runner_args)
    critic = make_module4_process_critic(tmp_path, python="py-m4", timeout_s=300, runner=run)
    from orchestrator.adapters import execution_result_from_module3

    report = critic(execution_result_from_module3(json.loads(J005_TEXT)), _hyp())
    assert report.verdict == "review_failed"
    assert report.module4_outcome == "internal_error"
    assert expected in report.explanation


def test_module4_process_timeout_becomes_review_failed(tmp_path: Path) -> None:
    def slow(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    critic = make_module4_process_critic(tmp_path, python="py-m4", timeout_s=5, runner=slow)
    from orchestrator.adapters import execution_result_from_module3

    report = critic(execution_result_from_module3(json.loads(J005_TEXT)), _hyp())
    assert report.verdict == "review_failed" and "TimeoutExpired" in report.explanation


def test_module4_entry_script_keeps_stdout_for_the_result(tmp_path: Path) -> None:
    """Real child process with a stand-in `critic` package (not Module 4 itself)."""
    (tmp_path / "critic").mkdir()
    (tmp_path / "critic" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "critic" / "critic_agent.py").write_text(
        "class CriticAgent:\n"
        "    def review(self, data):\n"
        "        print('noise from the agent')\n"
        "        return {'outcome': 'reviewed', 'verdict': 'inconclusive',\n"
        "                'job': data['job_id']}\n",
        encoding="utf-8",
    )
    process = subprocess.run(
        [sys.executable, "-I", str(MODULE4_ENTRY), str(tmp_path)],
        input=json.dumps({"job_id": "j-005"}), capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == {
        "outcome": "reviewed", "verdict": "inconclusive", "job": "j-005",
    }
    assert "noise from the agent" in process.stderr


def test_check_module4_ready(tmp_path: Path) -> None:
    with pytest.raises(IntegrationConfigError, match="no critic/critic_agent.py"):
        check_module4_ready(tmp_path, "py-m4", which=lambda name: name)
    (tmp_path / "critic").mkdir()
    (tmp_path / "critic" / "critic_agent.py").write_text("", encoding="utf-8")
    with pytest.raises(IntegrationConfigError, match="MODULE4_PYTHON was not found"):
        check_module4_ready(tmp_path, "py-m4", which=lambda _name: None)
    check_module4_ready(tmp_path, "py-m4", which=lambda name: name)


# ------------------------------------------------------------------ settings


def _module3_cfg(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
    values: dict[str, Any] = {
        "llm_provider": "mock", "log_dir": tmp_path / "logs", "checkpoint_dir": tmp_path / "ck",
        "output_dir": tmp_path / "out", "sandbox": "module3",
        "module3_dir": tmp_path / "module 3", "code_timeout_s": 120, "step_timeout_s": 661,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)


def test_defaults_stay_mock() -> None:
    cfg = OrchestratorConfig()
    assert (cfg.sandbox, cfg.critic) == ("mock", "mock")
    assert cfg.module3_seeds == [42, 43, 44]
    assert cfg.module3_process_limit_s == 5 * cfg.code_timeout_s + 60


def test_valid_module3_settings(tmp_path: Path) -> None:
    cfg = _module3_cfg(tmp_path)
    assert cfg.module3_process_limit_s == 660


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"module3_dir": None}, "MODULE3_DIR must be set"),
        ({"code_timeout_s": 121, "step_timeout_s": 2000}, "CODE_TIMEOUT_S=121 is above"),
        ({"step_timeout_s": 60}, "set STEP_TIMEOUT_S to at least 661"),
        ({"module3_process_timeout_s": 100}, "must be greater than CODE_TIMEOUT_S=120"),
        ({"module3_seeds": [42, 42]}, "seeds must be unique"),
        ({"module3_seeds": []}, "at least one seed"),
    ],
)
def test_invalid_module3_settings_fail_fast(
    tmp_path: Path, overrides: dict, expected: str
) -> None:
    with pytest.raises(ValueError, match=expected):
        _module3_cfg(tmp_path, **overrides)


def test_timeouts_are_never_lowered(tmp_path: Path) -> None:
    cfg = _module3_cfg(tmp_path, module3_process_timeout_s=200, step_timeout_s=201)
    assert (cfg.code_timeout_s, cfg.module3_process_limit_s, cfg.step_timeout_s) == (120, 200, 201)


def test_module4_requires_src_dir() -> None:
    with pytest.raises(ValueError, match="MODULE4_SRC_DIR must be set"):
        OrchestratorConfig(critic="module4")


@pytest.mark.parametrize(
    ("step_timeout_s", "module4_timeout_s"),
    [(60, 300), (300, 300), (100, 101)],
)
def test_module4_timeout_must_be_below_step_timeout(
    tmp_path: Path, step_timeout_s: int, module4_timeout_s: int
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            f"STEP_TIMEOUT_S={step_timeout_s} must be greater than "
            f"MODULE4_TIMEOUT_S={module4_timeout_s}.*at least {module4_timeout_s + 1}"
        ),
    ):
        OrchestratorConfig(
            critic="module4", module4_src_dir=tmp_path,
            step_timeout_s=step_timeout_s, module4_timeout_s=module4_timeout_s,
        )


def test_module4_timeouts_are_never_changed(tmp_path: Path) -> None:
    cfg = OrchestratorConfig(
        critic="module4", module4_src_dir=tmp_path, step_timeout_s=301, module4_timeout_s=300
    )
    assert (cfg.step_timeout_s, cfg.module4_timeout_s) == (301, 300)
    # The check applies to the real Module 4 critic only; mock defaults stay valid.
    assert OrchestratorConfig(step_timeout_s=60, module4_timeout_s=300).critic == "mock"


def test_load_config_reports_module4_timeout_problem(tmp_path: Path, monkeypatch: Any) -> None:
    for name, value in {
        "CRITIC": "module4", "MODULE4_SRC_DIR": str(tmp_path),
        "STEP_TIMEOUT_S": "60", "MODULE4_TIMEOUT_S": "300",
    }.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(
        ValueError,
        match="Invalid configuration: STEP_TIMEOUT_S=60 must be greater than MODULE4_TIMEOUT_S=300",
    ):
        load_config(env_path=tmp_path / "missing.env")


def test_load_config_reads_integration_settings(tmp_path: Path, monkeypatch: Any) -> None:
    for name, value in {
        "SANDBOX": "module3", "CRITIC": "module4", "MODULE3_DIR": str(tmp_path / "m3"),
        "MODULE3_PYTHON": "py-m3", "MODULE3_SEEDS": "7, 8,9", "CODE_TIMEOUT_S": "60",
        "STEP_TIMEOUT_S": "400", "MODULE4_SRC_DIR": str(tmp_path / "m4"),
        "MODULE4_PYTHON": "py-m4", "MODULE4_TIMEOUT_S": "90",
    }.items():
        monkeypatch.setenv(name, value)
    cfg = load_config(env_path=tmp_path / "missing.env")
    assert (cfg.sandbox, cfg.critic, cfg.module3_python, cfg.module4_python) == (
        "module3", "module4", "py-m3", "py-m4",
    )
    assert cfg.module3_seeds == [7, 8, 9] and cfg.module3_process_limit_s == 360
    assert cfg.module4_timeout_s == 90


def test_load_config_reports_bad_integration_values(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("MODULE3_SEEDS", "42,x")
    with pytest.raises(ValueError, match="MODULE3_SEEDS must be comma-separated"):
        load_config(env_path=tmp_path / "missing.env")
    monkeypatch.setenv("MODULE3_SEEDS", "42")
    monkeypatch.setenv("SANDBOX", "module3")
    with pytest.raises(ValueError, match="Invalid configuration: MODULE3_DIR must be set"):
        load_config(env_path=tmp_path / "missing.env")


# ------------------------------------------------------------------ workflow + CLI


def _fake_module4_src(root: Path) -> Path:
    src = root / "m4src"
    (src / "critic").mkdir(parents=True)
    (src / "critic" / "critic_agent.py").write_text("", encoding="utf-8")
    return src


class FakeProcesses:
    """Dispatches `python run_job.py` (Module 3) and `python -I entry` (Module 4)."""

    def __init__(self, module4_stdout: str = M4_TEXT, module4_rc: int = 0):
        self.module3 = FakeModule3()
        self.module4_calls: list[dict[str, Any]] = []
        self.module4_stdout, self.module4_rc = module4_stdout, module4_rc

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if cmd[1:2] == ["run_job.py"]:
            return self.module3(cmd, **kwargs)
        self.module4_calls.append(json.loads(kwargs["input"]))
        return subprocess.CompletedProcess(
            cmd, self.module4_rc, stdout=self.module4_stdout, stderr="scipy missing"
        )


def _real_mode_cfg(tmp_path: Path) -> OrchestratorConfig:
    _fake_module3_dir(tmp_path)
    return _module3_cfg(
        tmp_path, critic="module4", module4_src_dir=_fake_module4_src(tmp_path),
        module3_python="py-m3", module4_python="py-m4",
    )


def test_real_mode_workflow_end_to_end_with_fake_processes(
    tmp_path: Path, monkeypatch: Any
) -> None:
    fake = FakeProcesses()
    monkeypatch.setattr("orchestrator.bridges.subprocess.run", fake)
    monkeypatch.setattr("orchestrator.bridges.shutil.which", lambda name: f"/bin/{name}")
    wf = OrchestratorWorkflow(config=_real_mode_cfg(tmp_path))
    assert wf.integration_info == {"sandbox": "module3", "critic": "module4"}

    state = wf.run("Seed stability", run_id="real01")

    assert state["status"] == "completed"
    assert len(fake.module3.calls) == 1  # inconclusive -> synthesis, no rerun
    sent = fake.module3.calls[0]["input"]
    assert (sent["job_type"], sent["seeds"]) == ("ml_experiment", [42, 43, 44])
    assert "def run_experiment(seed)" in sent["code"]
    assert fake.module4_calls == [json.loads(J005_TEXT)]
    assert state["execution_result"] == json.loads(J005_TEXT)
    critic = state["critic_report"]
    assert (critic["verdict"], critic["module4_verdict"]) == ("need_more_runs", "inconclusive")
    assert state["final_abstract"]["reporting_verdict"] == "inconclusive"
    assert list((tmp_path / "out" / "module3").iterdir())


def test_real_mode_module4_failure_stops_and_resume_retries_only_critic(
    tmp_path: Path, monkeypatch: Any
) -> None:
    fake = FakeProcesses(module4_stdout="", module4_rc=1)
    monkeypatch.setattr("orchestrator.bridges.subprocess.run", fake)
    monkeypatch.setattr("orchestrator.bridges.shutil.which", lambda name: f"/bin/{name}")
    cfg = _real_mode_cfg(tmp_path)
    state = OrchestratorWorkflow(config=cfg).run("Seed stability", run_id="real02")
    assert state["status"] == "critic_review_failed"
    assert "exited with code 1" in state["errors"][-1]
    assert len(fake.module3.calls) == 1

    fake.module4_stdout, fake.module4_rc = M4_TEXT, 0  # the cause was fixed
    resumed = OrchestratorWorkflow(config=cfg).resume("real02")
    assert resumed["status"] == "completed"
    assert len(fake.module3.calls) == 1  # Module 3 was not run again
    assert len(fake.module4_calls) == 2


def test_real_mode_without_docker_fails_before_running(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(
        "orchestrator.bridges.shutil.which", lambda name: None if name == "docker" else name
    )
    with pytest.raises(IntegrationConfigError, match="Docker was not found"):
        OrchestratorWorkflow(config=_real_mode_cfg(tmp_path))


def _cli_env(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpts"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))


def _last_json(out: str) -> dict:
    return json.loads(out[out.index("{"):])


def test_cli_sandbox_module3_without_settings_is_a_configuration_error(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    _cli_env(tmp_path, monkeypatch)
    assert cli_main(["--topic", "t", "--run-id", "c1", "--sandbox", "module3"]) == 1
    summary = _last_json(capsys.readouterr().out)
    assert summary["stage"] == "configuration"
    assert "MODULE3_DIR must be set" in summary["error"]
    assert "STEP_TIMEOUT_S" in summary["error"]
    assert not (tmp_path / "ckpts" / "c1.json").exists()  # nothing was run


def test_cli_sandbox_module3_without_docker_is_a_configuration_error(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    _cli_env(tmp_path, monkeypatch)
    monkeypatch.setenv("MODULE3_DIR", str(_fake_module3_dir(tmp_path)))
    monkeypatch.setenv("STEP_TIMEOUT_S", "661")
    monkeypatch.setattr(
        "orchestrator.bridges.shutil.which", lambda name: None if name == "docker" else name
    )
    assert cli_main(["--topic", "t", "--run-id", "c2", "--sandbox", "module3"]) == 1
    summary = _last_json(capsys.readouterr().out)
    assert summary["stage"] == "configuration" and "Docker was not found" in summary["error"]


def test_cli_default_run_reports_mock_integration(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    _cli_env(tmp_path, monkeypatch)
    assert cli_main(["--topic", "t", "--run-id", "c3"]) == 0
    assert _last_json(capsys.readouterr().out)["integration"] == {
        "sandbox": "mock", "critic": "mock",
    }


def test_resume_command_repeats_integration_flags() -> None:
    args = build_parser().parse_args(
        ["--resume", "r1", "--sandbox", "module3", "--critic", "module4"]
    )
    assert _resume_command("r1", args) == (
        "python -m orchestrator --resume r1 --sandbox module3 --critic module4"
    )
