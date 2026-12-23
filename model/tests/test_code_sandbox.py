from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest

import stratagem_model.code_sandbox as sandbox


class FakeProcess:
    def __init__(self, returncode=0, stdout=b"", stderr=b"", timeout=False):
        self.stdout = BytesIO(stdout)
        self.stderr = BytesIO(stderr)
        self.returncode = returncode
        self.timeout = timeout
        self.killed = False

    def wait(self, timeout=None):
        if self.timeout and not self.killed:
            raise subprocess.TimeoutExpired("docker run", timeout, output=b"partial")
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


def test_refuses_host_execution_when_docker_is_missing(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    result = sandbox.run_code("python", "print('unsafe')")
    assert not result.passed
    assert "refusing to execute code on the host" in result.error


@pytest.mark.parametrize(
    "language,source,tests,timeout,message",
    [
        ("javascript", "x", "", 10, "language must"),
        ("python", "", "", 10, "source must"),
        ("python", "x", "", 0, "timeout_seconds"),
        ("python", "x", "y" * sandbox.MAX_SOURCE_BYTES, 10, "exceed"),
    ],
)
def test_rejects_invalid_requests(language, source, tests, timeout, message):
    with pytest.raises(ValueError, match=message):
        sandbox.run_code(language, source, tests, timeout_seconds=timeout)


def test_python_execution_uses_restricted_docker_and_mounts_source_read_only(monkeypatch):
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        mount = command[command.index("--mount") + 1]
        workspace = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        candidate = workspace / "submission.py"
        captured["workspace_mode"] = workspace.stat().st_mode & 0o777
        captured["file_mode"] = candidate.stat().st_mode & 0o777
        captured["script"] = candidate.read_text(encoding="utf-8")
        return FakeProcess(stdout=b"OK")

    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)

    result = sandbox.run_code("python", "def add(a, b): return a + b", "assert add(2, 3) == 5")

    command = captured["command"]
    assert result.passed
    assert result.stdout == "OK"
    assert "--network" in command and command[command.index("--network") + 1] == "none"
    assert "--cap-drop" in command and command[command.index("--cap-drop") + 1] == "ALL"
    assert "--read-only" in command
    assert "--memory" in command and command[command.index("--memory") + 1] == "512m"
    assert "--cpus" in command and command[command.index("--cpus") + 1] == "1"
    assert command[command.index("--mount") + 1].endswith("target=/workspace,readonly")
    assert command[command.index("--tmpfs") + 1].endswith("mode=1777")
    assert command[-4:] == ["python", "-I", "-B", "/workspace/submission.py"]
    assert captured["workspace_mode"] == 0o755
    assert captured["file_mode"] == 0o644
    assert "unittest.main()" in captured["script"]


def test_rust_runner_compiles_test_harness_inside_container(monkeypatch):
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        return FakeProcess(stdout=b"1 test passed")

    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)

    result = sandbox.run_code("rust", "fn add(a: i32, b: i32) -> i32 { a + b }", "#[test] fn test_add() { assert_eq!(add(2, 3), 5); }")

    assert result.passed
    assert "rust:1.83-slim" in captured["command"]
    assert "rustc --edition=2021 --test /workspace/submission.rs" in captured["command"][-1]


def test_timeout_kills_container_and_returns_failure(monkeypatch):
    cleanup_calls = []
    process = FakeProcess(stdout=b"partial", timeout=True)

    def fake_popen(command, **kwargs):
        return process

    def fake_run(command, **kwargs):
        cleanup_calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)

    result = sandbox.run_code("python", "while True: pass", timeout_seconds=1)

    assert result.timed_out
    assert not result.passed
    assert result.stdout == "partial"
    assert process.killed
    assert cleanup_calls[0][1] == "kill"
    assert cleanup_calls[1][1:3] == ["rm", "-f"]


def test_container_name_is_unique(monkeypatch):
    names = []

    def fake_popen(command, **kwargs):
        names.append(command[command.index("--name") + 1])
        return FakeProcess()

    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)
    sandbox.run_code("python", "pass")
    sandbox.run_code("python", "pass")
    assert names[0] != names[1]


def test_output_capture_is_bounded(monkeypatch):
    def fake_popen(command, **kwargs):
        return FakeProcess(stdout=b"x" * (sandbox.MAX_OUTPUT_CHARS * 4))

    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)
    result = sandbox.run_code("python", "pass")
    assert len(result.stdout) == sandbox.MAX_OUTPUT_CHARS
