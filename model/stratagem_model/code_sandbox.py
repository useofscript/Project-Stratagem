"""Run generated Python/Rust solutions in a constrained Docker container.

Docker isolation is defense in depth, not a guarantee against kernel or
container-runtime vulnerabilities. Use a disposable VM for hostile submissions.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGES = {"python": "python:3.12-slim", "rust": "rust:1.83-slim"}
MAX_SOURCE_BYTES = 128 * 1024
MAX_OUTPUT_CHARS = 16_000


@dataclass
class CodeRun:
    language: str
    passed: bool
    exit_code: int | None
    timed_out: bool
    elapsed_seconds: float
    stdout: str
    stderr: str
    error: str | None
    sandbox: str = "docker-no-network-readonly-root"


def _container_command(language: str, workspace: Path, name: str) -> list[str]:
    image = IMAGES[language]
    command = (
        ["python", "-I", "-B", "/workspace/submission.py"]
        if language == "python"
        else ["sh", "-lc", "rustc --edition=2021 --test /workspace/submission.rs -o /tmp/stratagem-tests && /tmp/stratagem-tests"]
    )
    return [
        "docker", "run", "--rm", "--pull=never", "--name", name,
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "64",
        "--memory", "512m",
        "--memory-swap", "512m",
        "--cpus", "1",
        "--ulimit", "nofile=64:64",
        "--user", "65534:65534",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m,mode=1777",
        "--mount", f"type=bind,source={workspace.resolve()},target=/workspace,readonly",
        image, *command,
    ]


def _stop_container(docker: str, name: str) -> None:
    """Best-effort cleanup if the Docker client times out before the container."""
    for action in ("kill", "rm"):
        try:
            subprocess.run(
                [docker, action, "-f", name] if action == "rm" else [docker, action, name],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass


def run_code(
    language: str,
    source: str,
    tests: str = "",
    *,
    timeout_seconds: int = 10,
    docker_path: str | None = None,
) -> CodeRun:
    """Compile/execute a submission and appended tests without host execution."""
    started = time.perf_counter()
    if language not in IMAGES:
        raise ValueError("language must be python or rust")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    if not isinstance(tests, str):
        raise ValueError("tests must be a string")
    if len(source.encode("utf-8")) + len(tests.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"combined source and tests exceed {MAX_SOURCE_BYTES} bytes")
    if not 1 <= timeout_seconds <= 60:
        raise ValueError("timeout_seconds must be between 1 and 60")

    docker = docker_path or shutil.which("docker")
    if not docker:
        return CodeRun(language, False, None, False, time.perf_counter() - started,
                       "", "", "Docker CLI not found; refusing to execute code on the host.")

    suffix = ".py" if language == "python" else ".rs"
    name = f"stratagem-eval-{uuid.uuid4().hex[:16]}"
    with tempfile.TemporaryDirectory(prefix="stratagem-code-") as directory:
        workspace = Path(directory)
        # The container runs as UID 65534, so the mounted directory and file
        # must be traversable/readable without granting write access.
        workspace.chmod(0o755)
        submission = workspace / f"submission{suffix}"
        submission.write_text(source + "\n\n" + tests + "\n", encoding="utf-8")
        submission.chmod(0o644)
        if language == "python":
            with submission.open("a", encoding="utf-8") as handle:
                handle.write("\nif __name__ == '__main__':\n    import unittest\n    unittest.main()\n")
        command = _container_command(language, workspace, name)
        command[command.index("docker")] = docker
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
            return CodeRun(
                language=language,
                passed=completed.returncode == 0,
                exit_code=completed.returncode,
                timed_out=False,
                elapsed_seconds=time.perf_counter() - started,
                stdout=completed.stdout[-MAX_OUTPUT_CHARS:],
                stderr=completed.stderr[-MAX_OUTPUT_CHARS:],
                error=None if completed.returncode == 0 else "Submission or tests failed.",
            )
        except subprocess.TimeoutExpired as exc:
            _stop_container(docker, name)
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", "replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", "replace")
            return CodeRun(
                language=language,
                passed=False,
                exit_code=None,
                timed_out=True,
                elapsed_seconds=time.perf_counter() - started,
                stdout=stdout[-MAX_OUTPUT_CHARS:],
                stderr=stderr[-MAX_OUTPUT_CHARS:],
                error=f"Execution exceeded the {timeout_seconds}-second timeout.",
            )
        except OSError as exc:
            return CodeRun(language, False, None, False, time.perf_counter() - started,
                           "", "", f"Could not start Docker: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=sorted(IMAGES), required=True)
    parser.add_argument("--source", type=Path, required=True, help="candidate source file")
    parser.add_argument("--tests", type=Path, help="optional test source appended to the candidate")
    parser.add_argument("--timeout", type=int, default=10, help="wall-clock limit (1-60 seconds)")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    try:
        source = args.source.read_text(encoding="utf-8")
        tests = args.tests.read_text(encoding="utf-8") if args.tests else ""
        result = run_code(args.language, source, tests, timeout_seconds=args.timeout)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
