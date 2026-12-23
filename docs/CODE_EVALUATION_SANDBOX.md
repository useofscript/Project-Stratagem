# Sandboxed coding evaluation

The `stratagem-code-evaluate` command executes a candidate plus its test
harness inside Docker. It supports Python and Rust:

```powershell
stratagem-code-evaluate --language python --source .\candidate.py --tests .\tests.py --timeout 10 --output .\run.json
stratagem-code-evaluate --language rust --source .\candidate.rs --tests .\tests.rs --timeout 20 --output .\run.json
```

The candidate and test source are concatenated into one file. Python tests can
use ordinary assertions or `unittest`; the runner invokes `unittest.main()`
after the appended source. Rust tests can use `#[test]` and are compiled with
`rustc --test`. A zero exit status means the candidate and appended checks
completed successfully. Compiler errors, assertion failures, and non-zero
exits are recorded as failed runs. A timeout terminates the named container
and attempts forced removal.

## Container restrictions

The runner uses fixed language image tags and requires them to be present
locally (`--pull=never`). It does not execute a host fallback. Containers have:

- no network (`--network none`);
- a read-only root filesystem and read-only source mount;
- all Linux capabilities dropped and `no-new-privileges`;
- a non-root UID;
- 512 MiB memory, one CPU, 64 processes, and a 10-second default wall limit
  (configurable up to 60 seconds);
- a bounded writable `/tmp` tmpfs for compiler output;
- bounded streaming capture of stdout and stderr (16,000 characters each).

Preload the images in a trusted setup step before using the runner:

```powershell
docker pull python:3.12-slim
docker pull rust:1.83-slim
```

The source/test payload is limited to 128 KiB. The JSON report includes only
the retained output tails.

## Security boundary and current scope

This is a first execution harness, not a formally verified sandbox. Containers
share the host kernel; Docker daemon access is highly privileged; a container
runtime or kernel vulnerability could cross the boundary. Do not run hostile
or untrusted submissions on a machine containing secrets or important data.
For adversarial evaluation, run Docker inside a disposable, patched VM with no
credentials, no shared folders beyond the temporary read-only source mount,
and no access to the user's self-hosted Actions runner.

The current runner executes one candidate and one appended test file. It does
not yet orchestrate model generation, multi-attempt repair loops, benchmark
datasets, or checkpoint scoring. Those should be layered on only after the
execution boundary and result schema are independently reviewed. A passing
test suite demonstrates only the tested behavior, not broad coding ability.
