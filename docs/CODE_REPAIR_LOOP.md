# Model-driven coding repair loop

The `stratagem-code-repair` command connects native Stratagem inference to the
Docker coding evaluator. Each task asks the model for a complete Python or
Rust source file, runs the candidate with its supplied tests, and may return
bounded diagnostics for another attempt.

## Dataset format

One UTF-8 JSON object per line:

```json
{"id":"python-add","language":"python","prompt":"Implement add(a, b) and return the sum.","tests":"assert add(2, 3) == 5"}
{"id":"rust-add","language":"rust","prompt":"Implement fn add(a: i32, b: i32) -> i32.","tests":"#[test] fn adds() { assert_eq!(add(2, 3), 5); }"}
```

Task IDs must be unique. Language must be `python` or `rust`. Prompt and
tests must be non-empty strings; the combined size is limited to 128 KiB per
task and the dataset to 256 KiB. Empty test harnesses are rejected so a
compile-only run cannot be counted as a successful repair.

## Run

```powershell
stratagem-code-repair --checkpoint .\\checkpoints\\stratagem-60m --dataset .\\coding-tasks.jsonl --device cuda --max-attempts 3 --timeout 10 --output .\\coding-report.json
```

The defaults are greedy decoding, three attempts, 384 generated tokens, and a
10-second execution limit. Attempts are capped at five, generation at 512
tokens, and execution timeout at 60 seconds. The loop stops immediately when
the tests pass. On failure, the retry prompt retains the original task and includes the previous candidate source plus bounded diagnostics. Feedback is truncated to fit the model context window.
The report records the dataset and checkpoint fingerprints, each generated
candidate source and its hash, test results, timings, and aggregate pass rate.
Review candidate source before reusing it; a passing test suite is not a security or correctness guarantee.

## Important limitations

- This is an evaluation harness, not a training algorithm. It does not update
  model weights or automatically add generated code to the training corpus.
- A passing result means only that the supplied tests passed; weak tests can
  accept incorrect implementations.
- The model can overfit repeated feedback. Compare checkpoints on a separate,
  held-out task set with a fixed dataset hash.
- Both candidate source and supplied tests execute inside the Docker runner.
  They are not executed by the host Python process.
- Docker shares the host kernel and Docker daemon access is privileged. This is
  defense in depth, not a formally secure boundary. Use a disposable VM without
  credentials or sensitive mounts for adversarial submissions.
- CI mocks Docker. A successful CI run does not replace a real Docker smoke
  test on a disposable environment.
