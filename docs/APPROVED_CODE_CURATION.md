# Approved coding-repair curation

`stratagem-curate-code-repairs` converts selected passing repair results into
reviewable assistant-only SFT JSONL. It is deliberately separate from model
training: it never changes a corpus, starts a training run, or uploads data.

## Inputs

- `--tasks`: the exact coding-task JSONL used by `stratagem-code-repair`.
- `--report`: the JSON report emitted by that repair run.
- `--approved-ids`: a human-reviewed text file containing one task ID per line.
  Blank lines and lines beginning with `#` are ignored.
- `--heldout`: held-out coding-task JSONL files to exclude; repeat the option.
- `--source` and `--license`: explicit human declarations. Use an SPDX identifier
  or a clear ownership declaration such as `user-owned`; the tool does not
  infer rights from repository ownership or passing tests.
- `--output`: a new reviewable SFT JSONL artifact.

## Example

```powershell
stratagem-curate-code-repairs `
  --tasks .\coding-tasks.jsonl `
  --report .\coding-report.json `
  --approved-ids .\approved-task-ids.txt `
  --heldout .\heldout-coding-tasks.jsonl `
  --source "Guts & Bolts owned project" `
  --license "user-owned" `
  --output .\review\approved-coding-sft.jsonl
```

The report must fingerprint the exact task file. Each selected task must have
a recorded final passing attempt, and the final candidate source hash must
match. The tool rejects unknown or duplicate approvals, missing provenance,
task-ID overlap with held-out data, and exact prompt/tests duplicates even
when a held-out task uses a different ID.

The output uses the existing SFT schema: `messages` plus `metadata.source`,
`metadata.license`, and `metadata.domain`. A `metadata.curation` object records
the task, test, candidate, repair-report, dataset, and checkpoint fingerprints,
along with the explicit human approval marker. A companion manifest records
the approved IDs and output hash. Existing output files are protected; pass `--force` only when intentionally replacing a prior artifact.

## Review requirements and limitations

- Approval is explicit and per task; merely appearing in a repair report is
  not sufficient.
- A passing test suite proves only the behaviors covered by those tests.
  Review source code and tests before approving an example.
- Held-out checks are exact ID and canonical task-fingerprint checks. They do
  not replace broader semantic contamination analysis.
- The declared source and license are supplied by the operator and are not
  legally verified by the tool.
- This produces a candidate dataset only. Review it, then run the normal
  `stratagem-prepare-sft` workflow to deduplicate and split it before any
  separately authorized fine-tuning.
