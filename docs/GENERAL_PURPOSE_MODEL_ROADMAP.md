# Stratagem: General-Purpose Foundation Model Roadmap

## Product objective

Stratagem is intended to become an independently trained, general-purpose language model and agent runtime. Roleplay is one supported workload, not the product definition.

The target capability surface includes:

- Software engineering across major programming languages, frameworks, build systems, and repositories.
- General writing: books, fiction, editing, technical documentation, reports, and business communication.
- Research, summarization, mathematics, science, and structured reasoning.
- Tool use through MCP, function calling, APIs, files, and controlled local execution.
- Natural conversation, roleplay, long-running narratives, and consistent character behavior.

No individual dataset or benchmark should define the model's identity. The training mixture must balance general language, code, reasoning, writing, and tool-use examples.

## Architecture boundaries

Keep these concerns separate so each can evolve independently:

1. **Tokenizer and model:** Stratagem-owned vocabulary, model configuration, weights, inference, and checkpoint formats.
2. **Data pipeline:** source manifests, licensing/provenance, filtering, deduplication, quality labels, splits, and reproducible dataset versions.
3. **Training:** pretraining, supervised fine-tuning (SFT), preference optimization, checkpoint/resume, and evaluation gates.
4. **Agent runtime:** conversation state, tool schemas, MCP client, permissions, execution, result handling, retries, and audit logs.
5. **Product interfaces:** desktop UI, CLI, bridge/API, and future integrations. These must not make Ollama or another model runtime mandatory.

The model should emit structured tool-call intent. The runtime, not the model, validates permissions and executes the call. Tool output is returned as a typed conversation message before the model continues.

## Training stages

### Stage A — engineering baseline
- Keep model initialization, tokenizer, checkpoint, and deterministic tests reproducible.
- Add validation splits, metrics, and resource-aware mixed precision.
- Treat current byte tokenization as a correctness baseline, not the final vocabulary.

### Stage B — tokenizer and data foundations
- Train a Stratagem-owned BPE or equivalent subword tokenizer on a legally usable, representative corpus.
- Store dataset manifests with source, license, collection date, content hash, language, domain, and filtering decisions.
- Deduplicate exact and near-duplicate material; detect contamination between training and evaluation sets.
- Maintain separate train, validation, and held-out evaluation splits.

### Stage C — general pretraining
Build a balanced, documented mixture across:
- General prose and reference material.
- Code repositories and technical explanations with compatible licenses.
- Mathematics and structured reasoning.
- Creative and professional writing.
- Multilingual data if supported by the intended tokenizer and evaluation plan.

Avoid using tiny specialist datasets as general pretraining. Sysfix's 31 examples are a small domain seed and regression fixture, not a meaningful general foundation corpus.

### Stage D — instruction tuning
- Use explicit conversational message records.
- Compute loss on assistant targets, not user/system/tool context.
- Include multi-turn instructions, coding tasks, writing tasks, analysis, and tool-use trajectories.
- Keep tool-call examples structurally distinct from ordinary prose.
- Validate each domain separately to detect capability regressions.

The initial assistant-only SFT dataset utility is introduced alongside this roadmap. It is intentionally limited to text messages; structured tool-call schemas and a tool runtime are later milestones.

### Stage E — preference and agent training
- Use reviewed preference pairs and outcome-based signals only when provenance and consent are clear.
- Train tool selection and multi-step task behavior from safe, replayable traces.
- Evaluate correctness, tool-call validity, recovery, refusal boundaries, and unauthorized-action resistance.
- Never let training data bypass runtime permission checks.

### Stage F — evaluation and release gates
Maintain separate evaluation suites for:
- Code generation, debugging, tests, and repository-level changes.
- Writing quality, long-form consistency, and instruction adherence.
- Mathematics and reasoning.
- Research and factuality.
- MCP/tool-call schema accuracy and multi-step completion.
- General conversation and roleplay.
- Safety, privacy, and data memorization.

Report scores by domain and model revision. A single aggregate score can hide severe regressions.

## Dataset record contract

The initial SFT JSONL format is one JSON object per line:

```json
{
  "messages": [
    {"role": "system", "content": "Follow the requested format."},
    {"role": "user", "content": "Write a Rust function."},
    {"role": "assistant", "content": "fn example() {}"}
  ],
  "metadata": {
    "domain": "code",
    "source": "owned-or-licensed-source",
    "license": "documented-license",
    "quality": "reviewed"
  }
}
```

Supported message roles in the initial utility are `system`, `user`, `assistant`, and `tool`. Only assistant message content and assistant end-of-turn markers contribute to SFT loss. Metadata is retained by source datasets and is not currently consumed by the trainer.

For future tool-use data, add explicit structured fields such as tool name, validated arguments, call ID, and result linkage. Do not encode executable authority in free-form text.

## Hardware and scale

The current RTX 5070 12 GB system is appropriate for small experiments, tokenizer work, data processing, evaluation, and compact-model fine-tuning with carefully selected sequence and batch sizes. It is not a realistic single-GPU platform for competitive foundation-scale pretraining.

Design now for resumable jobs, dataset versioning, mixed precision, and future multi-GPU execution. Do not make the self-hosted runner schedule unattended training until a representative, reviewed corpus and safe resource limits are configured.

## Immediate next milestones

1. Assistant-only SFT dataset and loss masking.
2. Unit-tested data validation, provenance manifests, deduplication, and train/validation splitting.
3. Tokenizer training and tokenizer compatibility/version migration.
4. Validation metrics and small-domain regression suites.
5. Structured tool-call message format and MCP runtime boundary.
6. General-purpose data mixture and scaling plan.
