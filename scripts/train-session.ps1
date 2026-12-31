# Keep PowerShell's native-command stderr behavior from turning harmless
# PyTorch/pip warnings into terminating errors. Every external exit code and
# every checkpoint transition is checked explicitly below.
$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$trainingRoot = [IO.Path]::GetFullPath($trainingRoot)
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$corpus = [IO.Path]::GetFullPath($corpus)
$validationCorpus = $env:STRATAGEM_VALIDATION_CORPUS_PATH
if ($validationCorpus) { $validationCorpus = [IO.Path]::GetFullPath($validationCorpus) }
# Since Dec 2026 the text model reads word pieces from its own word splitter
# (model/stratagem_model/stratagem_bpe.py). The older letter-by-letter run in
# checkpoints\stratagem-60m is left as it was. Which size of model trains
# (and where) comes from model/text_model.json, read below once the model
# package is installed (model/stratagem_model/model_sizes.py).
$modelName = "stratagem-bpe"
$checkpointsDir = Join-Path $trainingRoot "checkpoints"
$checkpoint = Join-Path $checkpointsDir $modelName
$tokenizerPath = if ($env:STRATAGEM_TOKENIZER_PATH) { $env:STRATAGEM_TOKENIZER_PATH } else { Join-Path $trainingRoot "tokenizer\stratagem-words-16k.json" }
$tokenizerPath = [IO.Path]::GetFullPath($tokenizerPath)
$tokenCacheDir = Join-Path $trainingRoot "token-cache"
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$steps = if ($env:STRATAGEM_SESSION_STEPS) { [int]$env:STRATAGEM_SESSION_STEPS } else { 1000000 }
$minutes = if ($env:STRATAGEM_SESSION_MINUTES) { [double]$env:STRATAGEM_SESSION_MINUTES } else { 18 }

if (-not (Test-Path -LiteralPath $corpus -PathType Leaf)) {
    throw "Training corpus not found at '$corpus'. Set STRATAGEM_CORPUS_PATH to a UTF-8 text corpus you are licensed to use."
}
if ($validationCorpus -and -not (Test-Path -LiteralPath $validationCorpus -PathType Leaf)) {
    throw "Validation corpus not found at '$validationCorpus'. Set STRATAGEM_VALIDATION_CORPUS_PATH to a separate UTF-8 held-out corpus."
}
if ($validationCorpus -and [IO.Path]::GetFullPath($validationCorpus) -eq [IO.Path]::GetFullPath($corpus)) {
    throw "Training and validation corpus paths must be different."
}
if ($steps -lt 1) { throw "STRATAGEM_SESSION_STEPS must be positive." }
if ($minutes -le 0) { throw "STRATAGEM_SESSION_MINUTES must be positive." }

$null = New-Item -ItemType Directory -Force -Path $trainingRoot
$logsDir = Join-Path $trainingRoot "logs"
$null = New-Item -ItemType Directory -Force -Path $logsDir
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$trainingLog = Join-Path $logsDir "training-$stamp.log"
$summaryPath = if ($env:GITHUB_WORKSPACE) { Join-Path $env:GITHUB_WORKSPACE "training-session-summary.json" } else { Join-Path $trainingRoot "training-session-summary.json" }
$sessionStarted = [DateTime]::UtcNow
. (Join-Path $PSScriptRoot "session-report.ps1")
$archivedNote = ""

Write-Host "Stratagem training session"
Write-Host "Runner: $env:COMPUTERNAME / $env:USERNAME"
Write-Host "Corpus: $corpus"
if ($validationCorpus) { Write-Host "Validation corpus: $validationCorpus" } else { Write-Host "Validation: not configured (set STRATAGEM_VALIDATION_CORPUS_PATH to enable)" }
Write-Host "Steps this session: up to $steps, for at most $minutes minutes"

# Windows PowerShell 5.1 drops the double quotes inside an argument it passes
# to a program, so a Python snippet given with "python -c" arrives broken
# (for example "cuda_available" turns into a bare name). Run each snippet from
# a temporary .py file instead.
function Invoke-PythonSnippet {
    param([string]$Code, [string[]]$Arguments = @())
    $id = [guid]::NewGuid().ToString("N")
    $snippet = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.py"
    $outFile = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.out"
    $errFile = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.err"
    [IO.File]::WriteAllText($snippet, $Code, (New-Object System.Text.UTF8Encoding($false)))
    $argumentList = @('"' + $snippet + '"') + @($Arguments | Where-Object { $_ } | ForEach-Object { '"' + $_ + '"' })
    try {
        # Start-Process keeps Python's stderr out of PowerShell's error stream
        # and returns the real exit code.
        $process = Start-Process -FilePath $python -ArgumentList $argumentList -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        $global:LASTEXITCODE = $process.ExitCode
        $empty = -not (Test-Path -LiteralPath $outFile) -or (Get-Item -LiteralPath $outFile).Length -eq 0
        if ($process.ExitCode -ne 0 -or $empty) {
            Write-Host "Python check failed (exit code $($process.ExitCode)):"
            Get-Content -LiteralPath $errFile | ForEach-Object { Write-Host "  $_" }
        }
        Get-Content -LiteralPath $outFile
    } finally {
        Remove-Item -LiteralPath $snippet, $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

Push-Location $modelDir
try {
    & $python -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw "Could not install Stratagem model dependencies (exit code $LASTEXITCODE)." }

    # Which text model size trains this session. Changing the size in
    # model/text_model.json moves the old model aside (never deletes it).
    # (The CI check's tiny model keeps the fixed folder.)
    if ($env:STRATAGEM_TINY_MODEL -ne "1") {
        $sizePlanJson = & $python -m stratagem_model.model_sizes --session-plan $checkpointsDir
        if ($LASTEXITCODE -ne 0 -or -not $sizePlanJson) { throw "Could not read which text model size to train (model/text_model.json)." }
        $sizePlan = ($sizePlanJson | Select-Object -Last 1) | ConvertFrom-Json
        $checkpoint = $sizePlan.checkpoint
        $modelName = $sizePlan.label
        $sizeNotes = @($sizePlan.notes)
        foreach ($note in $sizeNotes) { Write-Host $note }
        if ($sizeNotes.Count -gt 0) { $archivedNote = ($sizeNotes -join " ") }
        Write-Host "Text model: $($sizePlan.size)$(if ($sizePlan.trial) { ' (trial)' })"
    }
    Write-Host "Checkpoint: $checkpoint"

    $deviceProbe = @'
import json, torch
available = bool(torch.cuda.is_available())
device = torch.cuda.get_device_properties(0) if available else None
print(json.dumps({
    "cuda_available": available,
    "device_name": torch.cuda.get_device_name(0) if available else "CPU",
    "device_capability": list(torch.cuda.get_device_capability(0)) if available else None,
    "device_memory_bytes": int(device.total_memory) if device else None,
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda
}))
'@
    $deviceJson = Invoke-PythonSnippet -Code $deviceProbe
    if ($LASTEXITCODE -ne 0 -or -not $deviceJson) { throw "Could not inspect the PyTorch/CUDA runtime." }
    try { $deviceInfo = $deviceJson | ConvertFrom-Json } catch { throw "PyTorch device probe returned invalid JSON: $deviceJson" }
    Write-Host "PyTorch: $($deviceInfo.torch_version); CUDA runtime: $($deviceInfo.cuda_version)"
    Write-Host "Training device: $($deviceInfo.device_name)"
    if (-not $deviceInfo.cuda_available -and $env:STRATAGEM_ALLOW_CPU -ne "1") {
        throw "CUDA is unavailable in this runner account. Install CUDA-enabled PyTorch, or set STRATAGEM_ALLOW_CPU=1 to explicitly permit CPU training."
    }
    if (-not $deviceInfo.cuda_available) { Write-Warning "CPU training explicitly enabled; this will be substantially slower." }

    # The word splitter is learned once from the training text and then kept,
    # because a different splitter would mean starting training over.
    if (-not (Test-Path -LiteralPath $tokenizerPath -PathType Leaf)) {
        $vocab = if ($env:STRATAGEM_TINY_MODEL -eq "1") { "600" } else { "16384" }
        $sampleMb = if ($env:STRATAGEM_TINY_MODEL -eq "1") { "2" } else { "400" }
        Write-Host "Learning Stratagem's word splitter ($vocab word pieces) from $sampleMb MB of the training text..."
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $tokenizerPath)
        & $python -m stratagem_model.tokenizer_train --input $corpus --out $tokenizerPath --vocab-size $vocab --sample-mb $sampleMb
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $tokenizerPath -PathType Leaf)) { throw "Could not learn the word splitter (exit code $LASTEXITCODE)." }
    }
    Write-Host "Word splitter: $tokenizerPath"
    # Learning the splitter happens once; take its time out of this session's
    # training so the job stays inside its time limit.
    $trainMinutes = [math]::Max(3, $minutes - ([DateTime]::UtcNow - $sessionStarted).TotalMinutes + 1)

    $trainArgs = @(
        "-m", "stratagem_model.train",
        "--data", $corpus,
        "--tokenizer", $tokenizerPath,
        "--token-cache-dir", $tokenCacheDir,
        "--out", $checkpoint,
        "--steps", "$steps",
        "--checkpoint-every", "500",
        "--max-minutes", ([string][math]::Round($trainMinutes, 2))
    )
    if ($env:STRATAGEM_TINY_MODEL -eq "1") {
        # Only for the CI check of this script on a CPU-only Windows machine.
        # Context 128 so the chat session check can fine-tune this tiny model on short chats.
        $trainArgs += @("--context", "128", "--width", "32", "--heads", "2", "--layers", "1", "--batch-size", "2", "--grad-accum", "1", "--warmup-steps", "2")
        $tokensPerStep = 128 * 2 * 1
    } else {
        # Word-piece model (Dec 2026): a 2048-piece reading window (about 8,000
        # letters, 16x the old 512 letters). The learning rate warms up, then
        # slowly falls to a tenth over 100,000 steps and stays there: the old
        # letter model trained at a constant rate and fell apart twice.
        # --fit-memory halves the micro-batch if the graphics card runs short.
        # The settings for each size are in model/stratagem_model/model_sizes.py.
        $trainArgs += @($sizePlan.args | ForEach-Object { [string]$_ })
        $tokensPerStep = [int]$sizePlan.tokens_per_step
    }
    if ($validationCorpus) { $trainArgs += @("--validation-data", $validationCorpus) }

    # Used before training (to decide whether to resume) and after it (to
    # verify the saved checkpoint), so define it for both paths.
    $checkpointProbe = @'
import hashlib, json, sys, torch
state_path, corpus_path = sys.argv[1], sys.argv[2]
validation_path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
state = torch.load(state_path, map_location="cpu", weights_only=True)
print(json.dumps({
    "corpus_sha256": sha256(corpus_path),
    "saved_corpus_sha256": state.get("corpus_sha256"),
    "validation_corpus_sha256": sha256(validation_path) if validation_path else None,
    "saved_validation_corpus_sha256": state.get("validation_corpus_sha256"),
    "step": int(state.get("step", -1))
}))
'@

    # If the last session's loss shows training had gone wrong, move the
    # broken run aside and start again from the last good copy (see
    # model/stratagem_model/train_guard.py). Nothing is deleted.
    $history = Join-Path $logsDir "sessions.jsonl"
    $snapshot = Join-Path $trainingRoot "checkpoints\vision-lm-snapshot"
    $restoreFrom = $null
    $guardJson = & $python -m stratagem_model.train_guard before --checkpoint $checkpoint --history $history --snapshot $snapshot --label $modelName
    if ($LASTEXITCODE -ne 0 -or -not $guardJson) { throw "Could not check whether training had gone wrong." }
    $guard = ($guardJson | Select-Object -Last 1) | ConvertFrom-Json
    if ($guard.warning) { Write-Warning $guard.warning }
    if ($guard.action -eq "restore") {
        $restoreFrom = $guard.init_from
        $archivedNote = (@($archivedNote, $guard.note) | Where-Object { $_ }) -join " "
        Write-Host $guard.note
    } elseif ($guard.action -eq "repaired") {
        # A restart or power cut cut the checkpoint short. The guard kept the
        # damaged run aside and put the last good copy back, so the normal
        # resume below carries on from that copy.
        $archivedNote = (@($archivedNote, $guard.note) | Where-Object { $_ }) -join " "
        Write-Host $guard.note
    } elseif ($guard.moved_damaged_run_to) {
        $archivedNote = (@($archivedNote, "The checkpoint was cut short and there was no good copy, so a new run started; the damaged run was kept.") | Where-Object { $_ }) -join " "
    }

    $statePath = Join-Path $checkpoint "training_state.pt"
    $initialStep = 0
    if (Test-Path -LiteralPath $statePath -PathType Leaf) {
        # Hash and inspect the checkpoint through Python, which is already a
        # required runtime dependency. This avoids relying on optional
        # PowerShell cmdlets such as Get-FileHash on a self-hosted runner.

        $checkpointJson = Invoke-PythonSnippet -Code $checkpointProbe -Arguments @($statePath, $corpus, $validationCorpus)
        if ($LASTEXITCODE -ne 0 -or -not $checkpointJson) { throw "Could not inspect the existing checkpoint '$statePath'." }
        try { $checkpointInfo = $checkpointJson | ConvertFrom-Json } catch { throw "Checkpoint inspection returned invalid JSON: $checkpointJson" }
        if (-not $checkpointInfo.saved_corpus_sha256 -or [int]$checkpointInfo.step -lt 0) {
            throw "Existing checkpoint is missing its corpus hash or global step. It has been left untouched at '$statePath'."
        }
        if ($checkpointInfo.saved_corpus_sha256 -eq $checkpointInfo.corpus_sha256 -and $checkpointInfo.saved_validation_corpus_sha256 -eq $checkpointInfo.validation_corpus_sha256) {
            $initialStep = [int]$checkpointInfo.step
            $trainArgs += "--resume"
            Write-Host "Verified training and validation corpus hashes. Resuming from global step $initialStep."
        } else {
            $archive = "$checkpoint-$($checkpointInfo.saved_corpus_sha256.Substring(0, 12))"
            if (Test-Path -LiteralPath $archive) { $archive = "$archive-$(Get-Date -Format yyyyMMddHHmmss)" }
            Write-Host "Training or validation corpus changed. Preserving the previous run at '$archive' and initializing from its model weights."
            Move-Item -LiteralPath $checkpoint -Destination $archive -ErrorAction Stop
            $initialStep = [int]$checkpointInfo.step
            $archivedNote = (@($archivedNote, "The training text changed. Training carried on from step $initialStep with what it had learned; the previous copy was kept.") | Where-Object { $_ }) -join " "
            $trainArgs += @("--init-from", $archive, "--continue-step", "$initialStep")
        }
    } elseif ($restoreFrom) {
        $trainArgs += @("--init-from", $restoreFrom)
    } else {
        Write-Host "No existing training state found; starting a new run."
    }

    # Capture both streams in a durable local log, then replay it into the
    # Actions log. Native exit status is checked immediately after Python exits.
    & $python @trainArgs *> $trainingLog
    $trainingExitCode = $LASTEXITCODE
    Get-Content -LiteralPath $trainingLog
    if ($trainingExitCode -ne 0) { throw "Stratagem training failed with exit code $trainingExitCode. Full log: $trainingLog" }

    if (-not (Test-Path -LiteralPath $statePath -PathType Leaf) -or -not (Test-Path -LiteralPath (Join-Path $checkpoint "model.pt") -PathType Leaf)) {
        throw "Training exited successfully but did not produce both training_state.pt and model.pt."
    }

    $finalJson = Invoke-PythonSnippet -Code $checkpointProbe -Arguments @($statePath, $corpus, $validationCorpus)
    if ($LASTEXITCODE -ne 0 -or -not $finalJson) { throw "Could not verify the checkpoint after training." }
    try { $finalInfo = $finalJson | ConvertFrom-Json } catch { throw "Final checkpoint verification returned invalid JSON: $finalJson" }
    if ($finalInfo.saved_corpus_sha256 -ne $finalInfo.corpus_sha256) {
        throw "Final checkpoint corpus hash does not match the current corpus. The checkpoint is not considered valid."
    }
    if ($finalInfo.saved_validation_corpus_sha256 -ne $finalInfo.validation_corpus_sha256) {
        throw "Final checkpoint validation corpus hash does not match the configured held-out corpus. The checkpoint is not considered valid."
    }
    $finalStep = [int]$finalInfo.step
    if ($finalStep -le $initialStep) {
        throw "Training did not advance the global step (before=$initialStep, after=$finalStep)."
    }

    $lastMetric = $null
    $metricLines = Select-String -LiteralPath $trainingLog -Pattern '^step\s+(\d+)\s+\|\s+session\s+(\d+)/(\d+)\s+\|\s+loss\s+([0-9.eE+-]+)\s+\|\s+ppl\s+([0-9.eE+-]+)\s+\|\s+lr\s+([0-9.eE+-]+)\s+\|\s+grad-norm\s+([0-9.eE+-]+)'
    if ($metricLines) {
        $match = [regex]::Match($metricLines[-1].Line, '^step\s+(\d+)\s+\|\s+session\s+(\d+)/(\d+)\s+\|\s+loss\s+([0-9.eE+-]+)\s+\|\s+ppl\s+([0-9.eE+-]+)\s+\|\s+lr\s+([0-9.eE+-]+)\s+\|\s+grad-norm\s+([0-9.eE+-]+)')
        if ($match.Success) {
            $lastMetric = [ordered]@{
                global_step = [int]$match.Groups[1].Value
                session_step = [int]$match.Groups[2].Value
                requested_steps = [int]$match.Groups[3].Value
                loss = [double]$match.Groups[4].Value
                perplexity = [double]$match.Groups[5].Value
                learning_rate = [double]$match.Groups[6].Value
                gradient_norm = [double]$match.Groups[7].Value
            }
        }
    }
    if (-not $lastMetric) {
        throw "Training advanced the checkpoint but emitted no parseable loss/learning-rate/gradient metrics. The run is not considered verified."
    }
    $firstMatch = [regex]::Match($metricLines[0].Line, 'loss\s+([0-9.eE+-]+)')
    $firstLoss = if ($firstMatch.Success) { [double]$firstMatch.Groups[1].Value } else { $null }
    if ($lastMetric.global_step -ne $finalStep) {
        throw "The final training metric step ($($lastMetric.global_step)) does not match the saved checkpoint step ($finalStep)."
    }
    if ([double]::IsNaN($lastMetric.loss) -or [double]::IsInfinity($lastMetric.loss) -or [double]::IsNaN($lastMetric.gradient_norm) -or [double]::IsInfinity($lastMetric.gradient_norm) -or $lastMetric.loss -lt 0 -or $lastMetric.gradient_norm -lt 0) {
        throw "Training emitted invalid loss or gradient-norm metrics."
    }
    $validationMetric = $null
    if ($validationCorpus) {
        $validationLines = Select-String -LiteralPath $trainingLog -Pattern '^validation\s+\|\s+loss\s+([0-9.eE+-]+)\s+\|\s+ppl\s+([0-9.eE+-]+)'
        if ($validationLines) {
            $validationMatch = [regex]::Match($validationLines[-1].Line, '^validation\s+\|\s+loss\s+([0-9.eE+-]+)\s+\|\s+ppl\s+([0-9.eE+-]+)')
            if ($validationMatch.Success) {
                $validationMetric = [ordered]@{ loss = [double]$validationMatch.Groups[1].Value; perplexity = [double]$validationMatch.Groups[2].Value }
            }
        }
        if (-not $validationMetric) { throw "A validation corpus was configured, but no validation loss/perplexity was emitted." }
        if ([double]::IsNaN($validationMetric.loss) -or [double]::IsInfinity($validationMetric.loss) -or [double]::IsNaN($validationMetric.perplexity) -or [double]::IsInfinity($validationMetric.perplexity) -or $validationMetric.loss -lt 0 -or $validationMetric.perplexity -lt 0) {
            throw "Training emitted invalid validation loss/perplexity metrics."
        }
    }

    $afterJson = & $python -m stratagem_model.train_guard after --checkpoint $checkpoint --history $history --loss "$($lastMetric.loss)" --label $modelName
    if ($LASTEXITCODE -eq 0 -and $afterJson) {
        $afterGuard = ($afterJson | Select-Object -Last 1) | ConvertFrom-Json
        if ($afterGuard.healthy) { Write-Host "Training looks normal; kept a good copy in $checkpoint-good." }
        else { Write-Warning "This session's loss ($($lastMetric.loss)) is far above the usual ($($afterGuard.usual_loss)). The next session will go back to the last good copy." }
    } else {
        Write-Warning "Could not check this session's loss against earlier sessions."
    }

    $artifactLogPath = if ($env:GITHUB_WORKSPACE) { Join-Path $env:GITHUB_WORKSPACE "training-session.log" } else { $trainingLog }
    if ($env:GITHUB_WORKSPACE) { Copy-Item -LiteralPath $trainingLog -Destination $artifactLogPath -Force }

    $summary = [ordered]@{
        status = "success"
        started_at_utc = $sessionStarted.ToString("o")
        completed_at_utc = [DateTime]::UtcNow.ToString("o")
        elapsed_seconds = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalSeconds, 2)
        runner = $env:COMPUTERNAME
        runner_user = $env:USERNAME
        python = $python
        torch_version = $deviceInfo.torch_version
        cuda_version = $deviceInfo.cuda_version
        cuda_available = [bool]$deviceInfo.cuda_available
        device_name = $deviceInfo.device_name
        device_memory_bytes = $deviceInfo.device_memory_bytes
        corpus_path = $corpus
        corpus_sha256 = $finalInfo.corpus_sha256
        validation_corpus_path = $validationCorpus
        validation_corpus_sha256 = $finalInfo.validation_corpus_sha256
        checkpoint_path = $checkpoint
        previous_global_step = $initialStep
        global_step = $finalStep
        steps_completed = ($finalStep - $initialStep)
        final_metrics = $lastMetric
        validation_metrics = $validationMetric
        training_log = $trainingLog
        training_log_artifact = $artifactLogPath
    }
    $summary | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    Write-Host "Verified training checkpoint at global step $finalStep (advanced $($finalStep - $initialStep) steps)."
    Write-Host "Session summary: $summaryPath"
    Write-Host "Training log: $trainingLog"
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -SampleFrom $checkpoint -Entry ([ordered]@{
        kind = "text"
        status = "success"
        started = $sessionStarted.ToString("o")
        finished = [DateTime]::UtcNow.ToString("o")
        minutes = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalMinutes, 1)
        start_step = $initialStep
        end_step = $finalStep
        start_loss = $firstLoss
        end_loss = $lastMetric.loss
        seen = ($finalStep - $initialStep) * $tokensPerStep
        seen_unit = "word pieces of text"
        model = $modelName
        note = $archivedNote
        run = $env:GITHUB_RUN_ID
    })
} catch {
    $failureMessage = $_.Exception.Message
    if ($env:GITHUB_WORKSPACE) {
        if (Test-Path -LiteralPath $trainingLog -PathType Leaf) {
            Copy-Item -LiteralPath $trainingLog -Destination (Join-Path $env:GITHUB_WORKSPACE "training-session.log") -Force
        }
        $failureSummary = [ordered]@{
            status = "failed"
            started_at_utc = $sessionStarted.ToString("o")
            failed_at_utc = [DateTime]::UtcNow.ToString("o")
            runner = $env:COMPUTERNAME
            error = $failureMessage
            training_log = $trainingLog
        }
        $failureSummary | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    }
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
        kind = "text"
        model = $modelName
        status = "failed"
        started = $sessionStarted.ToString("o")
        finished = [DateTime]::UtcNow.ToString("o")
        minutes = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalMinutes, 1)
        error = $failureMessage
        run = $env:GITHUB_RUN_ID
    })
    throw
} finally {
    Pop-Location
}
