# One chat training session on the training PC (see docs/CHAT_DATA.md).
# Builds the chat data the first time, fine-tunes a fresh copy of the newest
# book-and-code model on it, keeps the result as checkpoints\stratagem-chat
# when it answers held-out questions better, and writes the session report.
$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$trainingRoot = [IO.Path]::GetFullPath($trainingRoot)
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$minutes = if ($env:STRATAGEM_CHAT_MINUTES) { [double]$env:STRATAGEM_CHAT_MINUTES } else { 17 }
$logsDir = Join-Path $trainingRoot "logs"
$null = New-Item -ItemType Directory -Force -Path $logsDir
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$sessionLog = Join-Path $logsDir "chat-$stamp.log"
$fineTuneLog = Join-Path $logsDir "chat-finetune-$stamp.log"
$resultPath = Join-Path $logsDir "chat-result-$stamp.json"
$summaryPath = if ($env:GITHUB_WORKSPACE) { Join-Path $env:GITHUB_WORKSPACE "training-session-summary.json" } else { Join-Path $trainingRoot "training-session-summary.json" }
$sessionStarted = [DateTime]::UtcNow
. (Join-Path $PSScriptRoot "session-report.ps1")

Write-Host "Stratagem chat session"
Write-Host "Runner: $env:COMPUTERNAME / $env:USERNAME"
Write-Host "Training folder: $trainingRoot"
Write-Host "Time limit: $minutes minutes"

Push-Location $modelDir
try {
    & $python -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw "Could not install Stratagem model dependencies (exit code $LASTEXITCODE)." }

    # Windows PowerShell 5.1 breaks quotes in "python -c", so run the check from a file.
    $probe = Join-Path ([IO.Path]::GetTempPath()) "stratagem-chat-probe-$stamp.py"
    [IO.File]::WriteAllText($probe, "import torch`nprint('cuda' if torch.cuda.is_available() else 'cpu')`n", (New-Object System.Text.UTF8Encoding($false)))
    $device = (& $python $probe 2>$null | Select-Object -Last 1)
    Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
    if (-not $device) { throw "Could not inspect the PyTorch/CUDA runtime." }
    Write-Host "Training device: $device"
    if ($device -ne "cuda" -and $env:STRATAGEM_ALLOW_CPU -ne "1") {
        throw "CUDA is unavailable in this runner account. Install CUDA-enabled PyTorch, or set STRATAGEM_ALLOW_CPU=1 to explicitly permit CPU training."
    }

    $sessionArgs = @("-m", "stratagem_model.chat_session", "--training-root", $trainingRoot,
        "--result", $resultPath, "--log", $fineTuneLog, "--minutes", "$minutes")
    if ($env:STRATAGEM_TINY_MODEL -eq "1") {
        # Only for the CI check of this script on a CPU-only Windows machine.
        $sessionArgs += @("--context", "128", "--batch-size", "2", "--grad-accum", "1", "--steps", "3", "--eval-every", "2", "--warmup-steps", "1", "--min-base-steps", "0")
        $examplesPerStep = 2
    } else {
        $examplesPerStep = 32
    }
    if ($env:STRATAGEM_CHAT_TREES) { $sessionArgs += @("--trees", $env:STRATAGEM_CHAT_TREES) }

    $env:PYTHONIOENCODING = "utf-8"
    & $python @sessionArgs *> $sessionLog
    $exitCode = $LASTEXITCODE
    Get-Content -LiteralPath $sessionLog -Encoding UTF8
    if ($exitCode -ne 0) { throw "Chat session failed with exit code $exitCode. Full log: $sessionLog" }
    if (-not (Test-Path -LiteralPath $resultPath -PathType Leaf)) { throw "Chat session finished without writing its result." }
    $result = Get-Content -LiteralPath $resultPath -Raw -Encoding UTF8 | ConvertFrom-Json

    $kind = if ($result.status -eq "data-only") { "chat-data" } elseif ($result.status -eq "skipped") { "chat-skipped" } else { "chat" }
    if ($kind -eq "chat" -and [int]$result.steps_completed -lt 1) { throw "The chat session did not train." }
    if ($env:GITHUB_WORKSPACE) { Copy-Item -LiteralPath $sessionLog -Destination (Join-Path $env:GITHUB_WORKSPACE "training-session.log") -Force }

    $summary = [ordered]@{
        status = "success"
        kind = $kind
        started_at_utc = $sessionStarted.ToString("o")
        completed_at_utc = [DateTime]::UtcNow.ToString("o")
        runner = $env:COMPUTERNAME
        steps_completed = [int]$result.steps_completed
        heldout_start = $result.heldout_start
        heldout_best = $result.heldout_best
        kept_new_model = $result.kept_new_model
        chat_checkpoint = (Join-Path $trainingRoot "checkpoints\stratagem-chat")
        log = $sessionLog
    }
    $summary | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $summaryPath -Encoding UTF8

    $notes = @()
    if ($result.data.built_now) { $notes += "Built the chat data this session: $($result.data.train_records) conversations to learn from, $($result.data.validation_records) held out." }
    if ($result.note) { $notes += $result.note }
    if ($result.likes_note) { $notes += "Your likes: $($result.likes_note)" }
    if ($result.preference_step -and $result.preference_step.reason) { $notes += "Liked-vs-disliked step $(if ($result.preference_step.kept) { 'kept' } else { 'not kept' }): $($result.preference_step.reason)." }
    if ($result.kept_reason) { $notes += "Kept the new chat model? $(if ($result.kept_new_model) { 'Yes' } else { 'No' }): $($result.kept_reason)." }
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
        kind = $kind
        status = "success"
        started = $sessionStarted.ToString("o")
        finished = [DateTime]::UtcNow.ToString("o")
        minutes = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalMinutes, 1)
        start_step = 0
        end_step = [int]$result.steps_completed
        start_loss = $result.heldout_start
        end_loss = $result.heldout_best
        heldout_loss = $result.heldout_kept
        heldout_what = "chat questions it never trained on (kept model)"
        seen = [int]$result.steps_completed * $examplesPerStep
        seen_unit = "chat examples"
        note = ($notes -join " ")
        chat_samples = @($result.samples)
        sample_error = $result.sample_error
        run = $env:GITHUB_RUN_ID
    })
} catch {
    $failureMessage = $_.Exception.Message
    if ($env:GITHUB_WORKSPACE) {
        if (Test-Path -LiteralPath $sessionLog -PathType Leaf) {
            Copy-Item -LiteralPath $sessionLog -Destination (Join-Path $env:GITHUB_WORKSPACE "training-session.log") -Force
        }
        [ordered]@{ status = "failed"; kind = "chat"; failed_at_utc = [DateTime]::UtcNow.ToString("o"); error = $failureMessage; log = $sessionLog } |
            ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    }
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
        kind = "chat"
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
