# One bounded picture-training session for Stratagem's vision encoder.
#
# Runs on the owner's Windows runner, taking turns with text training
# (see .github/workflows/stratagem-image-training.yml and docs/MULTIMODAL.md).
# Each session does exactly one of these, then stops:
#   1. While the licence-checked COCO pictures are not all downloaded, it
#      downloads for up to the session length (resumable).
#   2. Otherwise it trains the vision encoder for up to the session length,
#      against a frozen copy of the text model. The live text checkpoint is
#      only read once, to make that copy, and never written.
#      Which text model: the old letter model until the word-piece model has
#      trained 20,000 steps, then a fixed copy of the word-piece model
#      (model/stratagem_model/vision_plan.py). The old picture run is kept.
#      After training it takes the picture report card (picture_card.py).
#
# STRATAGEM_IMAGE_SMOKE=1 runs a tiny CPU session on drawn shapes instead
# (used by CI on a GitHub-hosted Windows machine).

$ErrorActionPreference = "Continue"
if ($env:STRATAGEM_TRACE -eq "1") { Set-PSDebug -Trace 1 }  # CI: show each line as it runs

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$trainingRoot = [IO.Path]::GetFullPath($trainingRoot)
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$minutes = if ($env:STRATAGEM_IMAGE_SESSION_MINUTES) { [double]$env:STRATAGEM_IMAGE_SESSION_MINUTES } else { 18 }
$smoke = $env:STRATAGEM_IMAGE_SMOKE -eq "1"

$checkpointsDir = Join-Path $trainingRoot "checkpoints"
$imagesDir = Join-Path $trainingRoot "images\coco128"
$visionOut = if ($smoke) { Join-Path $trainingRoot "checkpoints\vision-smoke" } else { Join-Path $trainingRoot "checkpoints\vision-v1" }
$cardModel = $null
$planNote = $null
# Only for the CI check: extra vision_train arguments (a tiny model on small pictures).
$extraTrainArgs = if ($env:STRATAGEM_IMAGE_TRAIN_EXTRA_ARGS) { @($env:STRATAGEM_IMAGE_TRAIN_EXTRA_ARGS -split "\s+" | Where-Object { $_ }) } else { @() }

if ($minutes -le 0) { throw "STRATAGEM_IMAGE_SESSION_MINUTES must be positive." }
$null = New-Item -ItemType Directory -Force -Path $trainingRoot
$logsDir = Join-Path $trainingRoot "logs"
$null = New-Item -ItemType Directory -Force -Path $logsDir
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$sessionLog = Join-Path $logsDir "image-session-$stamp.log"
$summaryPath = if ($env:GITHUB_WORKSPACE) { Join-Path $env:GITHUB_WORKSPACE "image-session-summary.json" } else { Join-Path $trainingRoot "image-session-summary.json" }
$sessionStarted = [DateTime]::UtcNow
. (Join-Path $PSScriptRoot "session-report.ps1")

function Write-Summary {
    param([System.Collections.Specialized.OrderedDictionary]$Fields)
    $Fields["started_at_utc"] = $sessionStarted.ToString("o")
    $Fields["finished_at_utc"] = [DateTime]::UtcNow.ToString("o")
    $Fields["runner"] = $env:COMPUTERNAME
    $Fields["log"] = $sessionLog
    $Fields | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding UTF8
    if ($env:GITHUB_WORKSPACE -and (Test-Path -LiteralPath $sessionLog -PathType Leaf)) {
        Copy-Item -LiteralPath $sessionLog -Destination (Join-Path $env:GITHUB_WORKSPACE "image-session.log") -Force
    }
}

# Windows PowerShell 5.1 drops double quotes inside arguments it passes to a
# program, so Python snippets run from a temporary file, as in train-session.ps1.
function Invoke-PythonSnippet {
    param([string]$Code, [string[]]$Arguments = @())
    $id = [guid]::NewGuid().ToString("N")
    $snippet = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.py"
    $outFile = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.out"
    $errFile = Join-Path ([IO.Path]::GetTempPath()) "stratagem-$id.err"
    [IO.File]::WriteAllText($snippet, $Code, (New-Object System.Text.UTF8Encoding($false)))
    $argumentList = @('"' + $snippet + '"') + @($Arguments | Where-Object { $_ } | ForEach-Object { '"' + $_ + '"' })
    try {
        $process = Start-Process -FilePath $python -ArgumentList $argumentList -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $outFile -RedirectStandardError $errFile
        $global:LASTEXITCODE = $process.ExitCode
        if ($process.ExitCode -ne 0) {
            Write-Host "Python check failed (exit code $($process.ExitCode)):"
            Get-Content -LiteralPath $errFile | ForEach-Object { Write-Host "  $_" }
        }
        Get-Content -LiteralPath $outFile
    } finally {
        Remove-Item -LiteralPath $snippet, $outFile, $errFile -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-Logged {
    param([string[]]$Arguments, [string]$What)
    & $python @Arguments *> $sessionLog
    $code = $LASTEXITCODE
    Get-Content -LiteralPath $sessionLog
    if ($code -ne 0) { throw "$What failed with exit code $code. Full log: $sessionLog" }
}

Write-Host "Stratagem picture session"
Write-Host "Runner: $env:COMPUTERNAME / $env:USERNAME"
Write-Host "Training folder: $trainingRoot"
Write-Host "Session length: up to $minutes minutes"

Push-Location $modelDir
try {
    # The vision extra adds Pillow, which only decodes picture files.
    & $python -m pip install -e ".[vision]"
    if ($LASTEXITCODE -ne 0) { throw "Could not install Stratagem with the vision extra (exit code $LASTEXITCODE)." }

    $deviceProbe = @'
import json, torch
available = bool(torch.cuda.is_available())
print(json.dumps({"cuda_available": available,
                  "device_name": torch.cuda.get_device_name(0) if available else "CPU",
                  "torch_version": torch.__version__}))
'@
    $deviceJson = Invoke-PythonSnippet -Code $deviceProbe
    if ($LASTEXITCODE -ne 0 -or -not $deviceJson) { throw "Could not inspect the PyTorch/CUDA runtime." }
    $deviceInfo = $deviceJson | ConvertFrom-Json
    Write-Host "Device: $($deviceInfo.device_name) (PyTorch $($deviceInfo.torch_version))"
    if (-not $deviceInfo.cuda_available -and $env:STRATAGEM_ALLOW_CPU -ne "1") {
        throw "CUDA is unavailable in this runner account. Set STRATAGEM_ALLOW_CPU=1 only to test on a CPU."
    }

    if ($smoke) {
        $trainArgs = @(
            "-m", "stratagem_model.vision_train", "--tiny-lm", "--data", "synthetic",
            "--synthetic-count", "64", "--image-size", "32", "--patch-size", "8", "--vision-width", "32",
            "--vision-heads", "2", "--vision-layers", "1", "--batch-size", "8", "--steps", "6",
            "--warmup-steps", "2", "--checkpoint-every", "0", "--eval-samples", "1", "--device", "cpu",
            "--resume", "--out", $visionOut, "--max-minutes", "$minutes"
        )
    } else {
        $complete = Join-Path $imagesDir "COMPLETE.json"
        if (-not (Test-Path -LiteralPath $complete -PathType Leaf)) {
            Write-Host "Pictures are not all downloaded yet; this session downloads instead of training."
            Invoke-Logged -What "Picture download" -Arguments @(
                "-m", "stratagem_model.coco_fetch", "--out", $imagesDir, "--max-minutes", "$minutes"
            )
            $shards = @(Get-ChildItem -LiteralPath $imagesDir -Filter "images-*.pt" -ErrorAction SilentlyContinue).Count
            Write-Summary ([ordered]@{
                status = "downloading"
                finished_download = (Test-Path -LiteralPath $complete -PathType Leaf)
                shards = $shards
                images_dir = $imagesDir
            })
            Write-Host "Download session done ($shards shards so far)."
            Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
                kind = "picture-download"
                status = "downloading"
                started = $sessionStarted.ToString("o")
                finished = [DateTime]::UtcNow.ToString("o")
                minutes = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalMinutes, 1)
                note = $(if (Test-Path -LiteralPath $complete -PathType Leaf) { "All pictures are downloaded ($shards files); the next picture session trains." } else { "$shards picture files so far; the next picture session carries on downloading." })
                run = $env:GITHUB_RUN_ID
            })
            return
        }

        # Train against a fixed copy of the text model. The text checkpoint
        # changes every text session, and the vision checkpoint records the
        # exact model it was trained with. vision_plan picks the letter or the
        # word-piece model and makes that copy once.
        $history = Join-Path $logsDir "sessions.jsonl"
        $planJson = & $python -m stratagem_model.vision_plan session --checkpoints $checkpointsDir --history $history
        if ($LASTEXITCODE -ne 0 -or -not $planJson) { throw "Could not decide which text model the picture reader learns with." }
        $plan = ($planJson | Select-Object -Last 1) | ConvertFrom-Json
        $snapshot = $plan.snapshot
        $visionOut = $plan.out
        $cardModel = $plan.card_model
        $planNote = $plan.note
        Write-Host $plan.note
        if ($plan.made_snapshot) { Write-Host "Made a fixed copy of the text model for picture training: $snapshot (from $($plan.copied_from))" }

        $trainArgs = @(
            "-m", "stratagem_model.vision_train", "--lm-checkpoint", $snapshot, "--data", $imagesDir,
            "--out", $visionOut, "--resume", "--steps", "1000000", "--max-minutes", "$minutes",
            "--batch-size", "64", "--warmup-steps", "500", "--checkpoint-every", "1000", "--log-every", "100"
        )
        if ($plan.init_vision) {
            Write-Host "Starting the new picture reader from what the old one learned: $($plan.init_vision)"
            $trainArgs += @("--init-vision", $plan.init_vision)
        }
        $trainArgs += $extraTrainArgs
    }

    $reportPath = Join-Path $visionOut "vision_report.json"
    $previousStep = 0
    $previousLoss = $null
    if (Test-Path -LiteralPath $reportPath -PathType Leaf) {
        try {
            $previous = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
            $previousStep = [int]$previous.step
            $previousLoss = $previous.heldout_loss
        } catch { Write-Host "Could not read the last picture report; counting from step 0." }
    }
    Invoke-Logged -What "Picture training" -Arguments $trainArgs
    if (-not (Test-Path -LiteralPath $reportPath -PathType Leaf)) { throw "Picture training finished without writing $reportPath." }
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    if ([int]$report.step -lt 1 -or [double]::IsNaN([double]$report.heldout_loss)) { throw "Picture training did not produce a valid checkpoint." }
    Write-Summary ([ordered]@{
        status = "trained"
        device_name = $deviceInfo.device_name
        checkpoint = $visionOut
        step = [int]$report.step
        train_loss = $report.train_loss
        heldout_loss = $report.heldout_loss
        word_match = $report.word_match
        reads = $report.reads
        examples = $report.examples
    })
    Write-Host "Picture training reached step $($report.step); held-out caption loss $($report.heldout_loss)."

    # The picture report card: questions about pictures it never trained on.
    # A card that can't be taken never fails a finished session.
    $pictureCard = $null
    $pictureCardError = $null
    if ($cardModel -and $env:STRATAGEM_REPORT_CARD -ne "false") {
        $cardFile = Join-Path ([IO.Path]::GetTempPath()) "stratagem-picture-card-$stamp.md"
        $cardArgs = @("-m", "stratagem_model.picture_card", "--root", $trainingRoot, "--checkpoint", $visionOut,
            "--model", $cardModel, "--images", $imagesDir, "--step", "$([int]$report.step)", "--markdown", $cardFile)
        if ($env:GITHUB_WORKSPACE) { $cardArgs += @("--workspace", $env:GITHUB_WORKSPACE) }
        $env:PYTHONIOENCODING = "utf-8"
        $cardLimit = if ($env:STRATAGEM_PICTURE_CARD_SECONDS) { [int]$env:STRATAGEM_PICTURE_CARD_SECONDS } else { 600 }
        $cardOut = Join-Path $logsDir "picture-card-$stamp.log"
        $cardErr = Join-Path $logsDir "picture-card-$stamp.err.log"
        $quoted = @($cardArgs | ForEach-Object { '"' + $_ + '"' })
        Write-Host "Taking the picture report card (up to $cardLimit seconds)..."
        $cardProcess = Start-Process -FilePath $python -ArgumentList $quoted -NoNewWindow -PassThru `
            -RedirectStandardOutput $cardOut -RedirectStandardError $cardErr
        $null = $cardProcess.Handle  # keeps ExitCode readable in Windows PowerShell 5.1
        # A stuck card must never hold up the training PC.
        if (-not $cardProcess.WaitForExit(($cardLimit + 60) * 1000)) {
            try { $cardProcess.Kill() } catch { }
            $global:LASTEXITCODE = -1
        } else {
            $cardProcess.WaitForExit()
            $global:LASTEXITCODE = $cardProcess.ExitCode
        }
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $cardFile -PathType Leaf)) {
            # A plain string: Get-Content adds file properties to its text, and
            # Windows PowerShell's ConvertTo-Json then walks the whole drive
            # object graph (that stalled the session report).
            $pictureCard = [IO.File]::ReadAllText($cardFile, [Text.Encoding]::UTF8)
            Remove-Item -LiteralPath $cardFile -Force -ErrorAction SilentlyContinue
        } else {
            $pictureCardError = $(if ($LASTEXITCODE -eq -1) { "the picture report card took longer than $cardLimit seconds and was stopped" } else { "the picture report card could not be taken (exit code $LASTEXITCODE; see $cardErr)" })
            Write-Host "Could not take the picture report card: $pictureCardError. Last lines it wrote:"
            foreach ($part in @($cardOut, $cardErr)) {
                if (Test-Path -LiteralPath $part -PathType Leaf) { Get-Content -LiteralPath $part -Tail 30 | ForEach-Object { Write-Host "  $_" } }
            }
        }
    }
    $batchSize = if ($smoke) { 8 } else { 64 }
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
        kind = "pictures"
        status = "trained"
        started = $sessionStarted.ToString("o")
        finished = [DateTime]::UtcNow.ToString("o")
        minutes = [math]::Round(([DateTime]::UtcNow - $sessionStarted).TotalMinutes, 1)
        start_step = $previousStep
        end_step = [int]$report.step
        start_loss = $previousLoss
        end_loss = $report.heldout_loss
        word_match = $report.word_match
        seen = ([int]$report.step - $previousStep) * $batchSize
        seen_unit = "pictures"
        note = $(if ($planNote) { "$planNote Error score here is on pictures it never trained on." } else { "Error score here is on pictures it never trained on." })
        model = $(Split-Path -Leaf $visionOut)
        examples = $report.examples
        report_card = $pictureCard
        report_card_error = $pictureCardError
        run = $env:GITHUB_RUN_ID
    })
} catch {
    $failureMessage = $_.Exception.Message
    Write-Summary ([ordered]@{ status = "failed"; error = $failureMessage })
    Write-SessionReport -Python $python -TrainingRoot $trainingRoot -Entry ([ordered]@{
        kind = "pictures"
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
