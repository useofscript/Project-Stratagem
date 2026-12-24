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
#
# STRATAGEM_IMAGE_SMOKE=1 runs a tiny CPU session on drawn shapes instead
# (used by CI on a GitHub-hosted Windows machine).

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$trainingRoot = [IO.Path]::GetFullPath($trainingRoot)
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$minutes = if ($env:STRATAGEM_IMAGE_SESSION_MINUTES) { [double]$env:STRATAGEM_IMAGE_SESSION_MINUTES } else { 18 }
$smoke = $env:STRATAGEM_IMAGE_SMOKE -eq "1"

$textCheckpoint = Join-Path $trainingRoot "checkpoints\stratagem-60m"
$snapshot = Join-Path $trainingRoot "checkpoints\vision-lm-snapshot"
$imagesDir = Join-Path $trainingRoot "images\coco128"
$visionOut = if ($smoke) { Join-Path $trainingRoot "checkpoints\vision-smoke" } else { Join-Path $trainingRoot "checkpoints\vision-v1" }

if ($minutes -le 0) { throw "STRATAGEM_IMAGE_SESSION_MINUTES must be positive." }
$null = New-Item -ItemType Directory -Force -Path $trainingRoot
$logsDir = Join-Path $trainingRoot "logs"
$null = New-Item -ItemType Directory -Force -Path $logsDir
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$sessionLog = Join-Path $logsDir "image-session-$stamp.log"
$summaryPath = if ($env:GITHUB_WORKSPACE) { Join-Path $env:GITHUB_WORKSPACE "image-session-summary.json" } else { Join-Path $trainingRoot "image-session-summary.json" }
$sessionStarted = [DateTime]::UtcNow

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
            return
        }

        # Train against a fixed copy of the text model. The text checkpoint
        # changes every text session, and the vision checkpoint records the
        # exact model it was trained with.
        if (-not (Test-Path -LiteralPath (Join-Path $snapshot "model.pt") -PathType Leaf)) {
            foreach ($name in @("config.json", "tokenizer.json", "model.pt")) {
                if (-not (Test-Path -LiteralPath (Join-Path $textCheckpoint $name) -PathType Leaf)) {
                    throw "The text model is missing $name in '$textCheckpoint'; picture training needs a trained text model."
                }
            }
            $partial = "$snapshot.partial"
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Recurse -Force }
            $null = New-Item -ItemType Directory -Force -Path $partial
            foreach ($name in @("config.json", "tokenizer.json", "model.pt")) {
                Copy-Item -LiteralPath (Join-Path $textCheckpoint $name) -Destination (Join-Path $partial $name) -ErrorAction Stop
            }
            Move-Item -LiteralPath $partial -Destination $snapshot -ErrorAction Stop
            Write-Host "Made a fixed copy of the text model for picture training: $snapshot"
        }

        $trainArgs = @(
            "-m", "stratagem_model.vision_train", "--lm-checkpoint", $snapshot, "--data", $imagesDir,
            "--out", $visionOut, "--resume", "--steps", "1000000", "--max-minutes", "$minutes",
            "--batch-size", "64", "--warmup-steps", "500", "--checkpoint-every", "1000", "--log-every", "100"
        )
    }

    Invoke-Logged -What "Picture training" -Arguments $trainArgs
    $reportPath = Join-Path $visionOut "vision_report.json"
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
        examples = $report.examples
    })
    Write-Host "Picture training reached step $($report.step); held-out caption loss $($report.heldout_loss)."
    if ($env:GITHUB_STEP_SUMMARY) {
        "## Stratagem picture session`n`n- **Step:** $($report.step)`n- **Held-out caption loss:** $($report.heldout_loss)`n- **Word match:** $($report.word_match)" |
            Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
    }
} catch {
    Write-Summary ([ordered]@{ status = "failed"; error = $_.Exception.Message })
    throw
} finally {
    Pop-Location
}
