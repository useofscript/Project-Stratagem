# Windows PowerShell 5.1 turns anything a program prints to stderr (pip and
# PyTorch warnings, for example) into an error when output is captured, so
# "Stop" would abort on harmless warnings. Each program's exit code is checked
# explicitly below, and every real failure uses "throw".
$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$checkpoint = Join-Path $trainingRoot "checkpoints\stratagem-base"
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$steps = if ($env:STRATAGEM_SESSION_STEPS) { [int]$env:STRATAGEM_SESSION_STEPS } else { 30000 }

if (-not (Test-Path -LiteralPath $corpus -PathType Leaf)) {
    throw "Training corpus not found at '$corpus'. Set STRATAGEM_CORPUS_PATH to a UTF-8 text corpus you are licensed to use."
}
if ($steps -lt 1) { throw "STRATAGEM_SESSION_STEPS must be positive." }

Write-Host "Stratagem training session"
Write-Host "Corpus: $corpus"
Write-Host "Checkpoint: $checkpoint"
Write-Host "Steps this session: $steps"

Push-Location $modelDir
try {
    & $python -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw "Could not install Stratagem model dependencies." }

    & $python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
    $cudaAvailable = ($LASTEXITCODE -eq 0) -and ((& $python -c "import torch; print(int(torch.cuda.is_available()))") -eq "1")
    if (-not $cudaAvailable -and $env:STRATAGEM_ALLOW_CPU -ne "1") {
        throw "CUDA is unavailable in this runner account. Install CUDA-enabled PyTorch, or set STRATAGEM_ALLOW_CPU=1 to explicitly permit CPU training."
    }
    if (-not $cudaAvailable) { Write-Warning "CPU training explicitly enabled; this will be substantially slower." }

    $trainArgs = @(
        "-m", "stratagem_model.train",
        "--data", $corpus,
        "--out", $checkpoint,
        "--steps", "$steps",
        "--checkpoint-every", "500",
        "--context", "256",
        "--width", "256",
        "--heads", "4",
        "--layers", "4",
        "--batch-size", "8"
    )
    $statePath = Join-Path $checkpoint "training_state.pt"
    if (Test-Path -LiteralPath $statePath) {
        # A checkpoint only resumes on the exact corpus it was trained on. When
        # the corpus has changed (for example new data was added), keep the
        # old run in its own folder and start a new run from its weights, so
        # nothing the model learned is lost.
        $currentSha = (Get-FileHash -LiteralPath $corpus -Algorithm SHA256).Hash.ToLowerInvariant()
        $savedSha = (& $python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['corpus_sha256'])" $statePath | Select-Object -Last 1)
        if ($LASTEXITCODE -ne 0 -or -not $savedSha) { throw "Could not read the saved checkpoint at '$statePath'." }
        if ($savedSha.Trim() -eq $currentSha) {
            $trainArgs += "--resume"
        } else {
            $archive = "$checkpoint-$($savedSha.Trim().Substring(0, 12))"
            if (Test-Path -LiteralPath $archive) { $archive = "$archive-$(Get-Date -Format yyyyMMddHHmmss)" }
            Write-Host "The corpus changed since the last session. Keeping the old run in '$archive' and continuing from its weights."
            Move-Item -LiteralPath $checkpoint -Destination $archive
            $trainArgs += @("--init-from", $archive)
        }
    }
    & $python @trainArgs
    if ($LASTEXITCODE -ne 0) { throw "Stratagem training session failed with exit code $LASTEXITCODE." }
}
finally {
    Pop-Location
}
