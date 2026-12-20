$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repoRoot "model"
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$checkpoint = Join-Path $trainingRoot "checkpoints\stratagem-base"
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$steps = if ($env:STRATAGEM_SESSION_STEPS) { [int]$env:STRATAGEM_SESSION_STEPS } else { 500 }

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

    $cuda = & $python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch environment check failed." }
    $cuda | ForEach-Object { Write-Host $_ }

    $args = @(
        "-m", "stratagem_model.train",
        "--data", $corpus,
        "--out", $checkpoint,
        "--steps", "$steps",
        "--checkpoint-every", "100",
        "--context", "256",
        "--width", "256",
        "--heads", "4",
        "--layers", "4",
        "--batch-size", "8"
    )
    if (Test-Path -LiteralPath (Join-Path $checkpoint "training_state.pt")) {
        $args += "--resume"
    }
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Stratagem training session failed with exit code $LASTEXITCODE." }
}
finally {
    Pop-Location
}
