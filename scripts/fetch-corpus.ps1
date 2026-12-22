# Downloads the public-domain starter corpus onto this PC. It does not train.
# The corpus goes where train-session.ps1 looks for it, and an existing corpus
# is never replaced, because training checkpoints are tied to its exact bytes.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }

if (Test-Path -LiteralPath $corpus -PathType Leaf) {
    Write-Host "A corpus already exists at '$corpus'. Leaving it as it is."
    exit 0
}

Write-Host "Downloading public-domain books to '$corpus'"
# The module only uses the Python standard library, so it runs as a plain
# script without installing the package or PyTorch.
& $python (Join-Path $repoRoot "model\stratagem_model\public_corpus.py") --output $corpus
if ($LASTEXITCODE -ne 0) { throw "Building the corpus failed with exit code $LASTEXITCODE." }

$sources = "$corpus.sources.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $sources)) {
    $report = Get-Content -LiteralPath $sources -Raw -Encoding UTF8 | ConvertFrom-Json
    $lines = @("## Stratagem training text", "", "Saved to ``$corpus``: $($report.books) books, $([math]::Round($report.bytes / 1MB, 1)) MB.", "", "| Book | Author | License |", "| --- | --- | --- |")
    foreach ($s in $report.sources) { $lines += "| $($s.title) | $($s.author) | Public domain (USA) |" }
    if ($report.skipped.Count -gt 0) {
        $lines += ""
        $lines += "Skipped: " + (($report.skipped | ForEach-Object { "$($_.title) ($($_.reason))" }) -join "; ")
    }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
