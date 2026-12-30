# Downloads openly licensed Luau/Roblox code (and the owner's Guts & Bolts
# code) onto this PC and adds it to the training corpus. It does not train.
# The next training session sees the new corpus, keeps the old run in its own
# folder and continues from its weights.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$tool = Join-Path $repoRoot "model\stratagem_model\code_corpus.py"
$books = Join-Path $trainingRoot "books.txt"
$code = Join-Path $trainingRoot "code.txt"

if (-not (Test-Path -LiteralPath $books -PathType Leaf)) {
    if (-not (Test-Path -LiteralPath $corpus -PathType Leaf)) {
        throw "No book corpus at '$corpus'. Run 'Stratagem prepare training text' first."
    }
    # Until now corpus.txt held only the books. Keep a copy under its own name.
    Copy-Item -LiteralPath $corpus -Destination $books
    if (Test-Path -LiteralPath "$corpus.sources.json") { Copy-Item -LiteralPath "$corpus.sources.json" -Destination "$books.sources.json" }
    Write-Host "Saved the book corpus as '$books'."
}

if (Test-Path -LiteralPath $code -PathType Leaf) {
    Write-Host "Code corpus already exists at '$code'. Leaving it as it is."
} else {
    Write-Host "Downloading openly licensed code to '$code'"
    & $python $tool fetch --output $code
    if ($LASTEXITCODE -ne 0) { throw "Building the code corpus failed with exit code $LASTEXITCODE." }
}

# Whole small games and game frameworks (openly licensed), downloaded once.
$games = Join-Path $trainingRoot "games.txt"
if (Test-Path -LiteralPath $games -PathType Leaf) {
    Write-Host "Game code already at '$games'."
} else {
    Write-Host "Downloading openly licensed game code to '$games'"
    & $python $tool fetch --set games --output $games
    if ($LASTEXITCODE -ne 0) { throw "Downloading the game code failed with exit code $LASTEXITCODE." }
}

. (Join-Path $PSScriptRoot "combine-corpus.ps1")
$null = Build-StratagemCorpus -Python $python -TrainingRoot $trainingRoot -Corpus $corpus

$sources = "$code.sources.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $sources)) {
    $report = Get-Content -LiteralPath $sources -Raw -Encoding UTF8 | ConvertFrom-Json
    $lines = @("## Stratagem code data", "", "$($report.files) files from $($report.repos) repositories, $([math]::Round($report.bytes / 1MB, 1)) MB, added to ``$corpus``.", "", "| Repository | License | Files |", "| --- | --- | --- |")
    foreach ($s in $report.sources) { $lines += "| $($s.repo) | $($s.license) | $($s.files) |" }
    if ($report.skipped_repos.Count -gt 0) {
        $lines += ""
        $lines += "Left out: " + (($report.skipped_repos | ForEach-Object { "$($_.repo) ($($_.reason))" }) -join "; ")
    }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
