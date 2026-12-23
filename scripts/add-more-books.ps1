# Downloads thousands of public-domain English books onto this PC and rebuilds
# the training corpus from them (plus the code data, if it was added). It does
# not train. Downloads are cached, so running it again continues where it
# stopped. The next training session sees the new corpus and continues from
# the current weights.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$targetMb = if ($env:STRATAGEM_BOOKS_TARGET_MB) { $env:STRATAGEM_BOOKS_TARGET_MB } else { "1500" }
$minutes = if ($env:STRATAGEM_BOOKS_MINUTES) { $env:STRATAGEM_BOOKS_MINUTES } else { "300" }
$tools = Join-Path $repoRoot "model\stratagem_model"
$cache = Join-Path $trainingRoot "gutenberg-cache"
$books = Join-Path $trainingRoot "books.txt"
$code = Join-Path $trainingRoot "code.txt"

Write-Host "Downloading public-domain books into '$cache' (up to $targetMb MB, at most $minutes minutes)"
& $python (Join-Path $tools "bulk_books.py") fetch --cache $cache --target-mb $targetMb --max-minutes $minutes
if ($LASTEXITCODE -ne 0) { throw "Downloading books failed with exit code $LASTEXITCODE." }

& $python (Join-Path $tools "bulk_books.py") build --cache $cache --output $books
if ($LASTEXITCODE -ne 0) { throw "Building the book corpus failed with exit code $LASTEXITCODE." }

$parts = @($books)
if (Test-Path -LiteralPath $code -PathType Leaf) { $parts += $code }
& $python (Join-Path $tools "code_corpus.py") combine --output $corpus @parts
if ($LASTEXITCODE -ne 0) { throw "Combining the corpus failed with exit code $LASTEXITCODE." }

$sources = "$books.sources.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $sources)) {
    $report = Get-Content -LiteralPath $sources -Raw -Encoding UTF8 | ConvertFrom-Json
    $corpusMb = [math]::Round((Get-Item -LiteralPath $corpus).Length / 1MB, 1)
    $lines = @("## Stratagem books", "", "$($report.books) public-domain books, $([math]::Round($report.bytes / 1MB, 1)) MB. Training corpus is now $corpusMb MB.")
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
