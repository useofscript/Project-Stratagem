# Downloads thousands of public-domain English books (non-fiction first) and
# openly licensed 3D modelling and animation code onto this PC, and rebuilds
# the training corpus from them plus the code data, if it was added. It does
# not train. Downloads are cached, so running it again continues where it
# stopped. The next training session sees the new corpus and continues from
# the current weights.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$targetMb = if ($env:STRATAGEM_BOOKS_TARGET_MB) { $env:STRATAGEM_BOOKS_TARGET_MB } else { "1500" }
# Code is a small part of the corpus, so it is included more than once to keep
# its share of training up as books are added. Training picks random windows,
# so repeating a file makes the model see it that many times more often.
$codeRepeat = if ($env:STRATAGEM_CODE_REPEAT) { [int]$env:STRATAGEM_CODE_REPEAT } else { 4 }
$minutes = if ($env:STRATAGEM_BOOKS_MINUTES) { $env:STRATAGEM_BOOKS_MINUTES } else { "300" }
$tools = Join-Path $repoRoot "model\stratagem_model"
$cache = Join-Path $trainingRoot "gutenberg-cache"
$books = Join-Path $trainingRoot "books.txt"
$code = Join-Path $trainingRoot "code.txt"
$threeD = Join-Path $trainingRoot "3d.txt"
$maths = Join-Path $trainingRoot "maths.txt"

# Openly licensed 3D modelling and animation code, downloaded once.
if (Test-Path -LiteralPath $threeD -PathType Leaf) {
    Write-Host "3D modelling and animation code already at '$threeD'."
} else {
    Write-Host "Downloading openly licensed 3D modelling and animation code to '$threeD'"
    & $python (Join-Path $tools "code_corpus.py") fetch --set 3d --output $threeD
    if ($LASTEXITCODE -ne 0) { throw "Downloading the 3D code failed with exit code $LASTEXITCODE." }
}

Write-Host "Downloading public-domain books into '$cache' (up to $targetMb MB, at most $minutes minutes)"
& $python (Join-Path $tools "bulk_books.py") fetch --cache $cache --target-mb $targetMb --max-minutes $minutes
if ($LASTEXITCODE -ne 0) { throw "Downloading books failed with exit code $LASTEXITCODE." }

& $python (Join-Path $tools "bulk_books.py") build --cache $cache --output $books
if ($LASTEXITCODE -ne 0) { throw "Building the book corpus failed with exit code $LASTEXITCODE." }

$parts = @($books)
foreach ($extra in @($code, $threeD)) {
    if (Test-Path -LiteralPath $extra -PathType Leaf) { for ($i = 0; $i -lt $codeRepeat; $i++) { $parts += $extra } }
}
# Worked maths examples (generated, plus GSM8K's training split), included once.
# scripts/add-maths-data.ps1 builds them; they are added here when they exist.
if (Test-Path -LiteralPath $maths -PathType Leaf) { $parts += $maths }
# Guts & Bolts know-how (scripts/add-gnb-knowledge.ps1), if it was added.
$gnb = Join-Path $trainingRoot "gnb\gnb.txt"
$gnbRepeat = if ($env:STRATAGEM_GNB_REPEAT) { [int]$env:STRATAGEM_GNB_REPEAT } else { 16 }
if (Test-Path -LiteralPath $gnb -PathType Leaf) { for ($i = 0; $i -lt $gnbRepeat; $i++) { $parts += $gnb } }
& $python (Join-Path $tools "code_corpus.py") combine --output $corpus @parts
if ($LASTEXITCODE -ne 0) { throw "Combining the corpus failed with exit code $LASTEXITCODE." }

$sources = "$books.sources.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $sources)) {
    $report = Get-Content -LiteralPath $sources -Raw -Encoding UTF8 | ConvertFrom-Json
    $corpusMb = [math]::Round((Get-Item -LiteralPath $corpus).Length / 1MB, 1)
    $lines = @("## Stratagem books", "", "$($report.books) public-domain books, $([math]::Round($report.bytes / 1MB, 1)) MB. Training corpus is now $corpusMb MB (code included $codeRepeat times).", "", "| Subject | Books | MB |", "|---|---|---|")
    $report.sources | Group-Object -Property { if ($_.subject) { $_.subject } else { "stories and other books" } } | Sort-Object { -($_.Group | Measure-Object -Property characters -Sum).Sum } | ForEach-Object {
        $lines += "| $($_.Name) | $($_.Count) | $([math]::Round(($_.Group | Measure-Object -Property characters -Sum).Sum / 1e6, 1)) |"
    }
    $threeDSources = "$threeD.sources.json"
    if (Test-Path -LiteralPath $threeDSources) {
        $threeDReport = Get-Content -LiteralPath $threeDSources -Raw -Encoding UTF8 | ConvertFrom-Json
        $lines += @("", "## 3D modelling and animation code", "", "$($threeDReport.files) files from $($threeDReport.repos) repositories, $([math]::Round($threeDReport.bytes / 1MB, 1)) MB.", "", "| Repository | License | Files |", "|---|---|---|")
        foreach ($source in $threeDReport.sources) { $lines += "| $($source.repo) | $($source.license) | $($source.files) |" }
        foreach ($skip in $threeDReport.skipped_repos) { $lines += "| $($skip.repo) | left out: $($skip.reason) | 0 |" }
    }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
