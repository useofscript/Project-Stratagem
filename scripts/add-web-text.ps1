# Downloads FineWeb-Edu web pages (openly licensed, ODC-By 1.0) onto this PC,
# keeps the good ones in web.txt and rebuilds the training corpus with them
# (model/stratagem_model/web_text.py, docs/WEB_TEXT.md). It does not train.
# Downloads go one file (about 2 GB) at a time and each is deleted once read,
# so running it again carries on with the next file. The next training session
# sees the new corpus and continues from its weights.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$targetMb = if ($env:STRATAGEM_WEB_TARGET_MB) { $env:STRATAGEM_WEB_TARGET_MB } else { "5000" }
$minutes = if ($env:STRATAGEM_WEB_MINUTES) { $env:STRATAGEM_WEB_MINUTES } else { "240" }
$web = Join-Path $trainingRoot "web.txt"
$cache = Join-Path $trainingRoot "web-cache"
$books = Join-Path $trainingRoot "books.txt"

if (-not (Test-Path -LiteralPath $books -PathType Leaf)) {
    throw "No book corpus at '$books'. Run 'Stratagem add more books' first."
}

# FineWeb-Edu comes as Parquet files, which need pyarrow to read (Script said
# yes to installing it on 30 Dec 2026). Installed once; later runs skip this.
& $python -c "import pyarrow" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing pyarrow (reads FineWeb-Edu's Parquet files)"
    & $python -m pip install "pyarrow>=15"
    if ($LASTEXITCODE -ne 0) { throw "Could not install pyarrow (exit code $LASTEXITCODE)." }
}

Push-Location (Join-Path $repoRoot "model")
try {
    & $python -m pip install -e . | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not install the Stratagem model package (exit code $LASTEXITCODE)." }
    Write-Host "Adding FineWeb-Edu pages to '$web' (up to $targetMb MB, starting new files for at most $minutes minutes)"
    $env:PYTHONIOENCODING = "utf-8"
    & $python -m stratagem_model.web_text --output $web --cache $cache --target-mb $targetMb --max-minutes $minutes
    if ($LASTEXITCODE -ne 0) { throw "Adding web text failed with exit code $LASTEXITCODE." }
} finally {
    Pop-Location
}

. (Join-Path $PSScriptRoot "combine-corpus.ps1")
$null = Build-StratagemCorpus -Python $python -TrainingRoot $trainingRoot -Corpus $corpus

$sources = "$web.sources.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $sources)) {
    $report = Get-Content -LiteralPath $sources -Raw -Encoding UTF8 | ConvertFrom-Json
    $corpusMb = [math]::Round((Get-Item -LiteralPath $corpus).Length / 1MB, 1)
    $drive = (Get-Item -LiteralPath $trainingRoot).PSDrive
    $freeGb = if ($drive) { [math]::Round($drive.Free / 1GB, 1) } else { "?" }
    $lines = @("## Stratagem web text (FineWeb-Edu)", "",
        "$($report.pages) pages, $([math]::Round($report.bytes / 1MB, 1)) MB of web text. Training corpus is now $corpusMb MB. Free disk space: $freeGb GB.", "",
        "Licence: $($report.license). $($report.attribution).", "",
        "| File | Pages kept | Read | Copies left out | Too short | Report card questions left out |", "|---|---|---|---|---|---|")
    foreach ($file in $report.files) {
        $c = $file.counts
        $lines += "| $($file.path) | $($file.pages) | $($c.read) | $($c.duplicate) | $($c.too_short) | $($c.report_card) |"
    }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
