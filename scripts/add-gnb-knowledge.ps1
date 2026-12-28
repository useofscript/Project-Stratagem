# Builds the Guts & Bolts know-how pack on this PC (see docs/GNB_KNOWLEDGE.md)
# and adds its reading text to the training corpus. It does not train.
# - gnb.txt goes into corpus.txt (included several times, like the code).
# - chat.jsonl joins the chat data the next time a chat session runs.
# - heldout.jsonl is never trained on; the report card can test with it.
# Running it again downloads the newest Guts & Bolts and rebuilds the pack.

$ErrorActionPreference = "Continue"

$repoRoot = Split-Path -Parent $PSScriptRoot
$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }
$codeRepeat = if ($env:STRATAGEM_CODE_REPEAT) { [int]$env:STRATAGEM_CODE_REPEAT } else { 4 }
# Guts & Bolts is under 1 MB of text next to well over a gigabyte of books, so
# it is included more often than the code to keep it from being drowned out.
$gnbRepeat = if ($env:STRATAGEM_GNB_REPEAT) { [int]$env:STRATAGEM_GNB_REPEAT } else { 16 }
$tools = Join-Path $repoRoot "model\stratagem_model"
$packDir = Join-Path $trainingRoot "gnb"
$books = Join-Path $trainingRoot "books.txt"
$gnb = Join-Path $packDir "gnb.txt"

if (-not (Test-Path -LiteralPath $books -PathType Leaf)) {
    throw "No book corpus at '$books'. Run 'Stratagem add code data' or 'Stratagem add more books' first."
}

Write-Host "Building the Guts & Bolts pack in '$packDir'"
$env:PYTHONIOENCODING = "utf-8"
& $python (Join-Path $tools "gnb_knowledge.py") --out-dir $packDir
if ($LASTEXITCODE -ne 0) { throw "Building the Guts & Bolts pack failed with exit code $LASTEXITCODE." }

$parts = @($books)
foreach ($extra in @((Join-Path $trainingRoot "code.txt"), (Join-Path $trainingRoot "3d.txt"))) {
    if (Test-Path -LiteralPath $extra -PathType Leaf) { for ($i = 0; $i -lt $codeRepeat; $i++) { $parts += $extra } }
}
# Worked maths examples (scripts/add-maths-data.ps1), included once, if they were added.
$maths = Join-Path $trainingRoot "maths.txt"
if (Test-Path -LiteralPath $maths -PathType Leaf) { $parts += $maths }
for ($i = 0; $i -lt $gnbRepeat; $i++) { $parts += $gnb }
& $python (Join-Path $tools "code_corpus.py") combine --output $corpus @parts
if ($LASTEXITCODE -ne 0) { throw "Combining the corpus failed with exit code $LASTEXITCODE." }

$complete = Join-Path $packDir "COMPLETE.json"
if ($env:GITHUB_STEP_SUMMARY -and (Test-Path -LiteralPath $complete)) {
    $pack = Get-Content -LiteralPath $complete -Raw -Encoding UTF8 | ConvertFrom-Json
    $corpusMb = [math]::Round((Get-Item -LiteralPath $corpus).Length / 1MB, 1)
    $lines = @(
        "## Guts & Bolts know-how",
        "",
        "Reading text: $([math]::Round($pack.corpus_bytes / 1KB)) KB from $($pack.sections) doc sections, $($pack.script_functions) script functions, $($pack.roadmap_entries) roadmap entries and $($pack.update_entries) updates. Included $gnbRepeat times; the corpus is now $corpusMb MB.",
        "",
        "Chat practice: $($pack.chat_train) conversations to train on, $($pack.chat_heldout) held out for testing (never trained on).",
        "",
        "| Kind | Train | Held out |",
        "|---|---|---|"
    )
    foreach ($kind in $pack.counts.PSObject.Properties) { $lines += "| $($kind.Name) | $($kind.Value.train) | $($kind.Value.heldout) |" }
    if ($pack.moderation_rules_not_found.Count -gt 0) {
        $lines += ""
        $lines += "Moderation kinds skipped because their rule wasn't found in the Terms: " + ($pack.moderation_rules_not_found -join ", ")
    }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}
