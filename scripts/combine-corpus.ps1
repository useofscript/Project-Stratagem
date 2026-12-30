# One place that decides what goes into corpus.txt, so every "add data" job
# builds it the same way. Dot-source this file, then call:
#     Build-StratagemCorpus -Python $python -TrainingRoot $trainingRoot -Corpus $corpus
# Each part is used only if its file exists:
# - books.txt (public-domain books), once
# - code.txt, 3d.txt and games.txt (openly licensed code), STRATAGEM_CODE_REPEAT times (4)
# - maths.txt (worked maths), once
# - gnb\gnb.txt (Guts & Bolts know-how), STRATAGEM_GNB_REPEAT times (16)
# - web.txt (FineWeb-Edu web pages, scripts/add-web-text.ps1), once
# Training picks random windows, so including a small file several times makes
# the model see it that many times more often.

function Build-StratagemCorpus {
    param(
        [Parameter(Mandatory = $true)][string]$Python,
        [Parameter(Mandatory = $true)][string]$TrainingRoot,
        [Parameter(Mandatory = $true)][string]$Corpus
    )
    $codeRepeat = if ($env:STRATAGEM_CODE_REPEAT) { [int]$env:STRATAGEM_CODE_REPEAT } else { 4 }
    $gnbRepeat = if ($env:STRATAGEM_GNB_REPEAT) { [int]$env:STRATAGEM_GNB_REPEAT } else { 16 }
    $tool = Join-Path (Split-Path -Parent $PSScriptRoot) "model\stratagem_model\code_corpus.py"
    $books = Join-Path $TrainingRoot "books.txt"
    if (-not (Test-Path -LiteralPath $books -PathType Leaf)) {
        throw "No book corpus at '$books'. Run 'Stratagem add more books' first."
    }
    $parts = @($books)
    foreach ($extra in @((Join-Path $TrainingRoot "code.txt"), (Join-Path $TrainingRoot "3d.txt"), (Join-Path $TrainingRoot "games.txt"))) {
        if (Test-Path -LiteralPath $extra -PathType Leaf) { for ($i = 0; $i -lt $codeRepeat; $i++) { $parts += $extra } }
    }
    $maths = Join-Path $TrainingRoot "maths.txt"
    if (Test-Path -LiteralPath $maths -PathType Leaf) { $parts += $maths }
    $gnb = Join-Path $TrainingRoot "gnb\gnb.txt"
    if (Test-Path -LiteralPath $gnb -PathType Leaf) { for ($i = 0; $i -lt $gnbRepeat; $i++) { $parts += $gnb } }
    $web = Join-Path $TrainingRoot "web.txt"
    if (Test-Path -LiteralPath $web -PathType Leaf) { $parts += $web }
    & $Python $tool combine --output $Corpus @parts
    if ($LASTEXITCODE -ne 0) { throw "Combining the corpus failed with exit code $LASTEXITCODE." }
    return [ordered]@{ parts = $parts; code_repeat = $codeRepeat; gnb_repeat = $gnbRepeat }
}
