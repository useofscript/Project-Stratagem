# Read-only health check for the Windows self-hosted training runner.
# It installs nothing, downloads nothing, and does not train. It only reports
# whether the runner has what scripts/train-session.ps1 needs.

$ErrorActionPreference = "Continue"

$trainingRoot = if ($env:STRATAGEM_TRAINING_DIR) { $env:STRATAGEM_TRAINING_DIR } else { Join-Path $env:USERPROFILE "StratagemTraining" }
$corpus = if ($env:STRATAGEM_CORPUS_PATH) { $env:STRATAGEM_CORPUS_PATH } else { Join-Path $trainingRoot "corpus.txt" }
$checkpoint = Join-Path $trainingRoot "checkpoints\stratagem-base"
$python = if ($env:STRATAGEM_PYTHON) { $env:STRATAGEM_PYTHON } else { "python" }

$results = New-Object System.Collections.Generic.List[object]
function Add-Result([string]$Name, [bool]$Ok, [string]$Detail) {
    $results.Add([pscustomobject]@{ Check = $Name; Ok = $Ok; Detail = $Detail })
    $mark = if ($Ok) { "OK  " } else { "FIX " }
    Write-Host "[$mark] $Name - $Detail"
}

Write-Host "Stratagem runner check (read-only, no training)"
Write-Host "Runner account: $([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)"
Write-Host "USERPROFILE: $env:USERPROFILE"
Write-Host "Training folder: $trainingRoot"
Write-Host ""

# Python
$pyVersion = $null
try { $pyVersion = (& $python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null) } catch { }
if ($LASTEXITCODE -eq 0 -and $pyVersion) {
    $parts = $pyVersion.Split(".")
    $pyOk = ([int]$parts[0] -gt 3) -or (([int]$parts[0] -eq 3) -and ([int]$parts[1] -ge 10))
    Add-Result "Python 3.10 or newer" $pyOk "found Python $pyVersion ($python)"
} else {
    Add-Result "Python 3.10 or newer" $false "'$python' did not run for the runner account"
}

# PyTorch and CUDA
$torchInfo = $null
if ($pyVersion) {
    $code = "import json, torch; c = torch.cuda.is_available(); print(json.dumps({'version': torch.__version__, 'cuda': c, 'cuda_build': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if c else None, 'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if c else None, 'bf16': bool(c and torch.cuda.is_bf16_supported())}))"
    try { $torchInfo = (& $python -c $code 2>$null) | ConvertFrom-Json } catch { }
}
if ($torchInfo) {
    Add-Result "PyTorch installed" $true "torch $($torchInfo.version)"
    if ($torchInfo.cuda) {
        Add-Result "GPU visible to PyTorch" $true "$($torchInfo.gpu), $($torchInfo.vram_gb) GB, CUDA $($torchInfo.cuda_build), bf16=$($torchInfo.bf16)"
    } elseif (-not $torchInfo.cuda_build) {
        Add-Result "GPU visible to PyTorch" $false "this is a CPU-only PyTorch build; install the CUDA build"
    } else {
        Add-Result "GPU visible to PyTorch" $false "CUDA build $($torchInfo.cuda_build) installed but no GPU visible; check the NVIDIA driver"
    }
} else {
    Add-Result "PyTorch installed" $false "torch could not be imported by the runner account's Python"
}

# NVIDIA driver
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $gpuLine = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    Add-Result "NVIDIA driver" ($LASTEXITCODE -eq 0) "$gpuLine"
} else {
    Add-Result "NVIDIA driver" $false "nvidia-smi not found (no NVIDIA driver, or not on PATH)"
}

# Disk space where checkpoints go
try {
    $qualifier = Split-Path -Qualifier $trainingRoot
    $drive = Get-PSDrive -Name $qualifier.TrimEnd(":") -ErrorAction Stop
    $freeGb = [math]::Round($drive.Free / 1GB, 1)
    Add-Result "Free disk space (10 GB or more)" ($freeGb -ge 10) "$freeGb GB free on $qualifier"
} catch {
    Add-Result "Free disk space (10 GB or more)" $false "could not read free space for '$trainingRoot'"
}

# Corpus
if (Test-Path -LiteralPath $corpus -PathType Leaf) {
    $sizeMb = [math]::Round((Get-Item -LiteralPath $corpus).Length / 1MB, 2)
    Add-Result "Training corpus present" ($sizeMb -gt 0) "$corpus ($sizeMb MB)"
} else {
    Add-Result "Training corpus present" $false "nothing at '$corpus' yet"
}

# Existing checkpoint (informational, never a failure)
if (Test-Path -LiteralPath (Join-Path $checkpoint "training_state.pt")) {
    Write-Host "[INFO] A resumable checkpoint already exists at $checkpoint"
} else {
    Write-Host "[INFO] No checkpoint yet; the first training session would start fresh."
}

$missing = @($results | Where-Object { -not $_.Ok })
Write-Host ""
if ($missing.Count -eq 0) {
    Write-Host "Ready: this runner has everything a training session needs."
} else {
    Write-Host "Not ready yet: $($missing.Count) item(s) to fix (marked FIX above)."
}

if ($env:GITHUB_STEP_SUMMARY) {
    $lines = @("## Stratagem runner check", "", "Runner account: ``$([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)``", "", "| Check | Result | Detail |", "| --- | --- | --- |")
    foreach ($r in $results) {
        $mark = if ($r.Ok) { "OK" } else { "Needs fixing" }
        $lines += "| $($r.Check) | $mark | $($r.Detail -replace '\|', '/') |"
    }
    $lines += ""
    $lines += if ($missing.Count -eq 0) { "**Ready for a training session.**" } else { "**Not ready yet: $($missing.Count) item(s) to fix.**" }
    $lines | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
}

# The check itself always succeeds so the report is easy to read; the
# summary says whether the runner is ready.
exit 0
