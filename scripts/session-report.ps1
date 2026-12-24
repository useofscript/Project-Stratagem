# Shared by train-session.ps1 and image-session.ps1. Writes a plain-words
# report of the session to the run's page on GitHub (the job summary) and
# adds the session to the history file on this PC, so each report also lists
# the last sessions. A report that can't be written never fails a session.

function Write-SessionReport {
    param(
        [System.Collections.Specialized.OrderedDictionary]$Entry,
        [string]$Python,
        [string]$TrainingRoot,
        [string]$SampleFrom = ""
    )
    try {
        $history = Join-Path $TrainingRoot "logs\sessions.jsonl"
        $entryFile = [IO.Path]::GetTempFileName()
        $reportFile = [IO.Path]::GetTempFileName()
        $Entry | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $entryFile -Encoding UTF8
        $arguments = @("-m", "stratagem_model.session_report", "--entry", $entryFile, "--history", $history, "--out", $reportFile)
        if ($SampleFrom) { $arguments += @("--sample-from", $SampleFrom) }
        $env:PYTHONIOENCODING = "utf-8"
        & $Python @arguments *> $null
        if ($LASTEXITCODE -ne 0) { Write-Host "Could not write the session report (exit code $LASTEXITCODE)."; return }
        Write-Host "Session report:"
        Get-Content -LiteralPath $reportFile -Encoding UTF8 | ForEach-Object { Write-Host $_ }
        if ($env:GITHUB_STEP_SUMMARY) {
            Get-Content -LiteralPath $reportFile -Raw -Encoding UTF8 | Out-File -FilePath $env:GITHUB_STEP_SUMMARY -Append -Encoding utf8
        }
    } catch {
        Write-Host "Could not write the session report: $($_.Exception.Message)"
    } finally {
        foreach ($file in @($entryFile, $reportFile)) {
            if ($file -and (Test-Path -LiteralPath $file)) { Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue }
        }
    }
}
