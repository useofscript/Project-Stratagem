# Start Stratagem's GitHub runner every time you sign in to Windows.
#
# Run this yourself on the training PC, in PowerShell, once:
#
#     cd <the repository folder>
#     powershell -ExecutionPolicy Bypass -File scripts\runner-autostart.ps1
#
# It adds one entry to Task Scheduler, "Stratagem runner at sign-in", that runs
# C:\actions-runner-stratagem\run.cmd when you sign in. That is the same thing
# you do by hand today, so the runner keeps your account, your Python and your
# GPU. It starts the next time you sign in: it does NOT start a second runner
# now, so a training session that is running is left alone.
#
# To undo it:
#
#     powershell -ExecutionPolicy Bypass -File scripts\runner-autostart.ps1 -Remove
#
# See docs/RUNNER_AUTOSTART.md for the plain steps, how to check it and the
# other way (a Windows service).

param(
    [string]$RunnerFolder = "C:\actions-runner-stratagem",
    [string]$TaskName = "Stratagem runner at sign-in",
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

if ($Remove) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $existing) {
        Write-Host "There is no '$TaskName' entry in Task Scheduler. Nothing to remove."
        exit 0
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed '$TaskName'. The runner no longer starts by itself when you sign in."
    Write-Host "A runner window that is open now keeps running until you close it."
    exit 0
}

$runCmd = Join-Path $RunnerFolder "run.cmd"
if (-not (Test-Path -LiteralPath $runCmd -PathType Leaf)) {
    throw "Couldn't find $runCmd. Is the Stratagem runner in another folder? Run again with -RunnerFolder <folder>."
}
if (-not (Test-Path -LiteralPath (Join-Path $RunnerFolder ".runner") -PathType Leaf)) {
    throw "The runner in $RunnerFolder isn't set up yet (there is no .runner file). Set it up with config.cmd first."
}

# The runner's Windows service (if it was installed) must not start at the
# same time, or two copies of the same runner would fight over jobs.
$service = Get-CimInstance Win32_Service -ErrorAction SilentlyContinue |
    Where-Object { $_.PathName -and $_.PathName -like "*$RunnerFolder*" } |
    Select-Object -First 1
if ($service -and $service.StartMode -eq "Auto") {
    Write-Warning ("The runner's Windows service '$($service.DisplayName)' is set to start automatically. " +
        "Set it to Manual in services.msc (or remove this task with -Remove) so only one copy starts.")
}

$user = "$env:USERDOMAIN\$env:USERNAME"

# cmd.exe runs run.cmd in its own window, in the runner folder, as you.
$action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$runCmd`"" -WorkingDirectory $RunnerFolder

# When you sign in. The short wait lets Wi-Fi and the network come up first.
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$trigger.Delay = "PT30S"

# Only while you're signed in, with normal (not administrator) rights: the
# runner sees the same Python, PyTorch and GPU as when you start it by hand.
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited

# No time limit (Task Scheduler stops tasks after 3 days by default), keep
# going on battery, start once only, and try again every minute if it stops
# with an error.
$settings = New-ScheduledTaskSettingsSet `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -RestartCount 10 `
    -RestartInterval (New-TimeSpan -Minutes 1)

$task = New-ScheduledTask -Action $action -Trigger $trigger -Principal $principal -Settings $settings `
    -Description "Starts the GitHub Actions runner for Project Stratagem ($runCmd) when $user signs in, so training carries on after a restart. Made by scripts/runner-autostart.ps1."

Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null

Write-Host "Done. '$TaskName' is in Task Scheduler."
Write-Host "From now on, the runner starts by itself about 30 seconds after you sign in to Windows."
Write-Host "It doesn't start now, so the runner window you have open keeps going. Leave it as it is."
Write-Host "To undo: powershell -ExecutionPolicy Bypass -File scripts\runner-autostart.ps1 -Remove"
