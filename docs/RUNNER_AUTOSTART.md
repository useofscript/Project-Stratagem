# Keep training going after your PC restarts

Today you start the runner by hand: open PowerShell in
`C:\actions-runner-stratagem`, run `./run.cmd`, and wait for
**Listening for Jobs**. When Windows restarts, that window is gone, so
training stops until you do it again.

This page sets it up so the runner starts by itself when you sign in.
These are changes on your own PC, so you make them; nothing here runs by
itself.

`C:\actions-runner` belongs to a different repository. Leave it alone.

## Why the Windows service didn't start

The runner was installed as a Windows service. It ran as `NETWORK SERVICE`,
which can't see your Python or PyTorch, and when it was switched to your own
account it wouldn't start. The usual reasons, most likely first:

1. **The password Windows was given isn't the one it wants.** A service needs
   your full Windows password. If you sign in with a Microsoft account, that
   is your Microsoft account password, not your PIN. The error is "The service
   did not start due to a logon failure" (error 1069).
2. **Your account doesn't have the "Log on as a service" right.** Windows
   usually adds it when you pick the account in `services.msc`, but not always.
3. **The service's settings were set up for `NETWORK SERVICE`.** The runner
   folder's permissions and the service were made for that account, not
   yours.
4. **A service runs in its own hidden Windows session.** Python and the GPU
   usually work there, but your own settings (like `STRATAGEM_PYTHON`) may not
   be there unless they are set for the whole PC.

The sign-in task below avoids all four: it does exactly what you do by hand,
as you, in your own session. That's why it's the recommended way.

## The recommended way: start the runner when you sign in

### Set it up (about 1 minute)

1. Leave the runner window that's open now as it is. A training run is going.
2. Open PowerShell (a normal one is fine).
3. Go to your copy of this repository and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\runner-autostart.ps1
```

It should say **Done. 'Stratagem runner at sign-in' is in Task Scheduler.**
If it says **Access is denied**, open PowerShell as administrator (right-click
PowerShell > **Run as administrator**) and run the same line again.

If you don't have a copy of the repository on the PC, the same thing by hand:

1. Open **Task Scheduler** (search for it in the Start menu).
2. Click **Create Task...** (not "Create Basic Task").
3. **General**: Name `Stratagem runner at sign-in`. Pick **Run only when user
   is logged on**. Leave "Run with highest privileges" unticked.
4. **Triggers** > **New...**: Begin the task **At log on**, **Specific user**
   (you). Tick **Delay task for** and pick **30 seconds**. OK.
5. **Actions** > **New...**: Program `cmd.exe`, arguments
   `/c "C:\actions-runner-stratagem\run.cmd"`, start in
   `C:\actions-runner-stratagem`. OK.
6. **Conditions**: untick **Start the task only if the computer is on AC
   power**.
7. **Settings**: tick **If the task fails, restart every 1 minute**, up to 10
   times. Untick **Stop the task if it runs longer than**. OK.

### What changes for you

- After a restart, sign in to Windows. About 30 seconds later a black window
  opens and shows **Listening for Jobs**. That's the runner. Leave it open
  (you can minimise it). Closing it stops the runner until you sign in again.
- Stop starting `./run.cmd` by hand. Two copies of the same runner fight over
  jobs.
- Keep the old Windows service set to **Manual** (it already is), so it
  doesn't start a second copy.

### Check that it worked

You don't need to restart now. Next time the PC restarts:

1. Sign in, wait a minute, and look for the black runner window with
   **Listening for Jobs**.
2. On GitHub: **Settings > Actions > Runners**. Your PC shows a green dot and
   **Idle** (or **Active** while training).
3. To see what Task Scheduler did, run:

```powershell
Get-ScheduledTask -TaskName "Stratagem runner at sign-in" | Get-ScheduledTaskInfo
```

`LastRunTime` should be when you signed in. `LastTaskResult` of `267009`
means it's running now, which is what you want.

### Undo it

```powershell
powershell -ExecutionPolicy Bypass -File scripts\runner-autostart.ps1 -Remove
```

Or in Task Scheduler: find **Stratagem runner at sign-in** in the list, then
right-click > **Delete**. Then you're back to starting `./run.cmd` by hand.

### Restarts from Windows Update

The task needs you to sign in. Windows can sign you back in by itself after
an update restart if you want: **Settings > Accounts > Sign-in options** >
**Use my sign-in info to automatically finish setting up after an update**.
That's your choice; it's fine to leave it off and sign in yourself.

## What happens to training after a restart

- The session that was running stops. Training saves a checkpoint every 500
  steps, so at most the steps since the last save are lost.
- Saves can't be left half-written any more: each file is written to the
  disk in full before it replaces the old one.
- If a checkpoint is cut short anyway (for example a power cut during a save
  on an older version), the next session notices, keeps the damaged copy in
  `checkpoints\<name>-damaged-<time>` (nothing is deleted), and carries on
  from the last good copy. The session report says so.
- With scheduled training on (`STRATAGEM_SCHEDULED_TRAINING` = `true`), the
  next session starts by itself once the runner is back: GitHub's half-hourly
  schedule picks it up, which can take a few hours. To start it straight
  away, go to **Actions > Stratagem local training sessions > Run workflow**.

## The other way: the Windows service

Use this only if you want the runner to work before anyone signs in. Do it in
PowerShell **as administrator**.

1. See the service and which account it uses:

```powershell
Get-CimInstance Win32_Service | Where-Object PathName -like "*actions-runner-stratagem*" | Select-Object Name, StartName, StartMode, State
```

2. Open `services.msc`, right-click the **GitHub Actions Runner** for
   Project-Stratagem > **Properties** > **Log On** > **This account**. Type
   `.\` and your Windows user name (for example `.\pizza`), and your full
   Windows password (your Microsoft account password if you use one, not your
   PIN). Click OK. Windows should say it gave the account the "Log on as a
   service" right.
3. **General** tab: Startup type **Automatic (Delayed Start)**. Click
   **Start**.
4. If it won't start, the exact reason is in **Event Viewer > Windows Logs >
   System** (look for "Service Control Manager"). Error 1069 means the user
   name or password was wrong (step 2).
5. Once it runs, go to **Actions > Stratagem runner check > Run workflow**
   and check that it shows your account and **GPU visible to PyTorch: OK**.
   If Python isn't found, put `STRATAGEM_PYTHON=C:\path\to\python.exe` on its
   own line in a file named `.env` in `C:\actions-runner-stratagem`, then
   restart the service.

Use one way or the other, not both: if the service is set to Automatic,
remove the sign-in task (see "Undo it").
