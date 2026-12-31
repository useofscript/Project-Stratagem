# Setting up the Windows training runner

This guide gets your own Windows PC ready to train Stratagem through GitHub
Actions. Do the steps in order. Nothing here trains by itself: training only
starts when you press **Run workflow** or turn on the schedule (step 8).

## 1. Check that GitHub sees your runner

1. Open the repository on GitHub.
2. Go to **Settings > Actions > Runners**.
3. Your PC should be listed with a green dot and the word **Idle**.
4. Its labels must include all three of: `self-hosted`, `windows`, `x64`.
   A runner installed on 64-bit Windows gets these by default.

If it shows **Offline**, start the runner on your PC (run `run.cmd` in the
runner folder, or start the "GitHub Actions Runner" service).

To have the runner start by itself after a restart, see
`docs/RUNNER_AUTOSTART.md`.

## 2. PowerShell

The workflows use Windows PowerShell (`shell: powershell`), which comes with
every copy of Windows 10 and 11, so there is nothing extra to install.
Windows blocks PowerShell scripts by default. The workflows allow scripts
only for their own PowerShell process (`-ExecutionPolicy Bypass`), so you
don't need to change any setting on your PC.

## 3. Know which Windows account runs the runner

- If you start the runner with `run.cmd`, it runs as **you**.
- If it runs as a Windows service, it may run as a different account (often
  `NETWORK SERVICE`). That account has its own user folder and its own
  settings, so Python and the training folder must be set up for it.

The runner check in step 6 prints the account name, so you can confirm.

The simplest setup is to run the service as your own account, so it sees the
Python and PyTorch you installed: open `services.msc`, right-click
**GitHub Actions Runner (...)** > **Properties** > **Log On** > **This
account**, enter your Windows user name and password, click OK, then
**Restart** the service. If the service won't start under your account,
`docs/RUNNER_AUTOSTART.md` explains the usual reasons and an easier way
(start `run.cmd` when you sign in).

## 4. Install Python and CUDA PyTorch for that account

1. Install Python 3.10 or newer from python.org (tick "Add python.exe to PATH").
2. Install the **CUDA** build of PyTorch. Use the selector at
   pytorch.org (Get Started) and pick Windows, Pip, Python and your CUDA
   version. It gives you one `pip install` command to paste.
3. Check it:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

It should print `True` and your GPU's name. Install CUDA PyTorch **before** the
first training run: if PyTorch is missing, the training script installs the
default package, which is CPU-only on Windows.

If Python is not on the runner account's PATH, set the environment variable
`STRATAGEM_PYTHON` to the full path of `python.exe` and restart the runner.

## 5. Put a training corpus in place

The easy way: go to **Actions > Stratagem prepare training text > Run
workflow**. It downloads a public-domain starter set of books (see
`docs/STARTER_CORPUS.md`) into the place the training script looks. It does
not train. To use your own text instead, read on.

To add code (Luau, Roblox projects and Guts & Bolts), run **Actions >
Stratagem add code data > Run workflow** afterwards. See
`docs/CODE_CORPUS.md`.

The training script reads one UTF-8 text file. By default it looks here:

```
%USERPROFILE%\StratagemTraining\corpus.txt
```

`%USERPROFILE%` is the runner account's user folder (see step 3). To use
another location, set `STRATAGEM_CORPUS_PATH` (the file) and
`STRATAGEM_TRAINING_DIR` (where checkpoints go) as environment variables for
the runner account, then restart the runner.

Only use text you are allowed to train on, and nothing private (no passwords,
personal messages or credentials). The roadmap asks for the corpus to be
reviewed before unattended training starts.

## 6. Run the runner check

1. Go to **Actions > Stratagem runner check > Run workflow**.
2. Open the finished run. The summary lists each item as **OK** or
   **Needs fixing**: Python, PyTorch, GPU, NVIDIA driver, free disk space and
   the corpus.

The check installs nothing and does not train. Fix anything marked
**Needs fixing** and run it again until it says **Ready**.

## 7. Try one manual training session

Go to **Actions > Stratagem local training sessions > Run workflow**. A session trains
for up to 18 minutes, saves a checkpoint, and the next session carries on
from it.
Checkpoints are saved under the training folder, and the next session
resumes from them.

## 8. Turn on scheduled training (optional)

Scheduled sessions every 30 minutes are **off** until you turn them on:

1. Go to **Settings > Secrets and variables > Actions > Variables**.
2. Click **New repository variable**.
3. Name: `STRATAGEM_SCHEDULED_TRAINING`, value: `true`.

While the variable is `true`, each finished session starts the next one right
away, so training runs back to back. GitHub often runs the 30-minute schedule
only every few hours, so the schedule is just a backup that restarts training
after a failed session.

To turn it off again, delete the variable or set it to anything else; the
current session finishes and no new one starts. Your PC has to stay awake and
online, with the runner running, for sessions to run.

## 9. See each training session

Every text and picture session writes a short report on its own page:

1. Open the repository on GitHub (the phone app or the website).
2. Tap **Actions**, then **Stratagem local training sessions** (text) or
   **Stratagem picture training sessions** (pictures).
3. Tap a run. The report is on the run's first page, under **Summary**.

Each report says whether the session worked, the step and error score at
the start and end (lower is better), how long it ran, how much it read, and
a short sample of what Stratagem writes now (or its picture captions). Below
that is a table of the last 20 sessions. The history behind that table is in
`StratagemTraining\logs\sessions.jsonl` on the training PC.

## Safety

A self-hosted runner runs repository code on your PC. Keep the repository's
Actions setting that requires approval for workflows from outside
contributors, and don't let pull requests from forks run on this runner.
