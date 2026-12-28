# Running code in the sandbox (`run_python`, `run_shell`)

Stratagem can run a short Python program and read what it prints, for sums,
lists, sorting and the like. It finds the tool with `find_tools` ("run python
code"). The app runs it; the model never runs anything itself.

## What it can and can't do

Each chat has its own folder: `%LOCALAPPDATA%\ProjectStratagem\sandbox\<chat>`.
A program:

- runs in that folder with Python's isolated mode (`-I`), an empty
  environment and no input, using the Python set in **Settings > Model & chat**;
- can't start other programs (`subprocess`, `os.system`, ...) or use
  `ctypes`, `_winapi`, `winreg` and other ways round the rules;
- can't read files outside its folder and Python's own install;
- can't write files, and can't go online, unless you allowed that for that
  one run;
- even when allowed, can only write inside its own folder;
- is stopped after 10 seconds, and only the first 3,000 characters of its
  output are kept.

## When it asks first

**Settings > Tools (MCP) > Run Python (sandbox)** sets the permission:

| Setting | What happens |
| --- | --- |
| Ask me each time (default) | A card shows the code: **Run once**, **Always allow** or **Don't run** |
| Always allow | Code that only works things out runs straight away |
| Never allow | Stratagem never sees the tool |

The app looks at the code before it runs. If it seems to write files or go
online, it **always** asks, even with Always allow, and the card says what
the program would be allowed to do. The rules are enforced while it runs
too, so code that slips past the first look is still refused.

## The container (Docker)

When Docker is set up, the app runs every program, and shell commands
(`run_shell`), in a fresh Docker container that is thrown away afterwards:

- no network unless you allowed it for that run (`--network none`);
- 512 MB of memory, 1 CPU, at most 64 processes, stopped after 10 seconds;
- a read-only system, no Linux capabilities, an unprivileged user;
- only the chat's folder is mounted, read-only unless you allowed writing.

The same ask-first rules apply: code or a command that seems to write files
or go online always asks first. Python programs also keep the audit hook
inside the container.

**Settings > Tools (MCP) > Run code (sandbox)** shows whether Docker is
ready. Without Docker, Python runs in the Python sandbox below and shell
commands are switched off. The app never installs Docker or downloads the
image itself.

### Setting up Docker on Windows

1. **Check virtualization is on.** Open Task Manager > Performance > CPU. It
   should say "Virtualization: Enabled". If not, it's switched on in the
   PC's BIOS settings.
2. **Install WSL 2** (Windows' Linux layer, which Docker uses). Open
   PowerShell as administrator, run `wsl --install`, then restart. If it's
   already there, `wsl --update` brings it up to date.
3. **Install Docker Desktop** from docker.com (Products > Docker Desktop >
   Download for Windows). Keep "Use WSL 2" ticked. Restart if it asks.
4. **Start Docker Desktop** and wait until it says the engine is running.
   Its terms are yours to read and accept; it's free for personal use.
5. **Check it works.** In PowerShell: `docker version` should show a
   "Server" section, and `docker run --rm hello-world` should print "Hello
   from Docker!".
6. **Get the Python image** the sandbox uses: `docker pull python:3.12-slim`.
7. **Tell Stratagem.** Settings > Tools (MCP) > Run code (sandbox) >
   **Check again**. It should turn green.

Docker Desktop uses a few GB of memory while it runs. If the PC feels slow
during training, quit it from the tray icon, or untick "Start Docker
Desktop when you sign in" in its settings. The training runner doesn't use
Docker.

## Limits of this sandbox

Without Docker, the rules are enforced inside Python by an audit hook
(`sys.addaudithook`), installed before the program's first line. That's a
restriction layer, not an operating-system container: it doesn't cap memory,
and a determined program could find a gap. That's why shell commands are only
offered with Docker.

A container is much stronger, but it still shares the PC's kernel through
Docker Desktop's Linux machine, so it isn't a perfect wall either.
