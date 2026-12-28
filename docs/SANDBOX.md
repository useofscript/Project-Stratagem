# Running code in the sandbox (`run_python`)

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

## Limits of this sandbox

The rules are enforced inside Python by an audit hook (`sys.addaudithook`),
installed before the program's first line. That's a restriction layer, not
an operating-system container: it doesn't cap memory, and a determined
program could find a gap. A proper container (Docker, as
`stratagem-code-evaluate` uses) would need installing on the PC, so the app
doesn't use one yet. Shell commands aren't offered for the same reason: they
can't be locked down without a container.
