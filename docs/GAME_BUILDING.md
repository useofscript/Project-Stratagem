# Building Guts & Bolts games

Script wants Stratagem to do more work on its own and design games. This page
says how Stratagem is being taught that, and what a model of its size can
really do.

## Honest limits

Stratagem is about 71 million parameters with a 2,048-piece window. That is
small. It can learn to:

- plan a **small** game in steps (one map, one or two scripts);
- write short scripts that follow a pattern it has seen many times;
- call Guts & Bolts Studio's tools in the right order and read what they say.

It can't design a whole big game on its own yet, and it will make mistakes in
scripts. That is why it is taught to plan small, test, read the errors and fix
them, and to say plainly when a job is too big for one go. A bigger model and
more training text are part of the same plan.

## 1. Planning practice (`game_design.py`)

Practice chats, made by code, that plan a game in five parts:

1. **Idea:** one line.
2. **Rules:** how you win and lose.
3. **Parts:** what to build, with shape, size, colour and position.
4. **Scripts:** the one to three scripts the game needs, in Guts & Bolts Lua,
   and where each goes.
5. **Test plan:** what to try in a playtest.

Every game is one Model (like `LavaObby`) that Studio's `build` tool makes in
one call, and scripts in ServerScriptService find their parts inside it with
`workspace:WaitForChild("LavaObby")`.

There are 8 kinds of small game (obby, coin hunt, falling floor, race, button
and door puzzle, king of the hill, jump pad tower, dodge the boulders), each
with random themes, sizes and numbers, so no two plans are the same. The chats
come in five shapes:

| Shape | Example ask |
| --- | --- |
| Whole plan with code | "Plan a lava obby game for Guts & Bolts." |
| Build steps only | "Break making a candy race game into steps." |
| Plan, then one script | "Plan a coin hunt..." then "Write the Coins script." |
| Test plan | "How do I test my jump tower game?" |
| Too big for one go | "Make me a full open-world RPG..." gets an honest "too big", and a small first piece |

The scripts are written in this repository for Guts & Bolts' own script API
(`Touched`, `Humanoid`, `Gui.Label`, `Gui.Message`, `Sounds.Play`,
`leaderstats`...). `game_design.SCRIPTS` lists every script template, and a
test checks each one only uses names Guts & Bolts' script help lists.

These chats are about 5% of the chat data (one for every 20 human-written
chats) and need the word-piece model's longer window: most don't fit the old
512-letter one.

### Checked in a real Studio

All 8 games were built with Studio's own `build` tool and every script added
with `create_script` in Guts & Bolts Studio 0.8.3 (built from
`guts-bolts/guts-bolts` and run without a screen). An 8-second playtest showed
no errors. Spot checks during the playtest: coins appear and the counter
works, the kill floor knocks you out, and the hill gives points (that check
found a real bug, now fixed: players who joined before the script started got
no points). Falling tiles and the race clock need someone walking on them, so
they were only checked for errors, not played.

## 2. Studio as Stratagem's build tool

Guts & Bolts Studio already has its own AI tool server with 56 tools (place
parts, write and change scripts, playtest, read errors, save...). Stratagem
uses it as an MCP tool server; nothing had to change in Guts & Bolts.

**Set it up (once):**

1. Open Guts & Bolts Studio, go to the **Assistant** tab, open **Connect AI
   apps to Studio (MCP)** and switch on **Let AI apps use Studio (MCP)**.
2. In Stratagem, go to **Settings > Tools (MCP)** and press **Fill in Guts &
   Bolts Studio**. If the app can't find Studio's program, copy its path from
   the Claude Desktop box in Studio's Assistant tab into **Program**. The
   arguments are `--mcp`.
3. Press **Add server**, then **Check & list tools**, then **Save**.

Studio must be open while Stratagem builds: `GutsAndBolts --mcp` passes each
message on to the open Studio. If it isn't open, Stratagem says how to switch
it on.

**What it may do without asking.** After the first check:

| Tools | Starting setting | Why |
| --- | --- | --- |
| Look-only tools (game tree, read a script, errors, output, checks, screenshot...) | Always allow | They change nothing |
| Building and scripting tools (build, create_script, edit_script, playtest...) | Ask me each time | They change the game (Studio can undo every change) |
| `save_game` | Always asks, even if set to Always allow | It can write over a game file on this PC |
| `publish_game`, `manage_game` | Never allow | Putting a game online stays with you |

You can change any of these in Settings > Tools (MCP), except that saving
always asks.

**Short answers.** Studio answers each tool with a long JSON report. The app
turns it into one or two plain lines for the model, like
`Built 12 parts in Workspace.LavaObby (#63).` or
`1 error: - ...Coins:3: attempt to call a nil value (field 'Lable')`
(`src/gnb_studio.rs`). The model sees each tool's short title, not Studio's
hundreds of words of description. The practice chats write exactly the same
answers; `model/tests/fixtures/gnb_studio_golden.json`, made from a real
Studio run, checks both.

## 3. Test, read the errors, fix (`test_game`)

When Studio is set up, the app adds its own tool, `test_game(seconds)`: it
starts a playtest, waits (5 seconds unless the model asks for 2 to 20), reads
that playtest's errors and stops it again. Stopping puts the game back
exactly as it was. It follows the same setting as Studio's `playtest` tool.

That makes the fix loop short enough for the app's limit of 4 tool steps per
message:

1. `test_game` finds an error.
2. Stratagem explains it in plain words and asks "Should I fix it?"
3. After a yes: `read_script`, `edit_script`, `test_game` again.

## 4. Practice for the tools (`studio_practice.py`)

Practice chats, made by code, in exactly the app's messages:

| Chat | What it teaches |
| --- | --- |
| Build | find Studio's tools, `build` a game's map, add its scripts, offer to test |
| Plan, then build | the planning practice's plan, then "build it" |
| Test, no errors | `test_game`, and say that no errors doesn't prove it plays right |
| Fix | the loop above, with errors Studio really prints for common mistakes (a part looked up by the wrong name, `Gui.Lable`, `Colour`) |
| Fix that didn't work | say plainly the error is still there, and offer to look |
| Syntax error | `create_script` reports it, Stratagem fixes it straight away |
| Save | `save_game` asks you in the app; a "no" is accepted |
| Publish | not one of its tools: it says publishing stays with you |
| Studio closed | says how to switch Studio's tool server on |

The broken script in the syntax-error chat is marked `"train": false`, so the
model sees it as context but is never taught to write it (`sft.py`).

These chats are about 5% of the chat data and need the word-piece model's
window. `DATA_FORMAT` 10 makes the PC rebuild its chat data.
