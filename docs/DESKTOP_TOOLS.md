# Tools, notes and auto compact in the desktop app

## Tools

With **Settings > Model & chat > Let Stratagem use tools** on (the default),
Stratagem can ask to use a tool instead of answering straight away. The app
runs the tool, adds its result to the chat and asks Stratagem to go on, up to
4 tool steps after each message.

Stratagem is offered only two tools up front, because its context is short
(512 bytes for the current model): `find_tools` and `remember`. With
`find_tools` it searches for the tool it needs among:

- the built-in `calculator` (`+ - * / %` and brackets) and `get_time` (this
  computer's clock);
- `server_stats` (this computer's CPU, memory, disks, sensors, services and
  busiest programs; it only reads, see `docs/SERVER.md`);
- every tool on an enabled server in **Settings > Tools (MCP)** that isn't set
  to "Never allow".

Then it calls what it found. The tool list and the search answers use the
same lines Stratagem was trained on (`model/stratagem_model/builtin_tools.json`
and `chat_format.tool_line`).

Permissions in **Settings > Tools (MCP)** decide what happens when Stratagem
asks for an MCP tool:

| Setting | What happens |
| --- | --- |
| Ask me each time | A card in the chat: **Allow once**, **Always allow** (saves "Always allow" for that tool) or **Don't allow** |
| Always allow | The tool runs straight away |
| Never allow | Stratagem never sees the tool, and a call to it is refused |

Built-in tools run without asking: they only do sums, read the clock or save
a note in the chat. Each MCP call starts the server, runs one tool and stops
it again; results are cut to 300 characters. **Stop** ends a tool run.

### When Stratagem writes a tool call wrong

A small model sometimes writes a tool call that can't be used: broken JSON, a
tool it wasn't offered, or a call without a required argument. The chat
server (`serve.generate_reply`) never runs such a call. It tells Stratagem
what was wrong in a short system note ("That tool call couldn't be used: ...
Write the call again as one line of JSON, or answer in words.") and lets it
try again, up to 2 more times, each time a little less randomly. Nothing from
a failed try shows in the chat. If the call is still broken, the chat shows a
short note instead of the broken JSON. A call that is only missing an
argument goes to the tool after the last try, and the tool's answer says
what's missing. The report card turns these second tries off, so it keeps
scoring the model's first answer.

A call to a tool that `find_tools` listed earlier in the chat counts as
offered, even though only `find_tools` and `remember` are in the list the app
sends. Without this, every call to a found tool (the calculator, `run_python`,
`search_memory`, MCP tools) was refused as "no tool called ...". Only lines
from a `find_tools` result count, and the app still checks each call against
its own tools and permissions before anything runs.

## Notes for each chat

`remember` saves a short note in the chat (at most 8 notes of 160 characters;
the oldest goes first). The **Notes** button in the chat's top bar shows them,
lets you forget one or add your own. Every request sends them in the system
message under `Notes for this chat:`.

## Auto compact

Before each request the app works out whether the chat still fits in the
model's context (the chat server reports it on `/health`), keeping 160 bytes
free for the answer. If not, it leaves out the oldest messages, starting at a
question so a tool step is never cut in half, and sends a short summary of
them instead, under `Earlier in this chat:` (about 150 bytes: the first
sentence of the newest left-out messages). The newest question and its tool
steps are always sent. A line in the chat marks where the summary starts.

The summary is made by the app, not by the model: a 60M model that has never
practised summarising would make the summary worse, not better. What
Stratagem itself keeps is what it saves with `remember`, and those notes are
never compacted away.
