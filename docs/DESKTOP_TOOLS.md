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
