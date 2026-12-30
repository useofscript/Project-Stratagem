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
