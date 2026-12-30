# Likes and dislikes

Under every answer in the chat there are **Like** and **Dislike** buttons.
Pressing one again takes it back. After a dislike, a small box asks what was
wrong; typing something there is optional.

## Where they are kept

Only on this PC, in `ratings.json` in the app's data folder
(`%LOCALAPPDATA%\ProjectStratagem\ratings.json`, next to `chats\`). Nothing is
sent anywhere. Deleting a chat deletes its ratings too, and
**Settings > Model & chat > Forget all ratings** clears them all.

Each rating keeps its own copy of the question and the answer (code in
`src/ratings.rs`). So when you dislike an answer and press **Try again**, the
disliked answer is still there for training even though the chat now shows
the new one. Like the new one and training has a pair: for the same
question, the answer you liked and the one you didn't.

Pictures and files aren't kept with a rating, only their names.

## What training does with them

**Settings > Model & chat > Learn from my likes and dislikes** (on unless you
turn it off) lets the chat training sessions on this PC use them. Training
waits until there are at least 10 likes. The file format is:

```json
{"format": 1, "use_for_training": true,
 "ratings": [{"id": "…", "chat": "…", "liked": false, "note": "too short",
              "messages": [{"role": "user", "content": "…"}],
              "answer": "…", "when": 1767100000}]}
```
