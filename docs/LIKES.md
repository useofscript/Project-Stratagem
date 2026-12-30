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
turn it off) lets the chat training sessions on this PC use them. Each chat
session reads the file fresh (`model/stratagem_model/preferences.py`), so a
rating you take back, or turning the switch off, counts from the next session.

Nothing happens until there are at least **10 likes**. Then:

1. **Liked answers become practice.** Each liked answer, with the chat before
   it, is added to that session's chat data 3 times, so fine-tuning leans
   towards answers like it.
2. **Liked vs disliked pairs.** When one question has an answer you liked and
   one you disliked (usually because you pressed Try again), the pair goes to
   a short preference step after fine-tuning (`dpo_train.py`, Direct
   Preference Optimization). It makes the liked answer more likely and the
   disliked one less likely, measured against the model it started from, so
   it can't wander far from what the model already knows. It needs at least 4
   pairs and gets about a fifth of the session's time (3 minutes at most).
   If it makes the held-out chat questions more than 3% worse, the change is
   thrown away.

Ratings that contain a report-card question or a held-out maths question are
left out, so the report card stays a fair test. Only ratings from the app
are used. The session report says how many likes and pairs were used.

Notes you type after a dislike aren't trained on yet. They're kept so a later
step can use them.

The file format is:

```json
{"format": 1, "use_for_training": true,
 "ratings": [{"id": "…", "chat": "…", "liked": false, "note": "too short",
              "messages": [{"role": "user", "content": "…"}],
              "answer": "…", "when": 1767100000}]}
```
