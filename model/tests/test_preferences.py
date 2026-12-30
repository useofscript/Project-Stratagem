import json

from stratagem_model import preferences


def _rating(question, answer, liked, rid=None, note=""):
    return {"id": rid or f"{question}-{answer}", "chat": "c1", "liked": liked, "note": note,
            "messages": [{"role": "user", "content": question}], "answer": answer, "when": 1}


def _file(path, ratings, use=True, fmt=preferences.FORMAT):
    path.write_text(json.dumps({"format": fmt, "use_for_training": use, "ratings": ratings}), encoding="utf-8")
    return path


def _never(_rating):
    return False


def test_missing_off_and_broken_files_are_left_alone(tmp_path):
    assert preferences.read_ratings(None) == ([], "missing")
    assert preferences.read_ratings(tmp_path / "nope.json") == ([], "missing")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert preferences.read_ratings(tmp_path / "bad.json") == ([], "unreadable")
    assert preferences.read_ratings(_file(tmp_path / "old.json", [], fmt=99)) == ([], "unreadable")
    off = _file(tmp_path / "off.json", [_rating("Hi", "Hello", True)], use=False)
    assert preferences.read_ratings(off) == ([], "off")


def test_broken_ratings_are_skipped(tmp_path):
    good = _rating("Hi", "Hello", True)
    no_answer = {**_rating("Hi", "x", True), "answer": "  "}
    no_question = {**_rating("Hi", "Hello", True), "messages": [{"role": "assistant", "content": "x"}]}
    bad_role = {**_rating("Hi", "Hello", True), "messages": [{"role": "boss", "content": "x"}]}
    not_bool = {**_rating("Hi", "Hello", True), "liked": "yes"}
    ratings, state = preferences.read_ratings(_file(tmp_path / "r.json", [good, no_answer, no_question, bad_role, not_bool]))
    assert state == "on" and ratings == [good]


def test_likes_become_practice_and_pairs_need_the_same_question():
    ratings = [
        _rating("Name a colour", "Blue.", True),
        _rating("Name a colour", "Banana.", False),
        _rating("Name a colour", "Banana.", False, rid="dup"),  # the same answer twice counts once
        _rating("Name a fruit", "Apple.", True),
        _rating("Name a car", "Sky.", False),
    ]
    records = preferences.liked_records(ratings, copies=2)
    assert len(records) == 4
    assert records[0]["messages"][-1] == {"role": "assistant", "content": "Blue."}
    pairs = preferences.preference_pairs(ratings)
    assert pairs == [{"messages": [{"role": "user", "content": "Name a colour"}], "chosen": "Blue.", "rejected": "Banana."}]


def test_pairs_per_question_are_capped():
    ratings = [_rating("Q", f"good {i}", True) for i in range(3)] + [_rating("Q", f"bad {i}", False) for i in range(3)]
    assert len(preferences.preference_pairs(ratings, per_question=4)) == 4


def test_tool_steps_get_ids_for_the_trainer():
    rating = _rating("2+2?", "It's 4.", True)
    rating["messages"] += [{"role": "assistant", "tool_calls": [{"name": "calculator", "arguments": {"expression": "2+2"}}]},
                           {"role": "tool", "content": "4"}]
    record = preferences.liked_records([rating], copies=1)[0]
    assert record["messages"][1]["tool_calls"][0] == {"id": "call0", "name": "calculator", "arguments": {"expression": "2+2"}}


def test_prepare_waits_for_enough_likes(tmp_path):
    path = _file(tmp_path / "r.json", [_rating(f"Q{i}", "A", True) for i in range(3)])
    summary = preferences.prepare(path, tmp_path / "out", min_likes=5, touches_held_out=_never)
    assert summary["status"] == "too-few" and summary["likes"] == 3
    assert not (tmp_path / "out" / "likes.jsonl").exists()
    assert "starts using them at 5 likes" in preferences.describe(summary)


def test_prepare_writes_likes_and_pairs_and_clears_old_files(tmp_path):
    ratings = [_rating(f"Q{i}", f"good {i}", True) for i in range(5)] + [_rating("Q0", "bad", False)]
    path = _file(tmp_path / "r.json", ratings)
    out = tmp_path / "out"
    summary = preferences.prepare(path, out, min_likes=5, touches_held_out=_never)
    assert summary["status"] == "ready" and summary["pairs"] == 1
    assert summary["liked_records"] == 5 * preferences.LIKE_COPIES
    lines = (out / "likes.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == summary["liked_records"]
    assert preferences.describe(summary) == "Practised on 5 liked answers and 1 liked-vs-disliked pairs."
    # Switching it off in the app means the next session finds no likes at all.
    _file(path, ratings, use=False)
    assert preferences.prepare(path, out, min_likes=5, touches_held_out=_never)["status"] == "off"
    assert not (out / "likes.jsonl").exists() and not (out / "pairs.jsonl").exists()


def test_report_card_and_held_out_maths_stay_out(tmp_path):
    touches = preferences.held_out_filter()
    card = _rating("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun.", True)
    maths = _rating("Solve 4x + 6 = 30.", "x = 6", True)
    fine = _rating("What's my game called?", "Ball Bearing Bash.", True)
    assert touches(card) and touches(maths) and not touches(fine)
    path = _file(tmp_path / "r.json", [card, maths, fine])
    summary = preferences.prepare(path, tmp_path / "out", min_likes=1)
    assert summary["left_out_held_out"] == 2 and summary["likes"] == 1


def test_default_path_is_the_apps_data_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(preferences.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert preferences.default_ratings_path() == tmp_path / "ProjectStratagem" / "ratings.json"
    monkeypatch.setattr(preferences.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert preferences.default_ratings_path() == tmp_path / "ProjectStratagem" / "ratings.json"
