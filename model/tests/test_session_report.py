import json

from stratagem_model import session_report
from stratagem_model.session_report import build, read_history, render


def text_entry(**changes):
    entry = {"kind": "text", "status": "success", "started": "2026-12-24T02:00:00+00:00",
             "finished": "2026-12-24T02:18:30+00:00", "minutes": 18.5, "start_step": 94072, "end_step": 97100,
             "start_loss": 0.95, "end_loss": 0.91, "seen": 3028 * 16384, "seen_unit": "letters and symbols of text"}
    entry.update(changes)
    return entry


def test_text_report_shows_steps_scores_time_and_sample(tmp_path):
    history = tmp_path / "logs" / "sessions.jsonl"
    report = build(text_entry(), history, sample_from=tmp_path,
                   sampler=lambda path: [{"prompt": "Once upon a time", "text": "Once upon a time there was a ``` fox"}])
    assert "Stratagem text session: worked" in report
    assert "| Step | 94.1 thousand | 97.1 thousand |" in report
    assert "0.950 | 0.910 (better)" in report
    assert "18 min" in report and "49.6 million letters" in report
    assert "there was a ''' fox" in report  # cannot break out of the code block
    assert "Last 1 sessions" in report
    saved = read_history(history)
    assert len(saved) == 1 and "samples" not in saved[0]


def test_a_failed_sample_never_fails_the_report(tmp_path):
    def broken(path):
        raise RuntimeError("no GPU")

    report = build(text_entry(), tmp_path / "h.jsonl", sample_from=tmp_path, sampler=broken)
    assert "No writing sample this time: RuntimeError: no GPU" in report


def test_history_table_lists_newest_first_and_keeps_twenty(tmp_path):
    history = tmp_path / "h.jsonl"
    for number in range(25):
        build(text_entry(end_step=number, finished=f"2026-12-24T{number % 24:02d}:00:00+00:00"), history)
    report = render(text_entry(), read_history(history))
    table = report.split("### Last 20 sessions")[1]
    rows = [line for line in table.splitlines() if line.startswith("| Dec")]
    assert len(rows) == 20
    assert "to 24 |" in rows[0] and "to 5 |" in rows[-1]


def test_picture_failed_and_download_reports(tmp_path):
    pictures = render({"kind": "pictures", "status": "trained", "start_step": 0, "end_step": 1000,
                       "start_loss": None, "end_loss": 2.5, "word_match": 0.25, "seen": 64000,
                       "seen_unit": "pictures",
                       "examples": [{"expected": "a dog | on grass", "said": "a dog"}]}, [])
    assert "Stratagem pictures session: worked" in pictures
    assert "Words it got right in its captions:** 25%" in pictures
    assert "| a dog / on grass | a dog |" in pictures
    failed = render({"kind": "text", "status": "failed", "error": "CUDA is unavailable"}, [])
    assert "stopped with an error: CUDA is unavailable" in failed
    download = render({"kind": "picture-download", "status": "downloading", "note": "3 picture files so far."}, [])
    assert "downloaded pictures instead of training. 3 picture files so far." in download


def test_command_line_reads_a_powershell_entry_with_bom(tmp_path):
    entry = tmp_path / "entry.json"
    entry.write_bytes(b"\xef\xbb\xbf" + json.dumps(text_entry(status="failed", error="x")).encode("utf-8"))
    out = tmp_path / "report.md"
    session_report.main(["--entry", str(entry), "--history", str(tmp_path / "h.jsonl"), "--out", str(out)])
    assert "text session: failed" in out.read_text(encoding="utf-8")


def test_chat_session_report_shows_answers_and_held_out_score(tmp_path):
    from stratagem_model import session_report
    entry = {"kind": "chat", "status": "success", "start_step": 0, "end_step": 1800, "start_loss": 2.4,
             "end_loss": 1.6, "minutes": 15, "seen": 57600, "seen_unit": "chat conversations",
             "heldout_loss": 1.6, "heldout_what": "chat questions it never trained on",
             "chat_samples": [{"question": "Who are you?", "answer": "I am Stratagem."},
                              {"question": "Why is the sky blue?", "answer": "Light.", "expected": "Rayleigh scattering."}]}
    report = session_report.build(entry, tmp_path / "history.jsonl")
    assert "Stratagem chat session: worked" in report
    assert "Error score on chat questions it never trained on:** 1.600" in report
    assert "**Question:** Who are you?" in report and "I am Stratagem." in report
    assert "Rayleigh scattering." in report
    history = (tmp_path / "history.jsonl").read_text()
    assert "chat_samples" not in history and "| Chat |" in report
