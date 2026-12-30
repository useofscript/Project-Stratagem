import json

import pytest

from stratagem_model import web_text
from stratagem_model.report_card import LeakFinder, load_card, question_text


def _page(words, seed="the"):
    return " ".join(f"{seed}{i % 7} word{i}" for i in range(words))


def test_clean_tidies_spacing():
    assert web_text.clean("a  \r\nb\n\n\n\n\nc\t\n") == "a\nb\n\nc"


def test_keep_pages_filters_and_counts():
    long_page = _page(60)
    rows = [
        (long_page, 4),
        (long_page.upper(), 5),          # same words, other case: a copy
        ("too short", 5),
        (_page(60, "x"), 2),            # low educational score
        (None, 4),
        (_page(60, "y"), None),         # no score: kept
    ]
    counts = {}
    kept = list(web_text.keep_pages(rows, set(), None, counts))
    assert kept == [long_page, _page(60, "y")]
    assert counts == {"read": 6, "kept": 2, "duplicate": 1, "too_short": 1, "low_score": 1, "empty": 1}


def test_question_filter_matches_the_report_card_rule():
    questions = load_card()[0]
    fast = web_text.QuestionFilter(questions)
    slow = LeakFinder(questions)
    item = next(q for q in questions if len(question_text(q).split()) > 12)
    leaked = "Some page text before. " + question_text(item) + " And after."
    clean_page = _page(80)
    for text in (leaked, clean_page, question_text(questions[0])):
        words = web_text._WORD.findall(text.casefold())
        assert fast.leaks(words) == bool(slow.find_in_words(words))
    assert fast.leaks(web_text._WORD.findall(leaked.casefold()))


def test_report_card_pages_are_left_out():
    questions = load_card()[0]
    item = questions[0]
    page = _page(60) + " " + question_text(item)
    counts = {}
    assert list(web_text.keep_pages([(page, 4)], set(), web_text.QuestionFilter(questions), counts)) == []
    assert counts["report_card"] == 1


def test_licence_must_be_odc_by():
    web_text.check_licence({"cardData": {"license": "odc-by"}})
    with pytest.raises(SystemExit):
        web_text.check_licence({"cardData": {"license": "cc-by-nc-4.0"}})
    with pytest.raises(SystemExit):
        web_text.check_licence({})


def test_list_files_takes_parquet_in_order():
    entries = [
        {"type": "file", "path": "sample/10BT/001_00000.parquet", "size": 5, "lfs": {"oid": "b", "size": 20}},
        {"type": "file", "path": "sample/10BT/000_00000.parquet", "size": 5, "lfs": {"oid": "a", "size": 10}},
        {"type": "file", "path": "sample/10BT/README.md", "size": 1},
        {"type": "directory", "path": "sample/10BT/x"},
    ]
    assert web_text.list_files(entries) == [
        {"path": "sample/10BT/000_00000.parquet", "size": 10, "sha256": "a"},
        {"path": "sample/10BT/001_00000.parquet", "size": 20, "sha256": "b"},
    ]


def test_pages_are_found_again_after_a_restart(tmp_path):
    output = tmp_path / "web.txt"
    pages = [_page(60), _page(70, "q") + "\n\nwith a blank line"]
    assert web_text.add_pages(output, pages)[0] == 2
    seen = web_text.seen_keys(output)
    counts = {}
    assert list(web_text.keep_pages([(p, 4) for p in pages], seen, None, counts)) == []
    assert counts["duplicate"] == 2


def test_fetch_end_to_end_with_a_small_parquet_file(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({
        "text": [_page(60), _page(60), _page(80, "z"), "short"],
        "int_score": [3, 3, 4, 5],
        "url": ["u1", "u2", "u3", "u4"],
    })
    source = tmp_path / "source.parquet"
    pq.write_table(table, source)
    sha = web_text.file_sha256(source)

    def fake_get_json(url, timeout=60):
        if url.endswith("/tree/main/sample/10BT"):
            return [{"type": "file", "path": "sample/10BT/000_00000.parquet",
                     "lfs": {"oid": sha, "size": source.stat().st_size}}]
        return {"cardData": {"license": "odc-by"}}

    def fake_download(entry, folder, log=print):
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "000_00000.parquet"
        target.write_bytes(source.read_bytes())
        return target

    monkeypatch.setattr(web_text, "_get_json", fake_get_json)
    monkeypatch.setattr(web_text, "download", fake_download)
    output = tmp_path / "web.txt"
    report = web_text.fetch(output, tmp_path / "cache", target_mb=100, min_free_gb=0, log=lambda *_: None)
    assert report["pages"] == 2
    assert report["files"][0]["counts"]["duplicate"] == 1
    assert not (tmp_path / "cache" / "000_00000.parquet").exists()
    saved = json.loads((tmp_path / "web.txt.sources.json").read_text())
    assert saved["license"] == web_text.LICENSE and saved["bytes"] == output.stat().st_size
    # Running again does nothing new: the file is already done.
    again = web_text.fetch(output, tmp_path / "cache", target_mb=100, min_free_gb=0, log=lambda *_: None)
    assert again["pages"] == 2 and len(again["files"]) == 1
