import json
import urllib.error

from stratagem_model import bulk_books
from stratagem_model.bulk_books import (
    build_books,
    candidate_urls,
    edition_key,
    fetch_books,
    mirror_paths,
    parse_catalog,
)

CATALOG = (
    "Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
    "101,Text,2000-01-01,First Book,en,\"Writer, A\",,,\n"
    "102,Text,2000-01-01,Livre,fr,\"Auteur, B\",,,\n"
    "103,Sound,2000-01-01,Audio,en,\"Writer, C\",,,\n"
    "104,Text,2000-01-01,First Book,en,\"Writer, A\",,,\n"
    "105,Text,2000-01-01,Copyrighted Thing,en,\"Writer, D\",,,\n"
    "106,Text,2000-01-01,Second Book,en,\"Writer, E\",,,\n"
    "107,Text,2000-01-01,Same Words,en,\"Writer, F\",,,\n"
)


def page(title, body, extra_header=""):
    return (
        f"The Project Gutenberg eBook of {title}\n\nTitle: {title}\n\nLanguage: English\n{extra_header}\n"
        f"*** START OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***\n\n{body}\n\n"
        f"*** END OF THE PROJECT GUTENBERG EBOOK {title.upper()} ***\nLicense text here.\n"
    ).encode("utf-8")


def words(seed, count=6000):
    return " ".join(f"{seed}{i % 997}" for i in range(count))


def test_mirror_paths_follow_the_gutenberg_layout():
    assert mirror_paths(1342)[0] == "1/3/4/1342/1342-0.txt"
    assert mirror_paths(7)[0] == "0/7/7-0.txt"
    assert candidate_urls(1342)[-1] == "https://www.gutenberg.org/cache/epub/1342/pg1342.txt"


def test_parse_catalog_keeps_english_texts_only():
    ids = [row["id"] for row in parse_catalog(CATALOG)]
    assert ids == [101, 104, 105, 106, 107]


def test_edition_key_matches_reprints():
    assert edition_key("The Time Machine", "Wells, H. G.") == edition_key("Time Machine, The", "Wells, H. G.; Someone")


def test_fetch_and_build_skip_copyright_editions_and_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_books, "BOOKS", ())
    same_body = words("same")
    pages = {
        101: page("First Book", words("first")),
        104: page("First Book", words("reprint")),
        105: page("Copyrighted Thing", words("cr"), "*** This is a COPYRIGHTED Project Gutenberg eBook ***\n"),
        106: page("Second Book", same_body),
        107: page("Same Words", same_body),
    }

    def fetch(url):
        for book_id, body in pages.items():
            if url.endswith(f"/{book_id}-0.txt") and "aleph" in url:
                return body
        raise urllib.error.HTTPError(url, 404, "missing", None, None)

    cache = tmp_path / "cache"
    result = fetch_books(cache, target_chars=10**9, fetch=fetch, delay=0, catalog_text=CATALOG)
    assert result["books"] == 2
    index = {json.loads(line)["id"]: json.loads(line) for line in (cache / "index.jsonl").read_text().splitlines()}
    assert index[104]["reason"] == "another edition already kept"
    assert index[105]["reason"] == "marked as copyrighted"
    assert index[107]["reason"] == "same text as a book already kept"

    out = tmp_path / "books.txt"
    report = build_books(cache, out)
    text = out.read_text(encoding="utf-8")
    assert report["books"] == 2
    assert "first0" in text and "same0" in text
    assert "License text" not in text and "PROJECT GUTENBERG" not in text
    sources = json.loads((tmp_path / "books.txt.sources.json").read_text(encoding="utf-8"))["sources"]
    assert all("Public domain" in item["license"] for item in sources)


def test_fetch_resumes_and_stops_at_the_target(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_books, "BOOKS", ())
    calls = []

    def fetch(url):
        calls.append(url)
        book_id = int(url.rsplit("/", 1)[-1].split("-")[0].split(".")[0].replace("pg", ""))
        return page(f"Book {book_id}", words(f"b{book_id}"))

    cache = tmp_path / "cache"
    first = fetch_books(cache, target_chars=1, fetch=fetch, delay=0, catalog_text=CATALOG)
    assert first["books"] == 1 and first["stopped"] == "target reached"
    before = len(calls)
    second = fetch_books(cache, target_chars=10**9, fetch=fetch, delay=0, catalog_text=CATALOG)
    assert second["books"] == 4  # 101, then 105 and 106 and 107; 104 repeats 101's title and author
    assert all("/101-0.txt" not in url for url in calls[before:])


def test_certificate_errors_fall_back_to_the_system_curl(monkeypatch):
    import ssl
    import subprocess
    import urllib.error
    import urllib.request

    def refuse(request, timeout):
        raise urllib.error.URLError(ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED"))

    calls = []

    def fake_run(command, capture_output, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=b"catalog bytes", stderr=b"")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(bulk_books.shutil, "which", lambda name: "/usr/bin/curl")
    monkeypatch.setattr(bulk_books.subprocess, "run", fake_run)
    assert bulk_books._get("https://example.org/pg_catalog.csv") == b"catalog bytes"
    assert "--fail" in calls[0] and "--insecure" not in calls[0] and "-k" not in calls[0]


def test_other_network_errors_are_not_retried_with_curl(monkeypatch):
    import urllib.error
    import urllib.request

    def missing(request, timeout):
        raise urllib.error.HTTPError("https://example.org/x", 404, "missing", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", missing)
    monkeypatch.setattr(bulk_books.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no curl")))
    try:
        bulk_books._get("https://example.org/x")
    except urllib.error.HTTPError:
        pass
    else:
        raise AssertionError("expected the 404 to be raised")


SUBJECT_CATALOG = (
    "Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
    "201,Text,2000-01-01,A Novel,en,\"Writer, A\",Fiction,PR,\n"
    "202,Text,2000-01-01,Chemistry Basics,en,\"Writer, B\",Chemistry,QD,\n"
    "203,Text,2000-01-01,Rome,en,\"Writer, C\",Rome -- History,DG,\n"
    "204,Text,2000-01-01,Algebra,en,\"Writer, D\",Algebra,QA,\n"
    "205,Text,2000-01-01,Unsorted,en,\"Writer, E\",,,\n"
    "206,Text,2000-01-01,Sea Stories,en,\"Writer, F\",Sea stories; Fiction,V,\n"
    "207,Text,2000-01-01,Woodwork,en,\"Writer, G\",Woodwork,TT,\n"
)


def test_subject_class_keeps_stories_out_of_non_fiction():
    assert bulk_books.subject_class("QA", "Algebra") == "Q"
    assert bulk_books.subject_class("PR", "English fiction") == ""
    assert bulk_books.subject_class("V", "Sea stories; Fiction") == ""
    assert bulk_books.subject_class("", "") == ""
    assert bulk_books.subject_class("PE; QA", "Grammar") == ""


def test_non_fiction_comes_first_taking_subjects_in_turn(monkeypatch):
    monkeypatch.setattr(bulk_books, "BOOKS", ())
    ids = [entry["id"] for entry in bulk_books.ordered_ids(parse_catalog(SUBJECT_CATALOG))]
    # D, Q, T in turn, then the second Q book, then stories and unclassified books by number.
    assert ids == [203, 202, 207, 204, 201, 205, 206]


def test_fetch_and_build_record_each_book_subject(tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_books, "BOOKS", ())
    pages = {202: page("Chemistry Basics", words("c")), 201: page("A Novel", words("n"))}

    def fake_fetch(url):
        for book_id, body in pages.items():
            if f"/{book_id}/" in url:
                return body
        raise urllib.error.HTTPError(url, 404, "missing", None, None)

    result = fetch_books(tmp_path, target_chars=10**9, fetch=fake_fetch, delay=0,
                         catalog_text=SUBJECT_CATALOG.replace("203,", "903,").replace("204,", "904,")
                         .replace("207,", "907,").replace("205,", "905,").replace("206,", "906,"))
    assert set(result["subjects"]) == {"science and maths", "stories and other books"}
    report = build_books(tmp_path, tmp_path / "books.txt")
    assert {source["id"]: source["subject"] for source in report["sources"]} == {202: "science and maths", 201: ""}
