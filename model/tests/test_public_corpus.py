import json

import pytest

from stratagem_model.public_corpus import (
    BOOKS,
    Book,
    SourceCheckError,
    build_corpus,
    check_header,
    strip_gutenberg,
)

BODY = "It is a truth universally acknowledged. " * 60


def fake_book(title="Pride and Prejudice", language="English", body=BODY):
    return (
        "\ufeffThe Project Gutenberg eBook of Something\r\n\r\n"
        f"Title: {title}\r\n\r\nAuthor: Someone\r\n\r\nLanguage: {language}\r\n\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\r\n\r\n"
        "Produced by volunteers at Project Gutenberg.\r\n\r\n\r\n\r\n"
        f"{body}\r\n\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SOMETHING ***\r\n\r\n"
        "Section 1. General Terms of Use and Redistributing Project Gutenberg-tm electronic works\r\n"
    )


def test_strip_removes_header_footer_and_license():
    text = strip_gutenberg(fake_book())
    assert text.startswith("It is a truth")
    assert "gutenberg" not in text.casefold()
    assert "Terms of Use" not in text
    assert "\r" not in text
    assert "\n\n\n" not in text


def test_strip_requires_markers():
    with pytest.raises(SourceCheckError):
        strip_gutenberg("Title: Emma\n\n" + BODY)


def test_check_header_rejects_wrong_book_and_language():
    book = Book(1342, "Pride and Prejudice", "Jane Austen", "Pride and Prejudice")
    check_header(fake_book(), book)
    with pytest.raises(SourceCheckError):
        check_header(fake_book(title="Moby Dick"), book)
    with pytest.raises(SourceCheckError):
        check_header(fake_book(language="French"), book)


def test_build_corpus_joins_books_records_sources_and_skips_bad_ones(tmp_path):
    books = (
        Book(1, "Good One", "A", "Good One"),
        Book(2, "Wrong Id", "B", "Wrong Id"),
        Book(3, "Good Two", "C", "Good Two"),
    )
    pages = {
        "https://www.gutenberg.org/cache/epub/1/pg1.txt": fake_book(title="Good One", body="First book. " * 200),
        "https://www.gutenberg.org/cache/epub/2/pg2.txt": fake_book(title="Something Else"),
        "https://www.gutenberg.org/cache/epub/3/pg3.txt": fake_book(title="Good Two", body="Second book. " * 200),
    }
    output = tmp_path / "corpus.txt"

    report = build_corpus(output, books=books, fetch=pages.__getitem__, delay=0)

    assert report["books"] == 2
    assert [item["id"] for item in report["skipped"]] == [2]
    content = output.read_text(encoding="utf-8")
    assert content.index("First book.") < content.index("Second book.")
    assert "gutenberg" not in content.casefold()
    saved = json.loads((tmp_path / "corpus.txt.sources.json").read_text(encoding="utf-8"))
    assert all("Public domain" in item["license"] for item in saved["sources"])
    assert saved["sha256"] == report["sha256"]


def test_build_corpus_never_replaces_existing_corpus(tmp_path):
    output = tmp_path / "corpus.txt"
    output.write_text("already training on this", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_corpus(output, books=(), fetch=lambda url: "", delay=0)
    assert output.read_text(encoding="utf-8") == "already training on this"


def test_build_corpus_fails_when_nothing_downloads(tmp_path):
    def offline(url):
        raise OSError("no network")

    with pytest.raises(RuntimeError):
        build_corpus(tmp_path / "corpus.txt", books=BOOKS[:2], fetch=offline, delay=0)


def test_manifest_has_unique_ids_and_title_checks():
    ids = [book.gutenberg_id for book in BOOKS]
    assert len(ids) == len(set(ids))
    assert all(book.title_check for book in BOOKS)


def test_build_corpus_falls_back_to_the_next_address_and_logs(tmp_path):
    book = Book(7, "Seven", "G", "Seven")

    def flaky(url):
        if "cache/epub" in url and "pglaf" not in url:
            raise OSError("connection reset")
        return fake_book(title="Seven", body="Seventh book. " * 200)

    messages = []
    report = build_corpus(tmp_path / "corpus.txt", books=(book,), fetch=flaky, delay=0, log=messages.append)

    assert report["books"] == 1
    assert report["sources"][0]["source"].endswith("/ebooks/7.txt.utf-8")
    assert messages and messages[0].startswith("ok")


def test_build_corpus_failure_message_names_the_first_error(tmp_path):
    def offline(url):
        raise OSError("certificate verify failed")

    with pytest.raises(RuntimeError, match="certificate verify failed"):
        build_corpus(tmp_path / "corpus.txt", books=BOOKS[:1], fetch=offline, delay=0)
