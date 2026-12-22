"""Build a first pretraining corpus from public-domain books.

Every source is a book that Project Gutenberg marks as public domain in the
United States: English-language originals published before 1929, chosen so
no translator's copyright is involved. The downloader removes Project
Gutenberg's header, footer and license text, which leaves plain public-domain
text that can be used for training without the Project Gutenberg trademark
license.

Nothing is downloaded at import time and no book text is stored in this
repository. Run ``stratagem-fetch-public-corpus`` on the training machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

LICENSE = "Public domain in the USA (Project Gutenberg marking; header, footer and license text removed)"
# Tried in order until one works. All are Project Gutenberg's own addresses.
SOURCE_URLS = (
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://www.gutenberg.org/ebooks/{id}.txt.utf-8",
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",
)
SOURCE_URL = SOURCE_URLS[0]
USER_AGENT = "Mozilla/5.0 (compatible; stratagem-corpus-fetcher/0.2)"


@dataclass(frozen=True)
class Book:
    gutenberg_id: int
    title: str
    author: str
    # Text that must appear in the downloaded file's "Title:" line. This guards
    # against a wrong ID pulling in a different book.
    title_check: str


BOOKS: tuple[Book, ...] = (
    Book(1342, "Pride and Prejudice", "Jane Austen", "Pride and Prejudice"),
    Book(158, "Emma", "Jane Austen", "Emma"),
    Book(161, "Sense and Sensibility", "Jane Austen", "Sense and Sensibility"),
    Book(105, "Persuasion", "Jane Austen", "Persuasion"),
    Book(84, "Frankenstein", "Mary Shelley", "Frankenstein"),
    Book(11, "Alice's Adventures in Wonderland", "Lewis Carroll", "Alice"),
    Book(1661, "The Adventures of Sherlock Holmes", "Arthur Conan Doyle", "Sherlock Holmes"),
    Book(244, "A Study in Scarlet", "Arthur Conan Doyle", "Study in Scarlet"),
    Book(2852, "The Hound of the Baskervilles", "Arthur Conan Doyle", "Baskervilles"),
    Book(98, "A Tale of Two Cities", "Charles Dickens", "Tale of Two Cities"),
    Book(1400, "Great Expectations", "Charles Dickens", "Great Expectations"),
    Book(730, "Oliver Twist", "Charles Dickens", "Oliver Twist"),
    Book(46, "A Christmas Carol", "Charles Dickens", "Christmas Carol"),
    Book(2701, "Moby-Dick", "Herman Melville", "Moby"),
    Book(74, "The Adventures of Tom Sawyer", "Mark Twain", "Tom Sawyer"),
    Book(76, "Adventures of Huckleberry Finn", "Mark Twain", "Huckleberry Finn"),
    Book(345, "Dracula", "Bram Stoker", "Dracula"),
    Book(174, "The Picture of Dorian Gray", "Oscar Wilde", "Dorian Gray"),
    Book(43, "The Strange Case of Dr. Jekyll and Mr. Hyde", "Robert Louis Stevenson", "Jekyll"),
    Book(120, "Treasure Island", "Robert Louis Stevenson", "Treasure Island"),
    Book(215, "The Call of the Wild", "Jack London", "Call of the Wild"),
    Book(768, "Wuthering Heights", "Emily Brontë", "Wuthering Heights"),
    Book(1260, "Jane Eyre", "Charlotte Brontë", "Jane Eyre"),
    Book(36, "The War of the Worlds", "H. G. Wells", "War of the Worlds"),
    Book(35, "The Time Machine", "H. G. Wells", "Time Machine"),
    Book(219, "Heart of Darkness", "Joseph Conrad", "Heart of Darkness"),
    Book(55, "The Wonderful Wizard of Oz", "L. Frank Baum", "Wizard of Oz"),
    Book(16, "Peter Pan", "J. M. Barrie", "Peter Pan"),
    Book(45, "Anne of Green Gables", "L. M. Montgomery", "Anne of Green Gables"),
    Book(514, "Little Women", "Louisa May Alcott", "Little Women"),
    Book(205, "Walden", "Henry David Thoreau", "Walden"),
    Book(236, "The Jungle Book", "Rudyard Kipling", "Jungle Book"),
    Book(64317, "The Great Gatsby", "F. Scott Fitzgerald", "Great Gatsby"),
    Book(1023, "Bleak House", "Charles Dickens", "Bleak House"),
    Book(766, "David Copperfield", "Charles Dickens", "David Copperfield"),
    Book(580, "The Pickwick Papers", "Charles Dickens", "Pickwick"),
    Book(786, "Hard Times", "Charles Dickens", "Hard Times"),
    Book(145, "Middlemarch", "George Eliot", "Middlemarch"),
    Book(550, "Silas Marner", "George Eliot", "Silas Marner"),
    Book(6688, "The Mill on the Floss", "George Eliot", "Mill on the Floss"),
    Book(110, "Tess of the d'Urbervilles", "Thomas Hardy", "Tess"),
    Book(153, "Jude the Obscure", "Thomas Hardy", "Jude"),
    Book(107, "Far from the Madding Crowd", "Thomas Hardy", "Madding Crowd"),
    Book(41, "The Legend of Sleepy Hollow", "Washington Irving", "Sleepy Hollow"),
    Book(2147, "The Works of Edgar Allan Poe, Volume 1", "Edgar Allan Poe", "Poe"),
    Book(2148, "The Works of Edgar Allan Poe, Volume 2", "Edgar Allan Poe", "Poe"),
    Book(1952, "The Yellow Wallpaper", "Charlotte Perkins Gilman", "Yellow Wallpaper"),
    Book(160, "The Awakening", "Kate Chopin", "Awakening"),
    Book(2814, "Dubliners", "James Joyce", "Dubliners"),
    Book(4217, "A Portrait of the Artist as a Young Man", "James Joyce", "Portrait of the Artist"),
    Book(4300, "Ulysses", "James Joyce", "Ulysses"),
    Book(5230, "The Invisible Man", "H. G. Wells", "Invisible Man"),
    Book(159, "The Island of Doctor Moreau", "H. G. Wells", "Moreau"),
    Book(140, "The Jungle", "Upton Sinclair", "The Jungle"),
    Book(3825, "Pygmalion", "George Bernard Shaw", "Pygmalion"),
    Book(844, "The Importance of Being Earnest", "Oscar Wilde", "Importance of Being Earnest"),
    Book(100, "The Complete Works of William Shakespeare", "William Shakespeare", "Shakespeare"),
    Book(113, "The Secret Garden", "Frances Hodgson Burnett", "Secret Garden"),
    Book(271, "Black Beauty", "Anna Sewell", "Black Beauty"),
    Book(521, "Robinson Crusoe", "Daniel Defoe", "Robinson Crusoe"),
    Book(829, "Gulliver's Travels", "Jonathan Swift", "Gulliver"),
    Book(12, "Through the Looking-Glass", "Lewis Carroll", "Looking-Glass"),
    Book(2097, "The Sign of the Four", "Arthur Conan Doyle", "Sign of the Four"),
    Book(834, "The Memoirs of Sherlock Holmes", "Arthur Conan Doyle", "Memoirs of Sherlock Holmes"),
    Book(108, "The Return of Sherlock Holmes", "Arthur Conan Doyle", "Return of Sherlock Holmes"),
    Book(62, "A Princess of Mars", "Edgar Rice Burroughs", "Princess of Mars"),
    Book(78, "Tarzan of the Apes", "Edgar Rice Burroughs", "Tarzan"),
    Book(1155, "The Secret Adversary", "Agatha Christie", "Secret Adversary"),
    Book(863, "The Mysterious Affair at Styles", "Agatha Christie", "Styles"),
    Book(10007, "Carmilla", "J. Sheridan Le Fanu", "Carmilla"),
    Book(203, "Uncle Tom's Cabin", "Harriet Beecher Stowe", "Uncle Tom"),
    Book(33, "The Scarlet Letter", "Nathaniel Hawthorne", "Scarlet Letter"),
    Book(1322, "Leaves of Grass", "Walt Whitman", "Leaves of Grass"),
    Book(23, "Narrative of the Life of Frederick Douglass", "Frederick Douglass", "Frederick Douglass"),
    Book(421, "Kidnapped", "Robert Louis Stevenson", "Kidnapped"),
    Book(1837, "The Prince and the Pauper", "Mark Twain", "Prince and the Pauper"),
    Book(3176, "The Innocents Abroad", "Mark Twain", "Innocents Abroad"),
    Book(86, "A Connecticut Yankee in King Arthur's Court", "Mark Twain", "Connecticut Yankee"),
    Book(245, "Life on the Mississippi", "Mark Twain", "Mississippi"),
    Book(16389, "The Enchanted April", "Elizabeth von Arnim", "Enchanted April"),
    Book(1228, "On the Origin of Species", "Charles Darwin", "Origin of Species"),
    Book(3300, "The Wealth of Nations", "Adam Smith", "Wealth of Nations"),
    Book(34901, "On Liberty", "John Stuart Mill", "On Liberty"),
    Book(1404, "The Federalist Papers", "Alexander Hamilton, James Madison and John Jay", "Federalist"),
    Book(147, "Common Sense", "Thomas Paine", "Common Sense"),
    Book(7370, "Second Treatise of Government", "John Locke", "Second Treatise"),
    Book(5827, "The Problems of Philosophy", "Bertrand Russell", "Problems of Philosophy"),
    Book(3207, "Leviathan", "Thomas Hobbes", "Leviathan"),
)

_START = re.compile(r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.I | re.M)
_END = re.compile(r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.I | re.M)
_TITLE = re.compile(r"^Title:\s*(.+)$", re.M)
_LANGUAGE = re.compile(r"^Language:\s*(.+)$", re.M)


class SourceCheckError(ValueError):
    """The downloaded file is not the book the manifest expects."""


def check_header(raw: str, book: Book) -> None:
    """Make sure a downloaded file is the expected English book."""
    header = raw[:20000]
    title = _TITLE.search(header)
    if not title or book.title_check.casefold() not in title.group(1).casefold():
        found = title.group(1).strip() if title else "no Title line"
        raise SourceCheckError(f"expected a title containing {book.title_check!r}, found {found!r}")
    language = _LANGUAGE.search(header)
    if language and "english" not in language.group(1).casefold():
        raise SourceCheckError(f"expected English, found {language.group(1).strip()!r}")


def strip_gutenberg(raw: str) -> str:
    """Return only the book's own text, without Project Gutenberg's wrapper."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    start = _START.search(text)
    end = _END.search(text)
    if not start or not end or end.start() <= start.end():
        raise SourceCheckError("could not find the Project Gutenberg start and end markers")
    body = text[start.end():end.start()]
    # Drop any leftover lines that mention Project Gutenberg (credits, notes).
    lines = [line for line in body.split("\n") if "gutenberg" not in line.casefold()]
    body = "\n".join(lines)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) < 1000:
        raise SourceCheckError("book text is unexpectedly short after cleaning")
    return body + "\n"


def _download(url: str, timeout: float = 60.0) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
        return response.read().decode("utf-8-sig", errors="replace")


def build_corpus(output: Path, *, books: tuple[Book, ...] = BOOKS,
                 fetch: Callable[[str], str] = _download, delay: float = 2.0,
                 force: bool = False, log: Callable[[str], None] = lambda message: None) -> dict:
    """Download, clean and join the books into one UTF-8 corpus file.

    An existing corpus is never replaced unless ``force`` is set, because a
    resumed training run refuses a corpus whose bytes have changed.
    """
    if output.exists() and not force:
        raise FileExistsError(
            f"{output} already exists. Training checkpoints are tied to the exact corpus bytes, "
            "so it is not replaced. Use --force to rebuild it and start a new checkpoint directory."
        )
    parts: list[str] = []
    sources: list[dict] = []
    skipped: list[dict] = []
    for index, book in enumerate(books):
        text = None
        url = ""
        reasons: list[str] = []
        for template in SOURCE_URLS:
            url = template.format(id=book.gutenberg_id)
            try:
                raw = fetch(url)
                check_header(raw, book)
                text = strip_gutenberg(raw)
                break
            except SourceCheckError as exc:  # the right file but the wrong book: don't try mirrors
                reasons.append(f"{url}: {exc}")
                break
            except Exception as exc:  # network trouble: try the next address
                reasons.append(f"{url}: {type(exc).__name__}: {exc}")
        if text is None:
            skipped.append({"id": book.gutenberg_id, "title": book.title, "reason": " | ".join(reasons)})
            log(f"skip  {book.gutenberg_id:>6} {book.title}: {reasons[-1] if reasons else 'unknown'}")
        else:
            parts.append(text)
            sources.append({
                "id": book.gutenberg_id, "title": book.title, "author": book.author,
                "source": url, "license": LICENSE, "characters": len(text),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            })
            log(f"ok    {book.gutenberg_id:>6} {book.title} ({len(text):,} characters)")
        if delay and index + 1 < len(books):
            time.sleep(delay)

    if not parts:
        first = skipped[0]["reason"] if skipped else "no books listed"
        raise RuntimeError(f"No books could be downloaded. First error: {first}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n\n".join(parts), encoding="utf-8", newline="\n")
    os.replace(temporary, output)

    report = {
        "format_version": 1, "output": str(output), "books": len(sources),
        "skipped": skipped, "bytes": output.stat().st_size,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "sources": sources,
    }
    report_path = output.with_suffix(output.suffix + ".sources.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Destination UTF-8 corpus file")
    parser.add_argument("--force", action="store_true", help="Rebuild even if the corpus file exists")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds to wait between downloads")
    parser.add_argument("--list", action="store_true", help="Only print the book list and licenses")
    args = parser.parse_args()
    if args.list:
        for book in BOOKS:
            print(f"{book.gutenberg_id:>6}  {book.title} ({book.author})")
        print(f"\nLicense for all: {LICENSE}")
        return
    report = build_corpus(Path(args.output), delay=args.delay, force=args.force,
                          log=lambda message: print(message, flush=True))
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2, ensure_ascii=False))
    print(f"Per-book sources and licenses: {args.output}.sources.json")


if __name__ == "__main__":
    main()
