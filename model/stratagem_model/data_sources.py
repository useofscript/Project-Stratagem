"""Every place Stratagem's training data comes from, with its licence.

This is the one list to check before adding data. ``docs/DATA_SOURCES.md``
explains it in plain words, and ``tests/test_data_sources.py`` fails when a
module downloads from a site, or declares a licence, that is not listed here.

To add a data source: add an entry below, add a row to the docs page, and
make the downloader check the licence before using the data.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSource:
    key: str
    name: str
    used_for: str
    licence: str
    # How the licence is checked when the data is fetched or made.
    checked_by: str
    # Modules that fetch or build this data.
    modules: tuple[str, ...]
    # Web sites the modules download from (host names only).
    hosts: tuple[str, ...] = ()
    # (module, constant) pairs whose value must equal ``licence``.
    licence_constants: tuple[tuple[str, str], ...] = ()


SOURCES: tuple[DataSource, ...] = (
    DataSource(
        key="gutenberg",
        name="Project Gutenberg books",
        used_for="book-and-code training: public-domain books, fiction and non-fiction",
        licence="Public domain in the USA (Project Gutenberg marking; header, footer and license text removed)",
        checked_by="title and language checked per book; header, footer and licence text removed; "
                   "each book's address, size and SHA-256 written to corpus.txt.sources.json",
        modules=("public_corpus", "bulk_books"),
        hosts=("www.gutenberg.org", "gutenberg.pglaf.org", "aleph.gutenberg.org"),
        licence_constants=(("public_corpus", "LICENSE"),),
    ),
    DataSource(
        key="open-code",
        name="Openly licensed code on GitHub (Luau, Roblox, 3D modelling and animation, small games)",
        used_for="book-and-code training",
        licence="MIT, MIT-0, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unlicense, 0BSD or CC0-1.0",
        checked_by="each repository's licence read from GitHub before download; any other licence is skipped; "
                   "vendored folders and files that look like secrets are left out",
        modules=("code_corpus",),
        hosts=("codeload.github.com", "api.github.com", "github.com"),
    ),
    DataSource(
        key="guts-and-bolts",
        name="Guts & Bolts code and docs",
        used_for="book-and-code training and Guts & Bolts practice chats",
        licence="Owner's own project, used with the owner's permission",
        checked_by="only the owner's own repository; files that look like secrets are left out",
        modules=("code_corpus", "gnb_knowledge"),
        hosts=("codeload.github.com",),
        licence_constants=(("code_corpus", "OWNER_LICENSE"),),
    ),
    DataSource(
        key="oasst2",
        name="OpenAssistant oasst2 conversations",
        used_for="chat training",
        licence="Apache-2.0",
        checked_by="the dataset card's licence is read before download and must be Apache-2.0",
        modules=("chat_data", "chat_session"),
        hosts=("huggingface.co",),
        licence_constants=(("chat_data", "OASST_LICENSE"),),
    ),
    DataSource(
        key="gsm8k",
        name="GSM8K grade-school maths problems (training split)",
        used_for="chat training: worked maths answers",
        licence="MIT",
        checked_by="the file's SHA-256 must match the copy checked on 25 Dec 2026",
        modules=("math_data",),
        hosts=("raw.githubusercontent.com", "github.com"),
        licence_constants=(("math_data", "GSM8K_LICENSE"),),
    ),
    DataSource(
        key="generated",
        name="Stratagem's own generated practice (maths, tool use, tool skills, server tools, game planning, lookup, "
             "Guts & Bolts Studio tools)",
        used_for="book-and-code and chat training",
        licence="Project-Stratagem's own generated data",
        checked_by="made by code in this repository; nothing downloaded",
        modules=("math_data", "tool_data", "tool_skills", "server_practice", "game_design",
                 "lookup_practice", "studio_practice"),
        licence_constants=(("math_data", "LICENSE"), ("tool_data", "LICENSE"),
                           ("tool_skills", "LICENSE"), ("server_practice", "LICENSE"),
                           ("game_design", "LICENSE"), ("lookup_practice", "LICENSE"), ("studio_practice", "LICENSE")),
    ),
    DataSource(
        key="fineweb-edu",
        name="FineWeb-Edu web pages (10-billion-token sample)",
        used_for="book-and-code training: educational web pages in modern English",
        licence="ODC-By 1.0 (Open Data Commons Attribution License), also subject to Common Crawl's terms of use",
        checked_by="the dataset card's licence is read before every download and must be odc-by; each file's "
                   "SHA-256 must match the one the site lists; pages holding a report card question are left out",
        modules=("web_text",),
        hosts=("huggingface.co",),
        licence_constants=(("web_text", "LICENSE"),),
    ),
    DataSource(
        key="coco",
        name="COCO 2017 photos and captions",
        used_for="picture training",
        licence="Captions CC BY 4.0 (COCO Consortium); photos only under CC BY 2.0, "
                "Flickr Commons (no known copyright restrictions) or United States Government Work",
        checked_by="each photo's licence is read from COCO's list; photos under any other licence are skipped",
        modules=("coco_fetch",),
        hosts=("images.cocodataset.org", "cocodataset.org"),
    ),
)

# Addresses in the code that are not data downloads.
NOT_DATA_HOSTS = frozenset({"localhost", "127.0.0.1", "example.com", "example.org"})


def by_key(key: str) -> DataSource:
    for source in SOURCES:
        if source.key == key:
            return source
    raise KeyError(key)


def listed_hosts() -> set[str]:
    return {host for source in SOURCES for host in source.hosts}


def listed_modules() -> set[str]:
    return {module for source in SOURCES for module in source.modules}
