"""The list of training data sources must cover every downloader and licence in the code."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from urllib.parse import urlsplit

from stratagem_model import data_sources

PACKAGE = Path(data_sources.__file__).resolve().parent
DOCS = PACKAGE.parents[1] / "docs" / "DATA_SOURCES.md"
URL = re.compile(r"https?://[^\s\"')`]+")
LICENCE_NAME = re.compile(r"^(?:[A-Z0-9]+_)*(?:SOURCE|LICEN[CS]E)$")


def package_modules() -> dict[str, Path]:
    return {path.stem: path for path in sorted(PACKAGE.glob("*.py"))
            if path.stem not in {"__init__", "data_sources"}}


def string_constants(path: Path) -> dict[str, str]:
    """Module-level NAME = "text" assignments."""
    found = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node.value.value
    return found


def hosts_in(path: Path) -> set[str]:
    hosts = set()
    for url in URL.findall(path.read_text(encoding="utf-8")):
        host = urlsplit(url).hostname or ""
        if host and "{" not in url.split("/")[2]:
            hosts.add(host)
    return hosts


def test_every_download_site_is_listed():
    listed = data_sources.listed_hosts() | data_sources.NOT_DATA_HOSTS
    missing = {f"{name}: {host}" for name, path in package_modules().items()
               for host in hosts_in(path) if host not in listed}
    assert not missing, ("These modules download from sites missing from data_sources.SOURCES "
                         f"(add them, with their licence): {sorted(missing)}")


def test_every_module_that_declares_a_licence_is_listed():
    listed = data_sources.listed_modules()
    declaring = {name for name, path in package_modules().items()
                 if any(LICENCE_NAME.match(constant) for constant in string_constants(path))}
    assert declaring <= listed, f"Not in data_sources.SOURCES: {sorted(declaring - listed)}"


def test_listed_modules_exist():
    assert data_sources.listed_modules() <= set(package_modules())


def test_licence_constants_match_the_list():
    modules = package_modules()
    for source in data_sources.SOURCES:
        for module, constant in source.licence_constants:
            value = string_constants(modules[module]).get(constant)
            if value is None:  # e.g. LICENSE = OWNER_LICENSE, checked through the other name
                continue
            assert value == source.licence, f"{module}.{constant} is {value!r}, the list says {source.licence!r}"


def test_keys_are_unique():
    keys = [source.key for source in data_sources.SOURCES]
    assert len(keys) == len(set(keys))
    assert data_sources.by_key("gsm8k").licence == "MIT"


def test_docs_page_names_every_source():
    page = DOCS.read_text(encoding="utf-8")
    for source in data_sources.SOURCES:
        assert source.name in page, f"docs/DATA_SOURCES.md is missing {source.name!r}"


def test_scan_finds_a_new_site(tmp_path):
    sample = tmp_path / "new_data.py"
    sample.write_text('URL = "https://data.example.net/set.zip"\nLOCAL = "http://127.0.0.1:{port}/"\n')
    # The 127.0.0.1 address has a {port} placeholder, so it is skipped.
    assert hosts_in(sample) == {"data.example.net"}
    assert "data.example.net" not in data_sources.listed_hosts()
