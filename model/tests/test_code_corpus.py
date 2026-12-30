import io
import json
import zipfile
from pathlib import Path

import pytest

from stratagem_model.code_corpus import (
    ARCHIVE_URL,
    LICENSE_API,
    OWNER_LICENSE,
    REPOS,
    LicenseError,
    Repo,
    build_code_corpus,
    check_license,
    combine,
    extract_files,
)


def make_zip(files: dict[str, str], top: str = "repo-main") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for path, text in files.items():
            bundle.writestr(f"{top}/{path}", text)
    return buffer.getvalue()


def license_json(spdx):
    return json.dumps({"license": {"spdx_id": spdx}}).encode()


def test_check_license_accepts_permissive_and_rejects_others():
    repo = Repo("a", "b")
    assert check_license(repo, lambda url: license_json("MIT")) == "MIT"
    with pytest.raises(LicenseError):
        check_license(repo, lambda url: license_json("GPL-3.0"))
    with pytest.raises(LicenseError):
        check_license(repo, lambda url: json.dumps({"license": None}).encode())


def test_owners_own_repo_skips_the_license_lookup():
    def no_network(url):
        raise AssertionError("should not be called")

    assert check_license(Repo("me", "mine", owners_own=True), no_network) == OWNER_LICENSE


def test_extract_files_filters_vendored_secret_generated_and_other_languages():
    archive = make_zip({
        "src/Player.luau": "local Players = game:GetService(\"Players\")\nreturn Players\n",
        "src/util.lua": "return function(x) return x * 2 end\n",
        "README.md": "# not Luau\n",
        "Packages/_Index/dep/init.lua": "return {}\n",
        "src/keys.lua": "local token = \"ghp_abcdefghijklmnopqrstuvwxyz0123456789\"\n",
        "src/bundle.lua": "x=1;" * 1000 + "\n",
        "src/empty.lua": "   \n",
    })
    result = extract_files(archive, Repo("a", "b"))
    paths = sorted(path for path, _ in result.files)
    assert paths == ["src/Player.luau", "src/util.lua"]
    assert result.skipped["vendored or generated folder"] == 1
    assert result.skipped["looks like it holds a secret"] == 1
    assert result.skipped["looks generated or minified"] == 1


def test_build_code_corpus_records_licenses_skips_bad_repos_and_dedupes(tmp_path):
    good = Repo("good", "lib")
    gpl = Repo("gpl", "lib")
    copy = Repo("copy", "lib")
    pages = {
        LICENSE_API.format(owner="good", repo="lib"): license_json("Apache-2.0"),
        ARCHIVE_URL.format(owner="good", repo="lib"): make_zip({"init.lua": "return 'good'\n"}),
        LICENSE_API.format(owner="gpl", repo="lib"): license_json("GPL-3.0"),
        LICENSE_API.format(owner="copy", repo="lib"): license_json("MIT"),
        ARCHIVE_URL.format(owner="copy", repo="lib"): make_zip({"same.lua": "return 'good'\n", "new.lua": "return 2\n"}),
    }
    output = tmp_path / "code.txt"
    report = build_code_corpus(output, repos=(good, gpl, copy), fetch=pages.__getitem__, delay=0)

    assert report["repos"] == 2
    assert [item["repo"] for item in report["skipped_repos"]] == ["gpl/lib"]
    text = output.read_text(encoding="utf-8")
    assert "### File: good/lib/init.lua" in text
    assert "### File: copy/lib/new.lua" in text
    assert "copy/lib/same.lua" not in text
    saved = json.loads((tmp_path / "code.txt.sources.json").read_text(encoding="utf-8"))
    assert {item["repo"]: item["license"] for item in saved["sources"]} == {"good/lib": "Apache-2.0", "copy/lib": "MIT"}


def test_build_code_corpus_keeps_an_existing_file(tmp_path):
    output = tmp_path / "code.txt"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_code_corpus(output, repos=(), fetch=lambda url: b"", delay=0)


def test_combine_joins_parts_in_order(tmp_path):
    books = tmp_path / "books.txt"
    code = tmp_path / "code.txt"
    books.write_text("Call me Ishmael.\n", encoding="utf-8")
    code.write_text("return 1\n", encoding="utf-8")
    report = combine([books, code], tmp_path / "corpus.txt")
    assert (tmp_path / "corpus.txt").read_text(encoding="utf-8") == "Call me Ishmael.\n\nreturn 1\n"
    assert report["bytes"] > 0


def test_repo_list_is_unique_and_only_owners_own_skip_license_checks():
    names = [repo.full_name.lower() for repo in REPOS]
    assert len(names) == len(set(names))
    assert [repo.full_name for repo in REPOS if repo.owners_own] == ["guts-bolts/guts-bolts"]


def test_3d_set_is_unique_licensed_and_separate_from_the_code_set():
    from stratagem_model.code_corpus import REPO_SETS, REPOS_3D
    names = [repo.full_name.lower() for repo in REPOS_3D]
    assert len(names) == len(set(names))
    assert not any(repo.owners_own for repo in REPOS_3D)
    assert not set(names) & {repo.full_name.lower() for repo in REPOS}
    assert REPO_SETS["3d"] is REPOS_3D
    assert all(".md" in repo.extensions for repo in REPOS_3D)


def test_games_set_is_unique_licensed_and_separate():
    from stratagem_model.code_corpus import REPO_SETS, REPOS_3D, REPOS_GAMES
    names = [repo.full_name.lower() for repo in REPOS_GAMES]
    assert len(names) == len(set(names)) >= 5
    assert not any(repo.owners_own for repo in REPOS_GAMES)
    others = {repo.full_name.lower() for repo in REPOS + REPOS_3D}
    assert not set(names) & others
    assert REPO_SETS["games"] is REPOS_GAMES
    assert all(".lua" in repo.extensions and repo.note for repo in REPOS_GAMES)


def test_the_corpus_mixes_in_the_game_code():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    assert '"games.txt"' in (scripts / "combine-corpus.ps1").read_text(encoding="utf-8")
    assert "fetch --set games" in (scripts / "fetch-code-corpus.ps1").read_text(encoding="utf-8")
