"""Build a code corpus from openly licensed Luau and Roblox projects.

A second set, "3d", holds openly licensed 3D modelling and animation code:
Blender Python add-ons and scripts, mesh-processing libraries, and Roblox
motion, tween and CFrame libraries, with their documentation. A third set,
"games", holds openly licensed code of whole small games and game frameworks
(Roblox-style and LOVE games), so the model sees how games are put together.

Each source is a public GitHub repository. Before any of its code is used,
the downloader asks GitHub which license the repository declares and keeps
the repository only if that license allows training (MIT, Apache-2.0, BSD,
ISC and similar permissive licenses). The owner's own projects are included
with the owner's permission. Files that look like secrets, generated or
minified output, or vendored third-party code are left out.

Nothing is downloaded at import time and no code is stored in this
repository. Run this module on the training machine. It uses only the Python
standard library, so it also runs as a plain script.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

USER_AGENT = "Mozilla/5.0 (compatible; stratagem-corpus-fetcher/0.2)"
ARCHIVE_URL = "https://codeload.github.com/{owner}/{repo}/zip/HEAD"
LICENSE_API = "https://api.github.com/repos/{owner}/{repo}/license"

# SPDX identifiers whose terms allow using the code to train a model.
ALLOWED_LICENSES = frozenset({
    "MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC",
    "Zlib", "Unlicense", "0BSD", "CC0-1.0",
})
OWNER_LICENSE = "Owner's own project, used with the owner's permission"

LUAU = (".lua", ".luau")
GAME_CODE = (".lua", ".luau", ".cpp", ".hpp", ".h", ".c", ".js", ".mjs", ".ts", ".py", ".sql", ".java", ".md")


@dataclass(frozen=True)
class Repo:
    owner: str
    name: str
    extensions: tuple[str, ...] = LUAU
    # True only for the owner's own repositories, which skip the license check.
    owners_own: bool = False
    note: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"


REPOS: tuple[Repo, ...] = (
    Repo("luau-lang", "luau", note="the Luau language: tests and examples"),
    Repo("Roblox", "roact"),
    Repo("Roblox", "rodux"),
    Repo("Roblox", "roact-rodux"),
    Repo("Roblox", "react-lua"),
    Repo("Roblox", "testez"),
    Repo("evaera", "roblox-lua-promise"),
    Repo("Sleitnick", "Knit"),
    Repo("Sleitnick", "RbxUtil"),
    Repo("Quenty", "NevermoreEngine"),
    Repo("dphfox", "Fusion"),
    Repo("osyrisrblx", "t"),
    Repo("matter-ecs", "matter"),
    Repo("Ukendio", "jecs"),
    Repo("centau", "vide"),
    Repo("littensy", "charm"),
    Repo("howmanysmall", "Janitor"),
    Repo("1ForeverHD", "ZonePlus"),
    Repo("1ForeverHD", "TopbarPlus"),
    Repo("guts-bolts", "guts-bolts", GAME_CODE, owners_own=True, note="Guts & Bolts, the owner's own project"),
)

MODELLING = (".py", ".md")
MOTION = (".lua", ".luau", ".md")

# 3D modelling and animation. Every repository still has to pass the license
# check when it is downloaded.
REPOS_3D: tuple[Repo, ...] = (
    Repo("KhronosGroup", "glTF-Blender-IO", MODELLING, note="Blender's glTF import and export: meshes, rigs, animation"),
    Repo("EpicGames", "BlenderTools", MODELLING, note="Blender add-ons for game rigs and animation export"),
    Repo("njanakiev", "blender-scripting", MODELLING, note="Blender Python scripting examples"),
    Repo("mikedh", "trimesh", MODELLING, note="mesh loading, editing and processing in Python"),
    Repo("fogleman", "sdf", MODELLING, note="building meshes from signed distance functions"),
    Repo("Reselim", "Flipper", MOTION, note="Roblox motion and animation library"),
    Repo("fraktality", "spr", MOTION, note="Roblox spring animation"),
    Repo("ffrostfall", "crunchyroll", MOTION, note="Roblox custom animation solver"),
    Repo("isoopod", "Quaternion-RBLX", MOTION, note="Roblox rotations with quaternions and CFrames"),
    Repo("MrChickenRocket", "sdf-procedural-toolkit", MOTION, note="Roblox procedural mesh toolkit"),
)
GAME_FILES = (".lua", ".luau", ".md")

# Whole small games and game frameworks, for learning how a game fits together
# (rounds, scoring, enemies, levels, menus). Licenses were read from each
# repository's LICENSE file when added (30 Dec 2026), and are checked again at
# download time like every other repository.
REPOS_GAMES: tuple[Repo, ...] = (
    Repo("PacktPublishing", "Coding-Roblox-Games-Made-Easy", GAME_FILES,
         note="a book's Roblox games step by step: obby, battle royale, and more (MIT)"),
    Repo("Sleitnick", "AeroGameFramework", GAME_FILES, note="a Roblox game framework: services, controllers, modules (MIT)"),
    Repo("nidorx", "ecs-lua", GAME_FILES, note="entity component system for Lua and Roblox games (MIT)"),
    Repo("noooway", "love2d_arkanoid_tutorial", GAME_FILES,
         note="a breakout game built up in small steps, with the reasoning written down (MIT)"),
    Repo("whyboris", "Gravity-Wars", GAME_FILES, note="a small artillery game in LOVE (MIT)"),
    Repo("a327ex", "SNKRX", GAME_FILES, note="a whole arcade game in LOVE: enemies, waves, shop, menus (MIT code)"),
)
REPO_SETS: dict[str, tuple[Repo, ...]] = {"code": REPOS, "3d": REPOS_3D, "games": REPOS_GAMES}

_EXCLUDED_PARTS = {
    "node_modules", "vendor", "vendored", "third_party", "third-party", "thirdparty",
    "external", "extern", "deps", "dist", "build", "out", ".git", "packages", "Packages",
    "DevPackages", "_Index",
}
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{10,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(r"\b(?:api[_-]?key|secret|password|service[_-]?role[_-]?key|token)\b\s*[:=]\s*['\"][^'\"\s]{16,}['\"]", re.I),
)
MAX_FILE_BYTES = 200_000


class LicenseError(ValueError):
    """The repository's declared license does not allow training."""


@dataclass
class RepoResult:
    files: list[tuple[str, str]] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


def _get(url: str, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https hosts
        return response.read()


def check_license(repo: Repo, fetch: Callable[[str], bytes]) -> str:
    """Return the license to record for ``repo``, or raise LicenseError."""
    if repo.owners_own:
        return OWNER_LICENSE
    info = json.loads(fetch(LICENSE_API.format(owner=repo.owner, repo=repo.name)).decode("utf-8"))
    spdx = (info.get("license") or {}).get("spdx_id") or "NOASSERTION"
    if spdx not in ALLOWED_LICENSES:
        raise LicenseError(f"license {spdx} is not on the allowed list")
    return spdx


def looks_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def looks_generated(text: str) -> bool:
    lines = text.splitlines() or [""]
    longest = max(len(line) for line in lines)
    average = sum(len(line) for line in lines) / len(lines)
    return longest > 2000 or average > 200


def extract_files(archive: bytes, repo: Repo) -> RepoResult:
    """Pick the usable source files out of a GitHub zip archive."""
    result = RepoResult()
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for info in bundle.infolist():
            if info.is_dir():
                continue
            # GitHub archives put everything under "<repo>-<ref>/".
            parts = info.filename.split("/")[1:]
            path = "/".join(parts)
            if not path or not path.lower().endswith(repo.extensions):
                continue
            if any(part in _EXCLUDED_PARTS for part in parts[:-1]) or ".min." in parts[-1]:
                result.skip("vendored or generated folder")
                continue
            if info.file_size > MAX_FILE_BYTES:
                result.skip("larger than 200 KB")
                continue
            try:
                text = bundle.read(info).decode("utf-8")
            except UnicodeDecodeError:
                result.skip("not UTF-8 text")
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
            if not text.strip():
                result.skip("empty")
                continue
            if looks_secret(text):
                result.skip("looks like it holds a secret")
                continue
            if looks_generated(text):
                result.skip("looks generated or minified")
                continue
            result.files.append((path, text))
    return result


def build_code_corpus(output: Path, *, repos: tuple[Repo, ...] = REPOS,
                      fetch: Callable[[str], bytes] = _get, delay: float = 1.0, force: bool = False,
                      log: Callable[[str], None] = lambda message: None) -> dict:
    """Download, filter and join the repositories' code into one file."""
    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists; use --force to rebuild it")
    seen: set[str] = set()
    chunks: list[str] = []
    sources: list[dict] = []
    skipped_repos: list[dict] = []
    for index, repo in enumerate(repos):
        try:
            license_name = check_license(repo, fetch)
            result = extract_files(fetch(ARCHIVE_URL.format(owner=repo.owner, repo=repo.name)), repo)
        except Exception as exc:  # one repository must not stop the rest
            skipped_repos.append({"repo": repo.full_name, "reason": f"{type(exc).__name__}: {exc}"})
            log(f"skip  {repo.full_name}: {type(exc).__name__}: {exc}")
        else:
            used = 0
            size = 0
            for path, text in result.files:
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    result.skip("duplicate of a file already included")
                    continue
                seen.add(digest)
                chunks.append(f"### File: {repo.full_name}/{path}\n{text.rstrip()}\n")
                used += 1
                size += len(text)
            sources.append({
                "repo": repo.full_name, "source": f"https://github.com/{repo.full_name}",
                "license": license_name, "files": used, "characters": size,
                "left_out": result.skipped, "note": repo.note,
            })
            log(f"ok    {repo.full_name} ({license_name}): {used} files, {size:,} characters")
        if delay and index + 1 < len(repos):
            time.sleep(delay)

    if not chunks:
        first = skipped_repos[0]["reason"] if skipped_repos else "no repositories listed"
        raise RuntimeError(f"No code could be collected. First error: {first}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("\n".join(chunks), encoding="utf-8", newline="\n")
    os.replace(temporary, output)
    report = {
        "format_version": 1, "output": str(output), "repos": len(sources), "files": len(chunks),
        "skipped_repos": skipped_repos, "bytes": output.stat().st_size,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "sources": sources,
    }
    output.with_suffix(output.suffix + ".sources.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def combine(parts: list[Path], output: Path) -> dict:
    """Join several corpus files into one training corpus, atomically.

    Streams the files so a corpus of several gigabytes needs little memory.
    Parts are separated by one blank line.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as target:
        last = b"\n\n"
        for position, part in enumerate(parts):
            if position:
                gap = b"\n" if last.endswith(b"\n") else b"\n\n"
                target.write(gap)
                digest.update(gap)
            with part.open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    target.write(chunk)
                    digest.update(chunk)
                    last = chunk
        if not last.endswith(b"\n"):
            target.write(b"\n")
            digest.update(b"\n")
    os.replace(temporary, output)
    return {"output": str(output), "parts": [str(part) for part in parts], "bytes": output.stat().st_size,
            "sha256": digest.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = sub.add_parser("fetch", help="download and filter the code")
    fetch_cmd.add_argument("--output", required=True)
    fetch_cmd.add_argument("--force", action="store_true")
    fetch_cmd.add_argument("--delay", type=float, default=1.0)
    fetch_cmd.add_argument("--set", choices=sorted(REPO_SETS), default="code",
                           help="which repositories: Luau/Roblox code, or 3D modelling and animation")
    combine_cmd = sub.add_parser("combine", help="join corpus files into one")
    combine_cmd.add_argument("--output", required=True)
    combine_cmd.add_argument("parts", nargs="+")
    list_cmd = sub.add_parser("list", help="print the repository list")
    list_cmd.add_argument("--set", choices=sorted(REPO_SETS), default="code")
    args = parser.parse_args()
    if args.command == "list":
        for repo in REPO_SETS[args.set]:
            print(f"{repo.full_name}{'  (owner' + chr(39) + 's own)' if repo.owners_own else ''}")
        return
    if args.command == "combine":
        print(json.dumps(combine([Path(part) for part in args.parts], Path(args.output)), indent=2))
        return
    report = build_code_corpus(Path(args.output), repos=REPO_SETS[args.set], delay=args.delay, force=args.force,
                               log=lambda message: print(message, flush=True))
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}, indent=2, ensure_ascii=False))
    print(f"Per-repository sources and licenses: {args.output}.sources.json")


if __name__ == "__main__":
    main()
