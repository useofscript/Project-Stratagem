"""Turn files a person sends into text Stratagem can read.

Everything here runs locally with the Python standard library only: no
third-party parsers, no network, no telemetry. Supported today:

* plain text and source code (UTF-8, UTF-8 with BOM, UTF-16 with BOM)
* PDF text, using a small built-in extractor for the common case of
  Flate-compressed or uncompressed content streams with simple fonts

Images are recognised by their file signature so callers can route them to
the vision encoder (see ``docs/MULTIMODAL.md``); this module never tries to
read pixels. Anything else is reported as unsupported instead of being fed to
the model as garbage.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import dataclass
from pathlib import Path
import re
import zlib

MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_CHARS = 200_000
MAX_PDF_INFLATED_BYTES = 64 * 1024 * 1024

CODE_LANGUAGES = {
    ".py": "python", ".lua": "lua", ".luau": "luau", ".rs": "rust", ".js": "javascript",
    ".mjs": "javascript", ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".jsx": "javascript", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".java": "java", ".kt": "kotlin", ".go": "go", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".sh": "shell", ".bash": "shell", ".ps1": "powershell",
    ".psm1": "powershell", ".bat": "batch", ".cmd": "batch", ".sql": "sql", ".html": "html",
    ".htm": "html", ".css": "css", ".json": "json", ".toml": "toml", ".yaml": "yaml",
    ".yml": "yaml", ".xml": "xml", ".ini": "ini", ".cfg": "ini", ".glsl": "glsl",
    ".hlsl": "hlsl", ".zig": "zig", ".asm": "assembly", ".s": "assembly",
}

IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
)


class FileInputError(ValueError):
    """A file could not be turned into model input."""


@dataclass(frozen=True)
class FileAttachment:
    name: str
    kind: str  # "text", "code", "pdf" or "image"
    text: str = ""
    language: str = ""
    truncated: bool = False
    note: str = ""
    data: bytes = b""  # raw bytes, kept only for images

    def excerpt(self, query: str, max_chars: int) -> "FileAttachment":
        """A copy holding only the parts that best match ``query`` (for a small context)."""
        text, cut = relevant_excerpt(self.text, query, max_chars)
        if not cut:
            return self
        note = "showing only the parts that best match the question"
        return FileAttachment(self.name, self.kind, text, self.language, False,
                              f"{self.note}; {note}" if self.note else note, self.data)

    def as_prompt_text(self) -> str:
        """Render the attachment as a tagged block for the prompt."""
        if self.kind == "image":
            raise FileInputError("images must go through the vision encoder, not the text prompt")
        label = self.kind if not self.language else f"code:{self.language}"
        lines = [f'<file name="{self.name}" type="{label}">']
        if self.note:
            lines.append(f"[{self.note}]")
        lines.append(self.text)
        if self.truncated:
            lines.append("[file cut short here]")
        lines.append("</file>")
        return "\n".join(lines)


_WORD = re.compile(r"[A-Za-z0-9_]{3,}")
_STOP_WORDS = {
    "the", "and", "for", "are", "but", "not", "you", "your", "with", "this", "that", "what", "does", "how",
    "why", "can", "from", "have", "has", "was", "were", "will", "would", "should", "could", "about", "into",
    "there", "their", "them", "then", "than", "which", "who", "when", "where", "file", "files", "tell", "please",
    "explain", "show", "make", "find", "mean", "means",
}


def _chunks(text: str, size: int) -> list[str]:
    """Split text into pieces of about ``size`` characters, preferring line breaks."""
    pieces: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        while len(line) > size:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:size])
            line = line[size:]
        if len(current) + len(line) > size and current:
            pieces.append(current)
            current = ""
        current += line
    if current:
        pieces.append(current)
    return pieces


def relevant_excerpt(text: str, query: str, max_chars: int, *, chunk_chars: int = 240) -> tuple[str, bool]:
    """Keep the parts of ``text`` that share the most words with ``query``, in their original order.

    Returns (excerpt, whether anything was left out). Without useful query
    words the start of the text is kept.
    """
    if max_chars < 1:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    words = {w.lower() for w in _WORD.findall(query or "")} - _STOP_WORDS
    pieces = _chunks(text, max(16, min(chunk_chars, max_chars // 3)))
    scores = []
    for index, piece in enumerate(pieces):
        found = {w.lower() for w in _WORD.findall(piece)}
        scores.append((len(words & found), -index))
    if not words or max(score for score, _ in scores) == 0:
        return text[:max_chars], True
    separator = "\n...\n"
    chosen: list[int] = []
    used = 0
    for score, negative_index in sorted(scores, reverse=True):
        if score == 0:
            break
        index = -negative_index
        cost = len(pieces[index]) + (len(separator) if chosen else 0)
        if used + cost > max_chars:
            continue
        chosen.append(index)
        used += cost
    if not chosen:
        best = -max(scores)[1]
        return pieces[best][:max_chars], True
    chosen.sort()
    parts = [pieces[chosen[0]]]
    for previous, index in zip(chosen, chosen[1:]):
        parts.append(separator if index != previous + 1 else "")
        parts.append(pieces[index])
    excerpt = "".join(parts)
    if chosen[0] != 0:
        excerpt = "...\n" + excerpt if used + 4 <= max_chars else excerpt
    return excerpt, True


def safe_display_name(name: str) -> str:
    """Keep only the base name, drop characters that could break the file tag."""
    base = re.split(r"[\\/]", str(name or ""))[-1]
    cleaned = "".join(ch for ch in base if ch.isprintable() and ch not in '<>"')
    return cleaned.strip()[:120] or "file"


def image_format(data: bytes) -> str | None:
    for signature, kind in IMAGE_SIGNATURES:
        if data.startswith(signature):
            return kind
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _decode_text(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    if b"\x00" in data[:8192]:
        raise FileInputError("file looks like binary data, not text")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Many older text files are Windows-1252. Accept them only when they
        # contain almost no control characters, so binaries are still refused.
        text = data.decode("cp1252", errors="replace")
        controls = sum(1 for ch in text[:8192] if ord(ch) < 32 and ch not in "\t\r\n\f")
        if controls > len(text[:8192]) // 100:
            raise FileInputError("file is not readable text") from exc
        return text


def read_file_bytes(name: str, data: bytes, *, max_chars: int = DEFAULT_MAX_CHARS) -> FileAttachment:
    """Recognise a file by its contents and return readable text (or an image marker)."""
    if not isinstance(data, (bytes, bytearray)):
        raise FileInputError("file data must be bytes")
    data = bytes(data)
    if len(data) > MAX_FILE_BYTES:
        raise FileInputError(f"file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MiB")
    if max_chars < 1:
        raise FileInputError("max_chars must be positive")
    display = safe_display_name(name)

    picture = image_format(data)
    if picture:
        return FileAttachment(display, "image", language=picture, data=data)

    if data.startswith(b"%PDF-"):
        text, note = extract_pdf_text(data)
        return _limited(FileAttachment(display, "pdf", text=text, note=note), max_chars)

    text = _decode_text(data).replace("\r\n", "\n")
    suffix = Path(display).suffix.lower()
    language = CODE_LANGUAGES.get(suffix, "")
    kind = "code" if language else "text"
    return _limited(FileAttachment(display, kind, text=text, language=language), max_chars)


def read_file_path(path: str | Path, *, max_chars: int = DEFAULT_MAX_CHARS) -> FileAttachment:
    source = Path(path)
    size = source.stat().st_size
    if size > MAX_FILE_BYTES:
        raise FileInputError(f"{source.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MiB")
    return read_file_bytes(source.name, source.read_bytes(), max_chars=max_chars)


def decode_data_url(value: str) -> tuple[str, bytes]:
    """Decode ``data:<mime>;base64,<data>`` (or bare base64) into (mime, bytes)."""
    if not isinstance(value, str) or not value:
        raise FileInputError("file data must be a non-empty string")
    mime = ""
    payload = value
    if value.startswith("data:"):
        header, sep, payload = value.partition(",")
        if not sep or ";base64" not in header:
            raise FileInputError("only base64 data URLs are supported")
        mime = header[5:].split(";", 1)[0]
    if len(payload) > (MAX_FILE_BYTES * 4) // 3 + 8:
        raise FileInputError("file is too large")
    try:
        return mime, base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FileInputError("file data is not valid base64") from exc


def _limited(attachment: FileAttachment, max_chars: int) -> FileAttachment:
    if len(attachment.text) <= max_chars:
        return attachment
    return FileAttachment(
        attachment.name, attachment.kind, attachment.text[:max_chars], attachment.language,
        True, attachment.note, attachment.data,
    )


# --------------------------------------------------------------------------
# Small built-in PDF reader
#
# Handles what common writers (Word, LibreOffice, browsers' "Save as PDF",
# LaTeX) produce: page tree, Flate-compressed streams, object streams, and
# ToUnicode maps for embedded fonts. It does not do OCR, so scanned pages
# come back empty with a note saying so.
# --------------------------------------------------------------------------

_WHITESPACE = b" \t\r\n\f\x00"
_DELIMITERS = b"()<>[]{}/%"
_OBJ_HEADER = re.compile(rb"(\d+)\s+(\d+)\s+obj\b")
_STREAM_KEYWORD = re.compile(rb"stream\r?\n")
_MAX_PAGES = 2000


@dataclass(frozen=True)
class _Ref:
    number: int


@dataclass(frozen=True)
class _Name:
    value: str


def _tokens(content: bytes, index: int = 0):
    """Yield (kind, value, next_index) tokens from PDF syntax."""
    length = len(content)
    while index < length:
        byte = content[index]
        if byte in _WHITESPACE:
            index += 1
        elif byte == 0x25:  # % comment
            newline = content.find(b"\n", index)
            index = length if newline < 0 else newline + 1
        elif byte == 0x28:
            value, index = _parse_literal(content, index + 1)
            yield "string", value, index
        elif content.startswith(b"<<", index):
            index += 2
            yield "dict_open", None, index
        elif content.startswith(b">>", index):
            index += 2
            yield "dict_close", None, index
        elif byte == 0x3C:
            end = content.find(b">", index)
            end = length if end < 0 else end
            digits = re.sub(rb"[^0-9A-Fa-f]", b"", content[index + 1:end])
            if len(digits) % 2:
                digits += b"0"
            index = end + 1
            yield "hexstring", binascii.unhexlify(digits), index
        elif byte in (0x5B, 0x5D):
            index += 1
            yield ("array_open" if byte == 0x5B else "array_close"), None, index
        elif byte in (0x7B, 0x7D):
            index += 1
        elif byte == 0x2F:
            end = index + 1
            while end < length and content[end] not in _WHITESPACE and content[end] not in _DELIMITERS:
                end += 1
            raw = content[index + 1:end]
            name = re.sub(rb"#([0-9A-Fa-f]{2})", lambda m: bytes([int(m.group(1), 16)]), raw)
            index = end
            yield "name", name.decode("latin-1"), index
        else:
            end = index
            while end < length and content[end] not in _WHITESPACE and content[end] not in _DELIMITERS:
                end += 1
            if end == index:
                index += 1
                continue
            word = content[index:end]
            index = end
            try:
                yield "number", float(word), index
            except ValueError:
                yield "op", word.decode("latin-1"), index


def _parse_literal(content: bytes, index: int) -> tuple[bytes, int]:
    """Parse a ``( ... )`` string starting after the opening parenthesis."""
    out = bytearray()
    depth = 1
    length = len(content)
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12,
               ord("("): 40, ord(")"): 41, ord("\\"): 92}
    while index < length:
        byte = content[index]
        if byte == 0x5C and index + 1 < length:
            nxt = content[index + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                index += 2
            elif 0x30 <= nxt <= 0x37:
                count = 1
                while count < 3 and index + 1 + count < length and 0x30 <= content[index + 1 + count] <= 0x37:
                    count += 1
                out.append(int(content[index + 1:index + 1 + count], 8) & 0xFF)
                index += 1 + count
            elif nxt in (10, 13):
                index += 2
                if nxt == 13 and index < length and content[index] == 10:
                    index += 1
            else:
                out.append(nxt)
                index += 2
            continue
        if byte == 0x28:
            depth += 1
        elif byte == 0x29:
            depth -= 1
            if depth == 0:
                return bytes(out), index + 1
        out.append(byte)
        index += 1
    return bytes(out), index


def _parse_value(content: bytes, index: int = 0):
    """Parse one PDF object (dict, array, ref, name, number, string). Returns (value, next_index)."""
    stack: list = []

    def add(value):
        if stack:
            stack[-1].append(value)
            return False
        return True

    tokens = _tokens(content, index)
    for kind, value, index in tokens:
        if kind == "op" and value == "R" and stack and len(stack[-1]) >= 2 \
                and isinstance(stack[-1][-1], float) and isinstance(stack[-1][-2], float):
            stack[-1].pop()  # generation number, not needed
            number = stack[-1].pop()
            if add(_Ref(int(number))):
                return _Ref(int(number)), index
            continue
        if kind in ("dict_open", "array_open"):
            stack.append([])
            stack[-1].append(kind)
            continue
        if kind in ("dict_close", "array_close"):
            if not stack:
                return None, index
            items = stack.pop()
            opened = items.pop(0)
            if opened == "dict_open":
                built: dict = {}
                key = None
                for item in items:
                    if key is None:
                        key = item.value if isinstance(item, _Name) else None
                    else:
                        built[key] = item
                        key = None
                value = built
            else:
                value = items
            if add(value):
                return value, index
            continue
        if kind == "name":
            value = _Name(value)
        elif kind in ("string", "hexstring"):
            value = bytes(value)
        elif kind == "op":
            value = {"true": True, "false": False, "null": None}.get(value, value)
        if not stack:
            # A bare number may be the start of "n g R"; look ahead once.
            if kind == "number":
                rest = list(_peek(content, index, 2))
                if len(rest) == 2 and rest[0][0] == "number" and rest[1][:2] == ("op", "R"):
                    return _Ref(int(value)), rest[1][2]
            return value, index
        stack[-1].append(value)
    return None, index


def _peek(content: bytes, index: int, count: int):
    for position, token in enumerate(_tokens(content, index)):
        if position >= count:
            return
        yield token


class _PdfDocument:
    def __init__(self, data: bytes, inflate_budget: int) -> None:
        self.data = data
        self.budget = inflate_budget
        self.objects: dict[int, tuple[object, bytes | None]] = {}
        self.unsupported_streams = 0
        self._read_objects()

    def _read_objects(self) -> None:
        data = self.data
        for match in _OBJ_HEADER.finditer(data):
            number = int(match.group(1))
            value, after = _parse_value(data, match.end())
            stream = None
            if isinstance(value, dict):
                keyword = _STREAM_KEYWORD.match(data, _skip_space(data, after))
                if keyword:
                    start = keyword.end()
                    length = value.get("Length")
                    end = -1
                    if isinstance(length, float) and start + int(length) <= len(data):
                        candidate = start + int(length)
                        if data.startswith(b"endstream", _skip_space(data, candidate)):
                            end = candidate
                    if end < 0:
                        end = data.find(b"endstream", start)
                        end = len(data) if end < 0 else end
                    stream = data[start:end]
            self.objects[number] = (value, stream)
        for _number, (value, stream) in list(self.objects.items()):
            if isinstance(value, dict) and _name(value.get("Type")) == "ObjStm" and stream is not None:
                self._expand_object_stream(value, stream)

    def _expand_object_stream(self, header: dict, stream: bytes) -> None:
        content = self.decode_stream(header, stream)
        if content is None:
            return
        count = int(header.get("N") or 0)
        first = int(header.get("First") or 0)
        numbers = []
        for kind, value, _ in _tokens(content[:first]):
            if kind == "number":
                numbers.append(int(value))
        for position in range(0, min(len(numbers), count * 2) - 1, 2):
            number, offset = numbers[position], numbers[position + 1]
            if number in self.objects and self.objects[number][0] is not None:
                continue
            value, _ = _parse_value(content, first + offset)
            self.objects[number] = (value, None)

    def resolve(self, value, depth: int = 0):
        while isinstance(value, _Ref) and depth < 32:
            value = self.objects.get(value.number, (None, None))[0]
            depth += 1
        return value

    def stream_of(self, ref) -> bytes | None:
        if not isinstance(ref, _Ref) or ref.number not in self.objects:
            return None
        header, raw = self.objects[ref.number]
        if raw is None or not isinstance(header, dict):
            return None
        return self.decode_stream(header, raw)

    def decode_stream(self, header: dict, raw: bytes) -> bytes | None:
        filters = self.resolve(header.get("Filter"))
        names = [_name(item) for item in (filters if isinstance(filters, list) else [filters] if filters else [])]
        data = raw
        for name in names:
            if name in ("FlateDecode", "Fl"):
                params = self.resolve(header.get("DecodeParms"))
                if isinstance(params, list):
                    params = params[0] if params else None
                if isinstance(params, dict) and float(params.get("Predictor") or 1) > 1:
                    self.unsupported_streams += 1
                    return None
                if self.budget <= 0:
                    return None
                try:
                    data = zlib.decompressobj().decompress(data, self.budget)
                except zlib.error:
                    return None
                self.budget -= len(data)
            elif name in ("ASCII85Decode", "A85"):
                body = data.strip()
                if body.startswith(b"<~"):
                    body = body[2:]
                body = body.split(b"~>", 1)[0]
                try:
                    data = base64.a85decode(re.sub(rb"\s", b"", body))
                except ValueError:
                    return None
            elif name in ("ASCIIHexDecode", "AHx"):
                digits = re.sub(rb"[^0-9A-Fa-f]", b"", data.split(b">", 1)[0])
                data = binascii.unhexlify(digits + (b"0" if len(digits) % 2 else b""))
            else:
                self.unsupported_streams += 1
                return None
        return data

    def pages(self) -> list[dict]:
        catalog = None
        for value, _ in self.objects.values():
            if isinstance(value, dict) and _name(value.get("Type")) == "Catalog":
                catalog = value
                break
        found: list[dict] = []
        seen: set[int] = set()

        def walk(node_ref, inherited: dict, depth: int) -> None:
            if depth > 64 or len(found) >= _MAX_PAGES:
                return
            if isinstance(node_ref, _Ref):
                if node_ref.number in seen:
                    return
                seen.add(node_ref.number)
            node = self.resolve(node_ref)
            if not isinstance(node, dict):
                return
            resources = node.get("Resources", inherited.get("Resources"))
            kind = _name(node.get("Type"))
            kids = self.resolve(node.get("Kids"))
            if kind == "Pages" or (kind is None and isinstance(kids, list)):
                for kid in kids or []:
                    walk(kid, {"Resources": resources}, depth + 1)
            else:
                page = dict(node)
                page["Resources"] = resources
                found.append(page)

        if catalog is not None:
            walk(catalog.get("Pages"), {}, 0)
        if not found:
            found = [value for value, _ in self.objects.values()
                     if isinstance(value, dict) and _name(value.get("Type")) == "Page"]
        return found


def _skip_space(data: bytes, index: int) -> int:
    while index < len(data) and data[index] in _WHITESPACE:
        index += 1
    return index


def _name(value) -> str | None:
    return value.value if isinstance(value, _Name) else None


class _FontDecoder:
    """Turn the bytes of a shown string into text for one font."""

    def __init__(self, cmap: dict[bytes, str] | None, code_width: int) -> None:
        self.cmap = cmap or {}
        self.code_width = code_width

    def decode(self, raw: bytes) -> str | None:
        if self.cmap:
            out = []
            step = self.code_width
            for position in range(0, len(raw) - step + 1, step):
                code = raw[position:position + step]
                out.append(self.cmap.get(code, ""))
            return "".join(out)
        if raw.startswith(b"\xfe\xff"):
            return raw[2:].decode("utf-16-be", errors="replace")
        if self.code_width == 2:
            return None  # composite font without a ToUnicode map: glyph ids only
        return raw.decode("cp1252", errors="replace")


def _parse_cmap(data: bytes) -> tuple[dict[bytes, str], int]:
    mapping: dict[bytes, str] = {}
    widths = {len(lo) for lo, _ in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>",
                                                    _sections(data, b"begincodespacerange", b"endcodespacerange"))}
    code_width = max(1, (max(widths) // 2) if widths else 1)

    def utf16(hexdigits: bytes) -> str:
        raw = binascii.unhexlify(hexdigits + (b"0" if len(hexdigits) % 2 else b""))
        return raw.decode("utf-16-be", errors="replace")

    def code(hexdigits: bytes) -> bytes:
        return binascii.unhexlify(hexdigits.rjust(code_width * 2, b"0"))

    for section in re.findall(rb"beginbfchar(.*?)endbfchar", data, re.S):
        for src, dst in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]*)>", section):
            mapping[code(src)] = utf16(dst)
    for section in re.findall(rb"beginbfrange(.*?)endbfrange", data, re.S):
        for lo, hi, rest in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(<[0-9A-Fa-f]*>|\[[^\]]*\])", section):
            start, end = int(lo, 16), int(hi, 16)
            if end < start or end - start > 65535:
                continue
            if rest.startswith(b"["):
                targets = re.findall(rb"<([0-9A-Fa-f]*)>", rest)
                for offset, target in enumerate(targets[: end - start + 1]):
                    mapping[(start + offset).to_bytes(code_width, "big")] = utf16(target)
            else:
                base = binascii.unhexlify(rest[1:-1] or b"0000")
                prefix, last = base[:-1], base[-1] if base else 0
                for offset in range(end - start + 1):
                    value = prefix + bytes([(last + offset) & 0xFF])
                    mapping[(start + offset).to_bytes(code_width, "big")] = value.decode("utf-16-be", errors="replace")
    return mapping, code_width


def _sections(data: bytes, begin: bytes, end: bytes) -> bytes:
    return b"".join(re.findall(re.escape(begin) + rb"(.*?)" + re.escape(end), data, re.S))


def _font_decoders(document: _PdfDocument, resources) -> dict[str, _FontDecoder]:
    decoders: dict[str, _FontDecoder] = {}
    resources = document.resolve(resources)
    fonts = document.resolve(resources.get("Font")) if isinstance(resources, dict) else None
    if not isinstance(fonts, dict):
        return decoders
    for name, ref in fonts.items():
        font = document.resolve(ref)
        if not isinstance(font, dict):
            continue
        composite = _name(font.get("Subtype")) == "Type0"
        cmap, width = None, 2 if composite else 1
        to_unicode = document.stream_of(font.get("ToUnicode"))
        if to_unicode:
            cmap, width = _parse_cmap(to_unicode)
            if composite:
                width = max(width, 2)
        decoders[name] = _FontDecoder(cmap, width)
    return decoders


def _text_from_content(content: bytes, fonts: dict[str, _FontDecoder]) -> tuple[str, int]:
    """Return text shown by a content stream and how many strings were unreadable."""
    pieces: list[str] = []
    operands: list = []
    array: list | None = None
    in_text = False
    skipped = 0
    current = _FontDecoder(None, 1)

    def show(raw: bytes, hexadecimal: bool) -> None:
        nonlocal skipped
        text = current.decode(raw)
        if text is None or (hexadecimal and not current.cmap and not _looks_readable(text)):
            skipped += 1
            return
        pieces.append(text)

    def newline() -> None:
        if pieces and not pieces[-1].endswith("\n"):
            pieces.append("\n")

    for kind, value, _ in _tokens(content):
        if kind == "array_open":
            array = []
            continue
        if kind == "array_close":
            operands.append(array or [])
            array = None
            continue
        if array is not None:
            array.append((kind, value))
            continue
        if kind != "op":
            operands.append((kind, value))
            continue
        op = value
        if op == "BT":
            in_text = True
        elif op == "ET":
            in_text = False
            newline()
        elif op == "Tf":
            names = [item[1] for item in operands if isinstance(item, tuple) and item[0] == "name"]
            if names:
                current = fonts.get(names[-1], _FontDecoder(None, 1))
        elif in_text and op in ("Tj", "'", '"'):
            if op != "Tj":
                newline()
            strings = [item for item in operands if isinstance(item, tuple) and item[0] in ("string", "hexstring")]
            if strings:
                show(strings[-1][1], strings[-1][0] == "hexstring")
        elif in_text and op == "TJ":
            items = operands[-1] if operands and isinstance(operands[-1], list) else []
            for item_kind, item_value in items:
                if item_kind in ("string", "hexstring"):
                    show(item_value, item_kind == "hexstring")
                elif item_kind == "number" and item_value < -200 and pieces and not pieces[-1].endswith(" "):
                    pieces.append(" ")
        elif in_text and op == "T*":
            newline()
        elif in_text and op in ("Td", "TD"):
            numbers = [item[1] for item in operands if isinstance(item, tuple) and item[0] == "number"]
            if len(numbers) >= 2 and abs(numbers[-1]) > 0.01:
                newline()
            elif pieces and not pieces[-1].endswith((" ", "\n")):
                pieces.append(" ")
        elif in_text and op == "Tm":
            newline()
        operands = []
    return "".join(pieces), skipped


def _looks_readable(text: str) -> bool:
    if not text:
        return True
    bad = sum(1 for ch in text if (ord(ch) < 32 and ch not in "\t\n") or 0x7F <= ord(ch) < 0xA0)
    return bad * 5 <= len(text)


def extract_pdf_text(data: bytes) -> tuple[str, str]:
    """Extract readable text from a PDF. Returns (text, note about gaps)."""
    if not data.startswith(b"%PDF-"):
        raise FileInputError("not a PDF file")
    if re.search(rb"/Encrypt\s", data):
        raise FileInputError("this PDF is password-protected or encrypted")
    document = _PdfDocument(data, MAX_PDF_INFLATED_BYTES)
    parts: list[str] = []
    skipped = 0
    for page in document.pages():
        fonts = _font_decoders(document, page.get("Resources"))
        contents = page.get("Contents")
        refs = document.resolve(contents) if not isinstance(contents, _Ref) else contents
        refs = refs if isinstance(refs, list) else [refs]
        streams = [document.stream_of(ref) for ref in refs]
        content = b"\n".join(stream for stream in streams if stream)
        if b"BT" not in content:
            continue
        text, missed = _text_from_content(content, fonts)
        skipped += missed
        if text.strip():
            parts.append(text.strip("\n"))
    text = "\n\n".join(parts)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    notes = []
    if not text:
        notes.append("no readable text found; the PDF may be scanned pictures of pages")
    if skipped:
        notes.append(f"{skipped} piece(s) of text use an embedded font Stratagem can't decode yet")
    if document.unsupported_streams and not text:
        notes.append(f"{document.unsupported_streams} part(s) use a compression Stratagem doesn't read yet")
    return text, "; ".join(notes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the text Stratagem would read from a file.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    args = parser.parse_args()
    for path in args.paths:
        try:
            attachment = read_file_path(path, max_chars=args.max_chars)
        except (OSError, FileInputError) as exc:
            print(f"{path}: {exc}")
            continue
        if attachment.kind == "image":
            print(f"{path}: {attachment.language} image ({len(attachment.data)} bytes), needs the vision encoder")
        else:
            print(attachment.as_prompt_text())


if __name__ == "__main__":
    main()
