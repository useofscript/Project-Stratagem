import base64
import zlib

import pytest

from stratagem_model.file_input import (
    FileInputError,
    decode_data_url,
    extract_pdf_text,
    read_file_bytes,
    read_file_path,
    safe_display_name,
)
from stratagem_model.serve import encode_chat_prompt, message_text
from stratagem_model.tokenizer import ByteTokenizer


def make_pdf(content: bytes, *, compress: bool = True) -> bytes:
    """Build a small but structurally valid one-page PDF around a content stream."""
    body = zlib.compress(content) if compress else content
    filter_entry = b" /Filter /FlateDecode" if compress else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(body)).encode() + filter_entry + b" >>\nstream\n" + body + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def build_pdf(objects: list[bytes]) -> bytes:
    out = bytearray(b"%PDF-1.5\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    out += b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
    return bytes(out)


def stream_obj(body: bytes, extra: bytes = b"") -> bytes:
    packed = zlib.compress(body)
    return b"<< /Length " + str(len(packed)).encode() + b" /Filter /FlateDecode" + extra + b" >>\nstream\n" + packed + b"\nendstream"


CMAP = b"""/CIDInit /ProcSet findresource begin 12 dict begin begincmap
1 begincodespacerange <0000> <FFFF> endcodespacerange
2 beginbfchar <0003> <0020> <0010> <00E9> endbfchar
1 beginbfrange <0024> <0026> <0041> endbfrange
1 beginbfrange <0030> <0031> [<0048> <0069>] endbfrange
endcmap end end"""


def test_embedded_font_with_tounicode_map_inside_an_object_stream():
    # Object 5 (the font) lives inside object stream 7, as modern writers do.
    font = b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Body /ToUnicode 6 0 R >>"
    header = b"5 0 "
    objstm = b"<< /Type /ObjStm /N 1 /First " + str(len(header)).encode() + b" /Length 0 /Filter /FlateDecode >>"
    packed = zlib.compress(header + font)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 8 0 R] /Count 2 /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>",
        stream_obj(b"BT /F1 12 Tf <0030003100030024002500260010> Tj ET"),
        b"null",
        stream_obj(CMAP),
        objstm.replace(b"/Length 0", b"/Length " + str(len(packed)).encode()) + b"\nstream\n" + packed + b"\nendstream",
        b"<< /Type /Page /Parent 2 0 R /Contents [9 0 R] >>",
        b"<< /Length 30 /Filter [/ASCII85Decode] >>\nstream\n" + base64.a85encode(b"BT (Page two) Tj ET") + b"~>\nendstream",
    ]
    text, note = extract_pdf_text(build_pdf(objects))
    assert text == "Hi ABC\u00e9\n\nPage two"
    assert note == ""


CONTENT = (
    b"BT /F1 12 Tf 72 720 Td (Stratagem reads PDFs.) Tj 0 -14 Td "
    b"[(Second) -300 (line \\(with brackets\\))] TJ T* (Third line) Tj ET"
)


def test_compressed_pdf_text_is_extracted_in_reading_order():
    text, note = extract_pdf_text(make_pdf(CONTENT))
    assert text.splitlines() == ["Stratagem reads PDFs.", "Second line (with brackets)", "Third line"]
    assert note == ""


def test_uncompressed_pdf_and_octal_and_utf16_strings():
    content = b"BT (Caf\\351) Tj T* <FEFF00480069> Tj ET"
    text, _ = extract_pdf_text(make_pdf(content, compress=False))
    assert text.splitlines() == ["Caf\u00e9", "Hi"]


def test_pdf_with_only_glyph_ids_reports_what_it_could_not_read():
    text, note = extract_pdf_text(make_pdf(b"BT <0003001200150019> Tj ET"))
    assert text == ""
    assert "embedded font" in note and "no readable text" in note


def test_encrypted_pdf_is_refused():
    with pytest.raises(FileInputError, match="encrypted"):
        extract_pdf_text(make_pdf(CONTENT) + b"\ntrailer << /Encrypt 9 0 R >>")


def test_compressed_bomb_is_bounded(monkeypatch):
    import stratagem_model.file_input as module

    monkeypatch.setattr(module, "MAX_PDF_INFLATED_BYTES", 1000)
    text, _ = extract_pdf_text(make_pdf(b"BT (" + b"A" * 100_000 + b") Tj ET"))
    assert len(text) <= 1000


def test_text_and_code_files_are_tagged():
    code = read_file_bytes("tools/sword.luau", b"local Damage = 10\r\nreturn Damage\n")
    assert code.kind == "code" and code.language == "luau"
    rendered = code.as_prompt_text()
    assert rendered.startswith('<file name="sword.luau" type="code:luau">')
    assert "local Damage = 10\nreturn Damage" in rendered and rendered.endswith("</file>")

    note = read_file_bytes("notes.txt", "\ufeffhello".encode("utf-8"))
    assert note.kind == "text" and note.text == "hello"
    assert read_file_bytes("wide.txt", "hi there".encode("utf-16")).text == "hi there"


def test_long_files_are_cut_and_marked():
    attachment = read_file_bytes("big.txt", b"x" * 50, max_chars=10)
    assert attachment.truncated and len(attachment.text) == 10
    assert "[file cut short here]" in attachment.as_prompt_text()


def test_images_are_recognised_but_not_read_as_text():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20
    attachment = read_file_bytes("cat.png", png)
    assert attachment.kind == "image" and attachment.language == "png" and attachment.data == png
    with pytest.raises(FileInputError):
        attachment.as_prompt_text()
    assert read_file_bytes("x.webp", b"RIFF\x00\x00\x00\x00WEBPVP8 ").language == "webp"


def test_binary_files_are_refused():
    with pytest.raises(FileInputError, match="binary"):
        read_file_bytes("program.exe", b"MZ\x00\x00\x03\x00\x00\x00")


def test_display_names_cannot_break_the_file_tag():
    assert safe_display_name('C:\\Users\\me\\evil"><x>.txt') == "evilx.txt"
    assert safe_display_name("") == "file"
    assert safe_display_name("a\nb.py") == "ab.py"


def test_data_urls_and_paths(tmp_path):
    mime, data = decode_data_url("data:text/plain;base64," + base64.b64encode(b"hey").decode())
    assert (mime, data) == ("text/plain", b"hey")
    with pytest.raises(FileInputError):
        decode_data_url("data:text/plain,hey")
    with pytest.raises(FileInputError):
        decode_data_url("not base64!!")
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_pdf(CONTENT))
    attachment = read_file_path(path)
    assert attachment.kind == "pdf" and "Stratagem reads PDFs." in attachment.text


def _file_part(name: str, data: bytes) -> dict:
    return {"type": "file", "file": {"filename": name,
                                     "file_data": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}}


def test_chat_messages_accept_file_parts():
    text, files = message_text([{"type": "text", "text": "What does this say?"}, _file_part("a.pdf", make_pdf(CONTENT))])
    assert files == 1
    assert text.startswith("What does this say?\n<file name=\"a.pdf\" type=\"pdf\">")
    tokenizer = ByteTokenizer()
    ids = encode_chat_prompt([{"role": "user", "content": [_file_part("x.py", b"print(1)"),
                                                           {"type": "text", "text": "Explain"}]}], tokenizer)
    decoded = tokenizer.decode(ids)
    assert '<file name="x.py" type="code:python">\nprint(1)\n</file>\nExplain' in decoded


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    _file_part("cat.png", b"\x89PNG\r\n\x1a\n0000"),
])
def test_images_are_refused_until_vision_is_trained(part):
    with pytest.raises(ValueError, match="can't see images yet"):
        message_text([part])


def test_bad_parts_are_refused():
    for content in ([], [{"type": "audio"}], [{"type": "text", "text": 5}], [_file_part("b.bin", b"\x00\x01\x02")]):
        with pytest.raises(ValueError):
            message_text(content)


def test_relevant_excerpt_keeps_the_matching_parts_in_order():
    from stratagem_model.file_input import relevant_excerpt

    lines = [f"filler line {n} about nothing in particular" for n in range(200)]
    lines[120] = "local function DealDamage(target, amount) target.Health -= amount end"
    lines[40] = "-- DealDamage is called when the sword touches a player"
    text = "\n".join(lines)
    excerpt, cut = relevant_excerpt(text, "What does DealDamage do to the target?", 300)
    assert cut and len(excerpt) <= 300
    assert "DealDamage(target, amount)" in excerpt and "sword touches" in excerpt
    assert excerpt.index("sword touches") < excerpt.index("DealDamage(target")
    head, cut_head = relevant_excerpt(text, "", 50)
    assert cut_head and head == text[:50]
    assert relevant_excerpt("short", "anything", 50) == ("short", False)


def test_long_files_are_cut_to_fit_the_context_around_the_question():
    from stratagem_model.serve import fit_files

    lines = [f"Chapter text {n}, the weather was mild and nothing happened." for n in range(400)]
    lines[300] = "The secret door opens when you pull the third candle."
    data = "\n".join(lines).encode()
    messages = [{"role": "user", "content": [_file_part("story.txt", data),
                                             {"type": "text", "text": "How does the secret door open?"}]}]
    tokenizer = ByteTokenizer()
    ids = fit_files(lambda chars, query: encode_chat_prompt(messages, tokenizer, file_chars=chars, query=query),
                    messages, 512)
    text = tokenizer.decode(ids)
    assert len(ids) <= 512
    assert "third candle" in text and text.rstrip().endswith("How does the secret door open?\n<assistant>")
    assert "best match the question" in text
    short = [{"role": "user", "content": [_file_part("a.txt", b"tiny"), {"type": "text", "text": "hi"}]}]
    assert fit_files(lambda c, q: encode_chat_prompt(short, tokenizer, file_chars=c, query=q), short, 512) == \
        encode_chat_prompt(short, tokenizer)
