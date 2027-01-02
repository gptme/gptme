"""The terminal shows the start and end of an attached file, the model gets it all."""

import shutil

import pytest

from gptme.message import Message, format_msgs, print_msg
from gptme.tools import clear_tools, init_tools
from gptme.util import context, documents
from gptme.util.context import include_paths


@pytest.fixture(autouse=True)
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_FRESH", raising=False)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    return tmp_path


@pytest.fixture
def long_pdf(ws, monkeypatch):
    """A PDF with more text than a message may hold."""
    text = "\n".join(f"line {i} of the guide" for i in range(20_000))
    doc = documents.DocumentText(text, "142 pages")
    monkeypatch.setattr(documents, "document_to_text", lambda path, **kwargs: doc)
    monkeypatch.setattr(context, "_scan_images", lambda path: [])
    (ws / "guide.pdf").write_bytes(b"%PDF-1.4")
    clear_tools()
    yield
    clear_tools()


def _lines(n: int, name: str = "line") -> str:
    return "\n".join(f"{name} {i}." for i in range(n))


def test_a_long_file_is_short_on_screen_and_whole_for_the_model(ws, capsys):
    (ws / "a.log").write_text(_lines(500, "alpha"))
    (ws / "b.log").write_text(_lines(300, "beta"))
    msg = include_paths(Message("user", "compare `@a.log` and `@b.log`"))

    assert "alpha 250." in msg.content
    assert "beta 150." in msg.content
    print_msg(msg)
    out = capsys.readouterr().out
    assert "compare `@a.log` and `@b.log`" in out
    for shown in ("alpha 0.", "alpha 499.", "beta 0.", "beta 299."):
        assert shown in out
    assert "alpha 250." not in out
    assert "beta 150." not in out
    assert out.count("lines not shown here]") == 2
    assert len(out.splitlines()) < 60


def test_a_short_file_is_shown_whole(ws):
    (ws / "a.py").write_text(_lines(30))
    msg = include_paths(Message("user", "review `@a.py`"))
    assert msg.terminal_display_content is None
    assert "line 29." in format_msgs([msg])[0]


def test_a_file_beside_piped_input_is_on_screen_too(ws):
    (ws / "a.py").write_text("the attached file")
    piped = Message(
        "user", "why? `@a.py`\n\nall of the log", terminal_display_content="why? log"
    )
    msg = include_paths(piped)
    assert msg.content.startswith("why? `@a.py`\n\nall of the log")
    shown = msg.terminal_display_content or ""
    assert shown.startswith("why? log")
    assert "the attached file" in shown


def test_files_left_out_are_named_on_screen(ws, monkeypatch):
    monkeypatch.setattr(context, "INCLUDE_PATHS_MAX_CONTENT", 3000)
    (ws / "a.log").write_text(_lines(200))
    (ws / "b.log").write_text(_lines(300))
    msg = include_paths(Message("user", "compare `@a.log` and `@b.log`"))
    shown = msg.terminal_display_content or ""
    assert "lines not shown here]" in shown
    assert "over its size limit: b.log" in shown


def test_every_file_left_out_is_named_on_screen(ws, monkeypatch):
    monkeypatch.setattr(context, "INCLUDE_PATHS_MAX_CONTENT", 10)
    names = [f"invoice-from-a-long-supplier-name-{i:02}.log" for i in range(20)]
    for name in names:
        (ws / name).write_text(_lines(30))
    msg = include_paths(Message("user", " ".join(f"@{name}" for name in names)))
    _, note = msg.content.split("over its size limit: ")
    _, shown = format_msgs([msg])[0].split("over its size limit: ")
    assert all(name in note and name in shown for name in names)


def test_the_model_learns_how_to_reach_the_rest_of_a_long_document(long_pdf):
    init_tools(["convert"])
    msg = include_paths(Message("user", "what about jury duty? @guide.pdf"))
    assert "[Content truncated from " in msg.content
    assert "call the `convert` tool with a temporary `.txt` file" in msg.content


def test_a_tool_that_is_not_there_is_not_named(long_pdf):
    init_tools(["shell"])
    msg = include_paths(Message("user", "what about jury duty? @guide.pdf"))
    assert "[Content truncated from " in msg.content
    assert "`convert`" not in msg.content


@pytest.mark.parametrize("pdftotext", ["/usr/bin/pdftotext", None])
def test_a_pdf_over_the_page_limit_names_convert_only_if_it_reads_on(
    ws, monkeypatch, pdftotext
):
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=72, height=72)
    writer.write(ws / "guide.pdf")
    monkeypatch.setattr(documents, "MAX_PAGES", 2)
    # Only for pdftotext: pypdf looks up a program of its own this way.
    which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd, *a, **k: pdftotext if cmd == "pdftotext" else which(cmd, *a, **k),
    )
    clear_tools()
    init_tools(["convert"])
    try:
        block = context.document_as_codeblock(ws / "guide.pdf")
    finally:
        clear_tools()
    assert "pages 3-3 not read: the page limit was reached]" in block
    assert ("call the `convert` tool" in block) is (pdftotext is not None)


@pytest.mark.parametrize("pdftotext", ["/usr/bin/pdftotext", None])
def test_a_pdf_over_both_limits_says_how_far_convert_gets(ws, monkeypatch, pdftotext):
    """Without pdftotext, convert has more than is shown, but not the last pages."""
    stopped = "[... pages 3-3 not read: the page limit was reached]"
    text = "\n".join(f"line {i} of the guide" for i in range(20_000))
    doc = documents.DocumentText(f"{text}\n\n{stopped}", "3 pages", truncated=True)
    monkeypatch.setattr(documents, "document_to_text", lambda path, **kwargs: doc)
    (ws / "guide.pdf").write_bytes(b"%PDF-1.4")
    which = shutil.which
    monkeypatch.setattr(
        shutil,
        "which",
        lambda cmd, *a, **k: pdftotext if cmd == "pdftotext" else which(cmd, *a, **k),
    )
    clear_tools()
    init_tools(["convert"])
    try:
        block = context.document_as_codeblock(ws / "guide.pdf")
    finally:
        clear_tools()
    assert "[Content truncated from " in block
    assert stopped in block
    assert "call the `convert` tool" in block
    only_read_pages = "For the rest of the pages that were read, call" in block
    assert only_read_pages is (pdftotext is None)


@pytest.mark.parametrize(
    ("name", "stopped", "rest"),
    [
        ("sales.xlsx", "[... stopped after 200000 cells]", "the rest of the text that"),
        ("slides.pptx", "[... text truncated]", "the rest of the text that"),
        # convert reads a Word file without the limits of the reader.
        ("report.docx", "[... text truncated]", "the rest, call"),
    ],
)
def test_a_document_the_reader_cut_says_how_far_convert_gets(
    ws, monkeypatch, name, stopped, rest
):
    text = "\n".join(f"line {i} of the document" for i in range(20_000))
    doc = documents.DocumentText(f"{text}\n{stopped}\n", "1 part", truncated=True)
    monkeypatch.setattr(documents, "document_to_text", lambda path, **kwargs: doc)
    (ws / name).write_bytes(b"PK")
    clear_tools()
    init_tools(["convert"])
    try:
        block = context.document_as_codeblock(ws / name)
    finally:
        clear_tools()
    assert "[Content truncated from " in block
    assert stopped in block
    assert f"For {rest}" in block


@pytest.mark.parametrize("stopped", ["", "\n[... text truncated]\n"])
@pytest.mark.parametrize(
    ("name", "libreoffice", "named"),
    [
        ("report.docx", False, False),
        ("report.odt", True, False),
        # Without LibreOffice our own reader converts it, without that limit.
        ("report.odt", False, True),
    ],
)
def test_a_document_too_large_for_convert_does_not_name_it(
    ws, monkeypatch, name, libreoffice, named, stopped
):
    """convert counts the pictures in a Word file too, and refuses over 16 MB."""
    import zipfile

    from gptme.tools import convert

    text = "\n".join(f"line {i} of the document" for i in range(20_000))
    doc = documents.DocumentText(text + stopped, "1 part", truncated=bool(stopped))
    monkeypatch.setattr(documents, "document_to_text", lambda path, **kwargs: doc)
    monkeypatch.setattr(convert, "MAX_DOCX_EXPANDED_BYTES", 1000)
    monkeypatch.setattr(convert.get_availability(), "libreoffice", libreoffice)
    with zipfile.ZipFile(ws / name, "w") as package:
        package.writestr("media/photo.jpg", bytes(1001))
    clear_tools()
    init_tools(["convert"])
    try:
        block = context.document_as_codeblock(ws / name)
    finally:
        clear_tools()
    assert "[Content truncated from " in block
    assert ("call the `convert` tool" in block) is named


def test_a_spreadsheet_shown_up_to_the_cell_limit_does_not_name_convert(
    ws, monkeypatch
):
    """convert stops at the same cell, so it has nothing to add."""
    doc = documents.DocumentText(
        "| a |\n[... stopped after 200000 cells]\n", "1 sheet", truncated=True
    )
    monkeypatch.setattr(documents, "document_to_text", lambda path, **kwargs: doc)
    (ws / "sales.xlsx").write_bytes(b"PK")
    clear_tools()
    init_tools(["convert"])
    try:
        block = context.document_as_codeblock(ws / "sales.xlsx")
    finally:
        clear_tools()
    assert "`convert`" not in block


def test_a_stored_copy_of_a_long_document_names_convert(ws, monkeypatch):
    """Fresh context shows the saved snapshot, which must carry the same hint."""
    from types import SimpleNamespace

    from gptme.util.file_storage import store_file

    text = "\n".join(f"line {i} of the guide" for i in range(20_000))
    monkeypatch.setattr(
        documents,
        "document_to_text",
        lambda path, **kwargs: documents.DocumentText(text, "142 pages"),
    )
    monkeypatch.setattr(context, "_scan_images", lambda path: [])
    pdf = ws / "guide.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    logdir = ws / "log"
    logdir.mkdir()
    file_hash, stored_name = store_file(logdir, pdf)
    pdf.write_bytes(b"%PDF-1.4 a later version")
    monkeypatch.setattr(
        "gptme.logmanager.LogManager.get_current_log",
        staticmethod(lambda: SimpleNamespace(logdir=logdir)),
    )
    clear_tools()
    init_tools(["convert"])
    try:
        msg = context.embed_attached_file_content(
            Message(
                "user",
                "what about jury duty?",
                files=[pdf],
                file_hashes={str(pdf): file_hash},
            )
        )
    finally:
        clear_tools()
    assert "[Content truncated from " in msg.content
    # Not guide.pdf, which is another document by now.
    stored = logdir / "files" / stored_name
    assert f"call the `convert` tool with `{stored}` as `input_path`" in msg.content


def test_convert_shows_the_start_and_end_of_a_long_document(long_pdf):
    from gptme.tools.convert import _show_document

    init_tools(["convert"])
    msg = _show_document(context._prompt_file_path("guide.pdf"))
    assert "line 2000 of the guide" in msg.content
    assert msg.content.count("temporary `.txt` file as `output_path`") == 1
    shown = msg.terminal_display_content or ""
    assert "line 0 of the guide" in shown
    assert "line 2000 of the guide" not in shown
