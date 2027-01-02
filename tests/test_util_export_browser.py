"""Browser regressions for the shared standalone/server HTML export template."""

from collections.abc import Iterator
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from gptme.logmanager import Log
from gptme.message import Message
from gptme.util.export import _embed_cdn_resources, export_chat_to_html
from gptme.util.uri import URI

if TYPE_CHECKING:
    from playwright.sync_api import Page

playwright = pytest.importorskip("playwright.sync_api")

# Real template dependencies are fetched (or integrity-checked from the CDN cache).
pytestmark = pytest.mark.slow
TEMPLATES = Path(__file__).parents[1] / "gptme/util/export_templates"


@pytest.fixture
def page() -> Iterator["Page"]:
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch()
        try:
            context = browser.new_context(offline=True)
            yield context.new_page()
        finally:
            browser.close()


def test_standalone_attachments_are_explicitly_omitted(
    page: "Page", tmp_path: Path
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    private = source / "private.txt"
    private.write_text("PRIVATE_ATTACHMENT_BYTES")
    image = source / "picture.png"
    image.write_bytes(b"PRIVATE_IMAGE_BYTES")
    large = source / "large.bin"
    with large.open("wb") as stream:
        stream.truncate(128 * 1024 * 1024)
    files: list[Path | URI] = [
        private,
        image,
        large,
        source / "missing.pdf",
        source / '<b>label & "quoted".txt',
        URI("https://example.invalid/remote.png"),
        URI("file:///unavailable/local.txt"),
        source / "elsewhere" / "private.txt",  # only names are shown, so this is a twin
    ]
    output = tmp_path / "export.html"
    log = Log([Message("user", "Visible **text** and `code`", files=files)])
    # Guard actual attachment reads, while allowing template/CDN-cache reads.
    original_open = Path.open

    def guarded_open(path: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        assert not path.is_relative_to(source), f"Attachment read: {path}"
        return original_open(path, *args, **kwargs)

    with patch.object(Path, "open", guarded_open):
        export_chat_to_html("synthetic", log, output)
    assert "PRIVATE_ATTACHMENT_BYTES" not in output.read_text()
    assert "PRIVATE_IMAGE_BYTES" not in output.read_text()
    # Neither the original log nor any attachment is needed to view the export.
    for path in source.iterdir():
        path.unlink()
    source.rmdir()
    errors: list[str] = []
    requests: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console",
        lambda entry: errors.append(entry.text) if "[Vue warn]" in entry.text else None,
    )
    page.on("request", lambda request: requests.append(request.url))
    page.goto(output.as_uri())
    message = page.locator(".chat-msg:visible")
    message.wait_for()
    assert message.locator("strong").inner_text() == "text"
    assert message.locator("code").inner_text() == "code"
    omitted = message.locator(".attachment-omitted")
    assert omitted.count() == len(files)
    labels = [
        "private.txt",
        "picture.png",
        "large.bin",
        "missing.pdf",
        '<b>label & "quoted".txt',
        "remote.png",
        "local.txt",
        "private.txt",
    ]
    for label, text in zip(labels, omitted.all_text_contents(), strict=True):
        assert label in text
        assert "Attachment omitted" in text
    assert message.locator("a, img, b").count() == 0
    assert not errors
    assert not any("/files/" in url or "example.invalid" in url for url in requests)


def test_tags_in_a_message_are_shown_as_text(page: "Page", tmp_path: Path) -> None:
    """Read as HTML, a tag is dropped, and <title> takes all text after it along."""
    plain = [
        "Use List<String> and Map<K, V> here",
        "Put it in a <title> element, then the rest",
        'File "<stdin>", line 1, in <module>',
        "Write to <path> or <your-name>@example.com today",
        "if a<b and c>d then stop",
        "<textarea> opens this line",
        "<div>\nnext line",
        "before <!-- a comment --> after",
        "a <b>tag</b> and <script>alert(1)</script> and <img src=x onerror=alert(1)>",
        "say <details> in a sentence, then the rest",
        "say <think>so</think> in a sentence",
        "I <think>so</think> too",
        "Close it with\n</details>\nat the end",
        "<details open>\n<summary>Log</summary>\n\nbody\n</details>",
    ]
    sections = [
        "<think>\nplan with <path>\n</think>\nthe answer",
        "<think>\nstrip `</think>`\n```\n</think>\n```\nplan with <path></think>\nthe answer",
        "<think>\n~~~\n</think>\n~~~\nplan with <path>\n</think>\nthe answer",
        "<think>\nplan with <path> in ``` fences\n</think>\nthe answer\n```py\nx\n```",
        "<think>\n```\nplan with <path>\n</think>\nthe answer\n```py\nx\n```",
        "<think>\n</details>\nplan with <path>\n</think>\nthe answer",
        "<think>\nstrip ``</think>`` and `` `</think>` ``, plan with <path>\n</think>\nthe answer",
        "<think>\n````md\n```\n</think>\n```\n````\nplan with <path>\n</think>\nthe answer",
        "<thinking>\n<think>\nx\n</think>\n</details>\nplan with <path>\n</thinking>\nthe answer",
        "Sure.\n<thinking>plan with <path></thinking> the answer",
        "<details>\n<summary>Log</summary>\n\n**plan** with <path>\n\n</details>\n\nthe answer",
    ]
    output = tmp_path / "export.html"
    code = [
        "Strip the `<think>x</think>` tags",
        "<think> is the tag. Strip it:\n```py\ns.split('</think>')[-1]\n```",
        '```py\ns.replace("<think>", "</think>")\n```',
    ]
    texts = [*plain, *sections, *code]
    log = Log([Message("user", text) for text in texts])
    export_chat_to_html("synthetic", log, output)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(output.as_uri())
    playwright.expect(page.locator(".chat-msg")).to_have_count(len(texts))
    messages = page.locator(".chat-msg").all()
    shown = [" ".join((m.text_content() or "").split()) for m in messages]
    for text, got in zip(plain, shown[: len(plain)], strict=True):
        assert " ".join(text.split()) in got
    assert messages[plain.index("I <think>so</think> too")].locator("p").count() == 1
    for i in range(len(plain), len(plain) + len(sections)):
        # A code block with a language is a section of its own.
        section = messages[i].locator("details").first
        assert "plan with <path>" in (section.text_content() or "")
        assert "the answer" not in (section.text_content() or "")
        assert "the answer" in shown[i]
        quoted = texts[i].count("</think>`") + texts[i].count("</think>\n```")
        quoted += texts[i].count("</think>\n~~~")
        assert shown[i].count("think") == quoted
    assert "Strip the <think>x</think> tags" in shown[-3]
    assert "<think> is the tag. Strip it:" in shown[-2]
    assert "s.split('</think>')[-1]" in shown[-2]
    assert 's.replace("<think>", "</think>")' in shown[-1]
    assert page.locator(".chat-msg").locator("script, img, b, textarea").count() == 0
    assert not errors


@pytest.mark.parametrize("visible", [True, False])
def test_standalone_page_without_hidden_messages(
    page: "Page", tmp_path: Path, visible: bool
) -> None:
    """No switch for system messages that aren't there, also in an empty chat."""
    messages = [Message("system", "PRIVATE_PROFILE", hide=True)]
    if visible:
        messages.append(Message("user", "Hello"))
    output = tmp_path / "export.html"
    export_chat_to_html("synthetic", Log(messages), output)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(output.as_uri())
    page.locator(".chat-header:visible").wait_for()
    assert page.locator(".chat-msg:visible").count() == int(visible)
    assert page.locator("#show-system-messages").count() == 0
    assert f"Messages: {int(visible)}" in page.locator(".chat-header").inner_text()
    assert "PRIVATE_PROFILE" not in page.content()
    assert not errors


def test_server_template_keeps_attachment_links_and_images(page: "Page") -> None:
    template = _embed_cdn_resources((TEMPLATES / "index.html").read_text())
    template = template.replace(
        '<script type="module" src="/static/main.js"></script>',
        f'<script type="module">{(TEMPLATES / "main.js").read_text()}</script>',
    )
    page.route(
        "http://export.test/",
        lambda route: route.fulfill(body=template, content_type="text/html"),
    )
    page.route("**/api/config", lambda route: route.fulfill(json={}))
    page.route("**/api/v2/commands", lambda route: route.fulfill(json={"commands": []}))
    page.route("**/api/conversations?*", lambda route: route.fulfill(json=[]))
    # Route fulfillment is local, even with an offline browser context.
    page.goto("http://export.test/")
    page.wait_for_function("document.querySelector('#app').__vue__")
    page.evaluate("""() => {
        const app = document.querySelector('#app').__vue__;
        app.selectedConversation = 'synthetic';
        app.branches = {main: []};
        app.chatLog = [{role: 'user', content: 'Server control',
            timestamp: '2026-01-01T00:00:00Z', files: ['notes.txt', 'photo.png']}];
    }""")
    message = page.locator(".chat-msg:visible")
    message.wait_for()
    assert message.locator(".attachment-omitted").count() == 0
    assert message.locator("a").count() == 2
    assert (
        message.locator("a").nth(0).get_attribute("href")
        == "/api/conversations/synthetic/files/notes.txt"
    )
    assert (
        message.locator("img").get_attribute("src")
        == "/api/conversations/synthetic/files/photo.png"
    )
