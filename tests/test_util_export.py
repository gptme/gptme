"""Tests for util/export.py — replace_or_fail utility and HTML export."""

import base64
import hashlib
import html
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.logmanager import Log
from gptme.message import Message
from gptme.util.export import (
    _embed_cdn_resources,
    _fetch_cdn_resource,
    _verify_cdn_integrity,
    export_chat_to_html,
    export_chat_to_jsonl,
    export_chat_to_markdown,
    replace_or_fail,
)
from gptme.util.uri import URI

CDN_STUB = "/* cdn-stub */"

CDN_PATCH = "gptme.util.export._fetch_cdn_resource"


class _ExportScripts(HTMLParser):
    """Read script raw text using HTML's case-insensitive closing tags."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []
        self.in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "script":
            self.in_script = True
            self.scripts.append("")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self.in_script = False

    def handle_data(self, data: str) -> None:
        if self.in_script:
            self.scripts[-1] += data


@pytest.mark.parametrize("field", ["files", "content", "name"])
@pytest.mark.parametrize(
    "payload",
    [
        "</script><script>window.EXPORT_SENTINEL = 1</script>",
        "</ScRiPt ><script>window.EXPORT_SENTINEL = 1</script>",
        "<!--<script>nested</script>",
        'ordinary <tag> & "quotes" \\ backslash; café 日本語 😀\u2028\u2029',
    ],
)
def test_html_export_script_data_round_trip(tmp_path, field, payload):
    message = Message("user", "ordinary control")
    name = payload if field == "name" else "synthetic"
    if field == "files":
        # Only the name is exported, so a "/" would cut the payload off.
        payload = payload.replace("/", "_")
        message = replace(message, files=[tmp_path / payload])
    elif field == "content":
        message = replace(message, content=payload)
    # Content retains its existing rendering-layer escaping contract.
    expected: dict = {
        "role": "user",
        "content": html.escape(message.content, quote=False),
        "timestamp": message.timestamp.astimezone().isoformat(),
    }
    if field == "files":
        expected["files"] = [payload]
    output = tmp_path / "export.html"
    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html(name, Log([message]), output)
    parsed = _ExportScripts()
    parsed.feed(output.read_text())
    script = next(s for s in parsed.scripts if "window.CHAT_DATA = " in s)
    name_json, data_json = script.split("window.CHAT_NAME = ", 1)[1].split(
        ";\nwindow.CHAT_DATA = ", 1
    )
    assert json.loads(name_json) == name
    assert json.loads(data_json.strip().removesuffix(";")) == [expected]
    assert "<" not in name_json + data_json
    assert not any(s.strip() == "window.EXPORT_SENTINEL = 1" for s in parsed.scripts)
    assert message.to_dict()["content"] == message.content


def test_html_export_leaves_out_what_the_chat_does_not_show(tmp_path):
    """The page is made to be passed on: nothing in its source may say more than
    the chat did, neither hidden messages nor metadata of the visible ones."""
    messages = [
        Message("system", "# About User\n\nPRIVATE_PROFILE", hide=True, pinned=True),
        Message(
            "user",
            "what is in this?",
            files=[tmp_path / "PRIVATE_FOLDER" / "notes.txt"],
            file_hashes={"PRIVATE_FOLDER/notes.txt": "abc"},
        ),
        Message("system", "PRIVATE_MEMORY", hide=True),
        Message("system", "visible tool output", call_id="PRIVATE_CALL"),
        Message(
            "assistant", "a list", metadata={"voice_call": {"note": "PRIVATE_META"}}
        ),
    ]
    output = tmp_path / "export.html"
    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html("synthetic", Log(messages), output)
    page = output.read_text(encoding="utf-8")
    assert "PRIVATE" not in page
    for shown in ("what is in this?", "notes.txt", "visible tool output", "a list"):
        assert shown in page


@pytest.mark.parametrize(
    ("uri", "shown"),
    [
        ("https://host.example/a/report.pdf?X-Amz-Signature=PRIVATE", "report.pdf"),
        ("https://host.example/report.pdf?next=/PRIVATE", "report.pdf"),
        ("https://host.example/report.pdf#token=PRIVATE", "report.pdf"),
        ("https://host.example/PRIVATE/album/", "album"),
        ("https://host.example/report.pdf;jsessionid=PRIVATE", "report.pdf"),
        ("https://host.example/a;v=PRIVATE/report.pdf", "report.pdf"),
        ("https://host.example/;jsessionid=PRIVATE", "https link"),
        ("https://user:PRIVATE@host.example", "https link"),
        ("https://user:PRIVATE@host.example/?token=PRIVATE", "https link"),
        ("data:image/png;base64,AAAA/PRIVATE", "data link"),
        ("data:text/plain,see://x/PRIVATE", "data link"),
    ],
)
def test_html_export_shows_only_the_name_of_a_linked_file(tmp_path, uri, shown):
    """A link can carry a login, a token or the file itself."""
    output = tmp_path / "export.html"
    message = Message("user", "see file", files=[URI(uri)])
    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html("synthetic", Log([message]), output)
    page = output.read_text(encoding="utf-8")
    assert "PRIVATE" not in page
    assert f'"{shown}"' in page


def test_html_export_declares_utf8(tmp_path):
    """The file is written as UTF-8, so the page must say so: without a declared
    charset, browsers decode a local file as windows-1252 and literal template
    text such as the "—" in the omitted-attachment label renders as "â€”"."""
    output = tmp_path / "export.html"
    message = Message("user", "see file", files=[tmp_path / "pic.png"])
    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html("synthetic", Log([message]), output)
    raw = output.read_bytes()
    assert "—".encode() in raw, "fixture must contain non-ASCII template text"
    # HTML requires the declaration within the first 1024 bytes.
    assert b'<meta charset="utf-8">' in raw[:1024]


def test_replace_or_fail_basic():
    """Successful replacement returns modified string."""
    result = replace_or_fail("<title>old</title>", "old", "new")
    assert result == "<title>new</title>"


def test_replace_or_fail_no_match():
    """Raises ValueError when old string not found."""
    with pytest.raises(ValueError, match="Failed to replace"):
        replace_or_fail("hello world", "missing", "replacement")


def test_replace_or_fail_custom_desc():
    """Error message includes custom description."""
    with pytest.raises(ValueError, match="the title tag"):
        replace_or_fail("hello", "missing", "new", desc="the title tag")


def test_replace_or_fail_default_desc():
    """Error message shows old string repr when no desc given."""
    with pytest.raises(ValueError, match="'missing'"):
        replace_or_fail("hello", "missing", "new")


def test_replace_or_fail_multiple_occurrences():
    """Replaces all occurrences (str.replace behavior)."""
    result = replace_or_fail("aaa", "a", "b")
    assert result == "bbb"


def test_replace_or_fail_empty_old_string():
    """Empty old string always matches (str.replace behavior)."""
    result = replace_or_fail("hello", "", "X")
    # str.replace with empty string inserts between every char
    assert result == "XhXeXlXlXoX"


def test_replace_or_fail_empty_new_string():
    """Replacing with empty string (deletion) works."""
    result = replace_or_fail("hello world", " world", "")
    assert result == "hello"


def test_replace_or_fail_html_content():
    """Works with realistic HTML content."""
    html = '<link rel="stylesheet" href="/static/style.css">'
    css = "body { color: red; }"
    result = replace_or_fail(
        html,
        '<link rel="stylesheet" href="/static/style.css">',
        f"<style>{css}</style>",
        "stylesheet link",
    )
    assert result == "<style>body { color: red; }</style>"


def test_replace_or_fail_preserves_surrounding():
    """Content before and after the match is preserved."""
    result = replace_or_fail("before TARGET after", "TARGET", "REPLACED")
    assert result == "before REPLACED after"


def test_export_chat_to_html_is_self_contained(tmp_path):
    """The real export must find its templates and inline them.

    Covers the template lookup itself: the files live in a package-data
    directory, so a missing or misplaced template only shows up here.
    """
    log = Log(
        [
            Message("user", "what is 2+2?"),
            Message("assistant", "4"),
        ]
    )
    out = tmp_path / "chat.html"

    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html("test-conversation", log, out)

    html = out.read_text(encoding="utf-8")
    # templates were found and inlined, not left as external references
    assert "<style>" in html
    assert '<script type="module" src="/static/main.js">' not in html
    # CDN links were replaced with inline content
    assert "cdn.jsdelivr.net" not in html
    assert "cdnjs.cloudflare.com" not in html
    assert "cdn.tailwindcss.com" not in html
    # the conversation itself made it in
    assert "what is 2+2?" in html
    assert "test-conversation" in html


@pytest.mark.parametrize(
    "name",
    [
        '<link rel="stylesheet" href="https://internal.example/private.css">',
        '</title><script src="https://internal.example/private.js"></script>',
    ],
)
def test_html_export_only_fetches_template_resources(tmp_path, name):
    with patch(CDN_PATCH, return_value=CDN_STUB) as fetch:
        export_chat_to_html("safe-name", Log([]), tmp_path / "baseline.html")
        template_calls = fetch.call_args_list.copy()
        fetch.reset_mock()
        export_chat_to_html(name, Log([]), tmp_path / "untrusted.html")
    assert fetch.call_args_list == template_calls
    exported = (tmp_path / "untrusted.html").read_text()
    assert f"<title>{html.escape(name)} - gptme</title>" in exported
    serialized_name = exported.split("window.CHAT_NAME = ", 1)[1].split(";", 1)[0]
    assert "<" not in serialized_name
    assert json.loads(serialized_name) == name


@pytest.mark.parametrize("closing_tag", ["</script>", "</ScRiPt >"])
def test_embed_cdn_script_preserves_closing_delimiter_in_string(closing_tag):
    source = f'const closingTag = "{closing_tag}"; window.ready = true;'
    with patch(CDN_PATCH, return_value=source):
        result = _embed_cdn_resources(
            '<script src="https://example.com/lib.js"></script>'
        )
    expected = source.replace("</", "<\\/")
    assert result == f"<script>{expected}</script>"


def test_embed_cdn_resources_does_not_scan_downloaded_source():
    script_url = "https://example.com/lib.js"
    stylesheet_url = "https://example.com/lib.css"
    source = 'const tag = \'<link rel="stylesheet" href="https://internal.example/private.css">\';'
    with patch(CDN_PATCH, side_effect=[source, "body {\n color: red;\n}"]) as fetch:
        result = _embed_cdn_resources(
            f'<script src="{script_url}"></script>'
            f'<link rel="stylesheet" href="{stylesheet_url}">'
        )
    assert [call.args for call in fetch.call_args_list] == [
        (script_url, ""),
        (stylesheet_url, ""),
    ]
    assert f"<script>{source}</script>" in result
    assert "<style>body {\n color: red;\n}</style>" in result


def test_embed_cdn_resources_inlines_scripts():
    """CDN <script src> tags are replaced with <script>CONTENT</script>."""
    html_in = (
        '<script src="https://cdn.jsdelivr.net/npm/vue@2.6.14/dist/vue.js"></script>\n'
        '<script src="https://cdn.tailwindcss.com"></script>\n'
    )
    with patch("gptme.util.export._fetch_cdn_resource", return_value=CDN_STUB):
        result = _embed_cdn_resources(html_in)
    assert f"<script>{CDN_STUB}</script>" in result
    assert "cdn.jsdelivr.net" not in result
    assert "cdn.tailwindcss.com" not in result


def test_embed_cdn_resources_inlines_stylesheets():
    """CDN <link rel=stylesheet> tags are replaced with <style>CONTENT</style>."""
    html_in = (
        '<link rel="stylesheet" href="https://cdnjs.cloudflare.com/highlight.css">\n'
    )
    with patch("gptme.util.export._fetch_cdn_resource", return_value=CDN_STUB):
        result = _embed_cdn_resources(html_in)
    assert f"<style>{CDN_STUB}</style>" in result
    assert "cdnjs.cloudflare.com" not in result


@pytest.mark.parametrize("closing_tag", ["</style>", "</StYlE>"])
def test_embed_cdn_resources_escapes_stylesheet_closing_delimiters(closing_tag):
    source = f'body::before {{ content: "{closing_tag}"; }} body {{ color: red; }}'
    with patch(CDN_PATCH, return_value=source):
        result = _embed_cdn_resources(
            '<link rel="stylesheet" href="https://example.com/theme.css">'
        )
    # CSS hex escapes preserve the literal '<' without ending HTML raw text.
    expected = source.replace("<", r"\3c ")
    assert result == f"<style>{expected}</style>"


def test_embed_cdn_resources_ignores_local_links():
    """Local <link> and <script> tags are not touched."""
    html_in = (
        '<link rel="icon" type="image/png" href="/favicon.png">\n'
        '<script type="module" src="/static/main.js"></script>\n'
    )
    with patch("gptme.util.export._fetch_cdn_resource", return_value=CDN_STUB) as m:
        result = _embed_cdn_resources(html_in)
    m.assert_not_called()
    assert result == html_in


def test_embed_cdn_resources_integrity_attrs_stripped():
    """Script tags with integrity/crossorigin attrs are still inlined."""
    html_in = (
        '<script src="https://cdnjs.cloudflare.com/highlight.min.js"'
        ' integrity="sha512-abc" crossorigin="anonymous"'
        ' referrerpolicy="no-referrer"></script>\n'
    )
    with patch("gptme.util.export._fetch_cdn_resource", return_value=CDN_STUB):
        result = _embed_cdn_resources(html_in)
    assert f"<script>{CDN_STUB}</script>" in result
    assert "integrity=" not in result


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("valid", [False, True])
def test_fetch_cdn_resource_verifies_integrity(tmp_path, cached, valid):
    content = b"// verified\r\nconst name = '\xc3\xa5';"
    expected = content if valid else b"different script"
    integrity = "sha256-" + base64.b64encode(hashlib.sha256(expected).digest()).decode()
    url = "https://example.com/lib.js"
    cache_path = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.js"
    if cached:
        cache_path.write_bytes(content)
    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
    ):
        network.return_value.__enter__.return_value.read.return_value = content
        if valid:
            assert _fetch_cdn_resource(url, integrity) == content.decode()
        else:
            with pytest.raises(RuntimeError, match="integrity"):
                _fetch_cdn_resource(url, integrity)
            if not cached:
                assert not cache_path.exists()
        assert network.call_count == (0 if cached and valid else 1)


def test_fetch_cdn_resource_refetches_invalid_cache(tmp_path):
    url = "https://example.com/lib.js"
    content = b"// updated script"
    integrity = "sha256-" + base64.b64encode(hashlib.sha256(content).digest()).decode()
    cache_path = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.js"
    cache_path.write_bytes(b"// stale script")
    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
    ):
        network.return_value.__enter__.return_value.read.return_value = content
        assert _fetch_cdn_resource(url, integrity) == content.decode()
        assert cache_path.read_bytes() == content
        assert _fetch_cdn_resource(url, integrity) == content.decode()
        network.assert_called_once()


@pytest.mark.parametrize("with_integrity", [False, True])
def test_fetch_cdn_resource_refetches_undecodable_cache(tmp_path, with_integrity):
    url = "https://example.com/lib.js"
    cached = b"\xff"
    content = b"// usable script"
    integrity = (
        "sha256-" + base64.b64encode(hashlib.sha256(cached).digest()).decode()
        if with_integrity
        else ""
    )
    cache_path = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.js"
    cache_path.write_bytes(cached)
    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
    ):
        network.return_value.__enter__.return_value.read.return_value = content
        if with_integrity:
            # Refetching must not bypass the expected hash on the fresh bytes.
            with pytest.raises(RuntimeError, match="integrity"):
                _fetch_cdn_resource(url, integrity)
            assert cache_path.read_bytes() == cached
        else:
            assert _fetch_cdn_resource(url) == content.decode()
            assert cache_path.read_bytes() == content
            assert _fetch_cdn_resource(url) == content.decode()
        network.assert_called_once()


def test_embed_cdn_resources_passes_integrity():
    with patch(CDN_PATCH, return_value=CDN_STUB) as fetch:
        _embed_cdn_resources(
            '<script src="https://example.com/lib.js" integrity="sha256-abc"></script>'
            '<link rel="stylesheet" href="https://example.com/lib.css" integrity="sha384-def">'
        )
    assert fetch.call_args_list[0].args == ("https://example.com/lib.js", "sha256-abc")
    assert fetch.call_args_list[1].args == ("https://example.com/lib.css", "sha384-def")


@pytest.mark.parametrize("failure", ["mkdir", "read", "write"])
def test_fetch_cdn_resource_cache_is_optional(tmp_path, failure):
    url = "https://example.com/lib.js"
    content = b"// downloaded"
    target = {
        "mkdir": "gptme.util.export._cdn_cache_dir",
        "read": "pathlib.Path.read_bytes",
        "write": "tempfile.NamedTemporaryFile",
    }[failure]
    cache_path = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.js"
    if failure == "read":
        cache_path.write_bytes(b"// unreadable cached copy")
    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
        patch(target, side_effect=PermissionError("read-only cache")) as fail,
    ):
        network.return_value.__enter__.return_value.read.return_value = content
        assert _fetch_cdn_resource(url) == content.decode()
        fail.assert_called_once()
        network.assert_called_once()


def test_fetch_cdn_resource_publishes_complete_cache_atomically(tmp_path):
    url = "https://example.com/lib.js"
    content = b"// complete script"
    cache_path = tmp_path / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.js"
    replace = Path.replace
    published = []

    def check_replace(source, destination):
        assert source.parent == cache_path.parent
        assert source.read_bytes() == content
        assert not cache_path.exists()
        published.append(destination)
        return replace(source, destination)

    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
        patch.object(Path, "replace", check_replace),
    ):
        network.return_value.__enter__.return_value.read.return_value = content
        assert _fetch_cdn_resource(url) == content.decode()
    assert published == [cache_path]
    assert list(tmp_path.iterdir()) == [cache_path]
    assert cache_path.read_bytes() == content


def test_fetch_cdn_resource_uses_cache(tmp_path):
    """Second fetch reads from disk cache without calling urlopen."""
    url = "https://example.com/lib.js"
    cached_content = "/* cached */"

    with patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path):
        # Prime the cache
        url_hash = __import__("hashlib").sha256(url.encode()).hexdigest()[:16]
        (tmp_path / f"{url_hash}.js").write_text(cached_content, encoding="utf-8")

        with patch("urllib.request.urlopen") as mock_open:
            result = _fetch_cdn_resource(url)
            mock_open.assert_not_called()

    assert result == cached_content


def test_fetch_cdn_resource_raises_on_network_error(tmp_path):
    """A network failure raises a descriptive RuntimeError."""
    url = "https://example.com/missing.js"

    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen", side_effect=OSError("connection refused")),
        pytest.raises(RuntimeError, match="Failed to fetch CDN resource"),
    ):
        _fetch_cdn_resource(url)


@pytest.mark.parametrize("algorithm", ["sha256", "sha384", "sha512"])
def test_cdn_integrity_supported_algorithms(algorithm):
    content = b"// script"
    digest = base64.b64encode(hashlib.new(algorithm, content).digest()).decode()
    _verify_cdn_integrity(content, f"{algorithm}-invalid {algorithm}-{digest}", "test")


def test_cdn_integrity_uses_strongest_algorithm():
    content = b"// script"
    weak = base64.b64encode(hashlib.sha256(content).digest()).decode()
    with pytest.raises(RuntimeError, match="integrity"):
        _verify_cdn_integrity(content, f"sha256-{weak} sha512-wrong", "test")


def test_fetch_cdn_resource_cleans_failed_cache_publication(tmp_path):
    with (
        patch("gptme.util.export._cdn_cache_dir", return_value=tmp_path),
        patch("urllib.request.urlopen") as network,
        patch.object(Path, "replace", side_effect=PermissionError("read-only")),
    ):
        network.return_value.__enter__.return_value.read.return_value = b"// script"
        assert _fetch_cdn_resource("https://example.com/lib.js") == "// script"
    assert not list(tmp_path.iterdir())


def test_markdown_shows_all_times_in_the_local_zone(tmp_path):
    """The first message of a web chat has a UTC offset, later ones have none."""
    now = datetime(2026, 7, 1, 12, 0, 0)  # noqa: DTZ001
    # Any offset but the local one, so this also fails without the fix in UTC.
    local_offset = now.astimezone().utcoffset()
    assert local_offset is not None
    other = timezone(local_offset + timedelta(hours=3))
    msgs = [
        Message("user", "q", timestamp=now.astimezone(other)),
        Message("assistant", "a", timestamp=now),
    ]
    out = tmp_path / "o.md"
    export_chat_to_markdown("t", Log(msgs), out)
    heads = [line for line in out.read_text().splitlines() if line.startswith("## ")]
    assert heads == [
        "## User  (2026-07-01 12:00:00)",
        "## Assistant  (2026-07-01 12:00:00)",
    ]


def test_exported_times_keep_their_offset(tmp_path):
    """An exported file is read elsewhere: a time without an offset would mean
    the reader's local time there."""
    now = datetime(2026, 7, 1, 12, 0, 0)  # noqa: DTZ001
    log = Log([Message("user", "q", timestamp=now)])
    page, transcript = tmp_path / "o.html", tmp_path / "o.jsonl"
    with patch(CDN_PATCH, return_value=CDN_STUB):
        export_chat_to_html("t", log, page)
    export_chat_to_jsonl(log, transcript)

    parsed = _ExportScripts()
    parsed.feed(page.read_text())
    script = next(s for s in parsed.scripts if "window.CHAT_DATA = " in s)
    data = script.split("window.CHAT_DATA = ", 1)[1].strip().removesuffix(";")
    expected = now.astimezone().isoformat()
    assert json.loads(data)[0]["timestamp"] == expected
    assert json.loads(transcript.read_text())["timestamp"] == expected


@pytest.mark.parametrize(
    ("content", "closing"),
    [
        ("```shell\nls", "\n```"),
        ("~~~~ text\n~~~\n```", "\n~~~~"),
        ("````md\n```py\nx\n```", "\n````"),
        ("```py\n``` not a closing line", "\n```"),
        ("```shell\nls\n```", ""),
        ("```inline``` code", ""),
        ("1. ```py\n   x\n   ```", ""),
        ("<!-- note", "\n-->"),
        ("text\n\n  <!-- note\n\n```py\nx", "\n-->"),
        ("<PRE>\na\n\nb", "\n</pre>"),
        ("<script>\nlet a = 1;", "\n</script>"),
        ("<?php", "\n?>"),
        ("<!DOCTYPE html", "\n>"),
        ("<![CDATA[ x", "\n]]>"),
        ("<!-- note -->", ""),
        ("<div>\nx", ""),
        ("say <!-- in a sentence", ""),
        ("- <!-- in a list", ""),
        ("plain", ""),
    ],
)
def test_markdown_closes_a_block_cut_short(tmp_path, content, closing):
    """A message that leaves a block open must not take the later ones into it."""
    output = tmp_path / "export.md"
    log = Log([Message("assistant", content), Message("user", "next question")])
    export_chat_to_markdown("synthetic", log, output)
    assert f"\n{content}{closing}\n\n## User" in output.read_text(encoding="utf-8")
