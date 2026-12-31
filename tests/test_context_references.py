"""What of a prompt's ``@file`` references reaches the model, and at what cost."""

import random
import re
import time
from pathlib import Path

import pytest

from gptme.message import Message
from gptme.util.context import _include_paths, _strip_xml_elements, extract_urls


def _added(prompt: str) -> str:
    # Not include_paths: it hides exceptions, so a crash looks like "nothing added"
    content = _include_paths(Message("user", prompt)).content
    assert content.startswith(prompt)
    return content[len(prompt) :]


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GPTME_DISABLE_PATH_INCLUDE", raising=False)
    monkeypatch.delenv("GPTME_AUTO_INCLUDE_PATHS", raising=False)
    monkeypatch.setattr("gptme.util.context.use_fresh_context", lambda: False)
    (tmp_path / "main.py").write_text("MAIN-TEXT\n")
    return tmp_path


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize(
    "ref",
    [
        "(@main.py)",
        '"@main.py"',
        "'@main.py',",
        "**@main.py**",
        "_@main.py_,",
        "[@main.py]:",
        "@main.py's",
        "@main.py’s",
        "“@main.py”",
        "@main.py。",
        "@main.py?",
        "@main.py…",
        "@main.py:10",
        "@main.py:10-20.",
        "@main.py:10:5",
        "@main.py#L10",
        "(@main.py#L10-L20)",
    ],
)
def test_reference_next_to_other_characters(ws, ref, auto_include, monkeypatch):
    if auto_include:
        monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
    assert _added(f"fix {ref} please").count("MAIN-TEXT") == 1


def test_a_file_with_such_a_character_in_its_name_wins(ws):
    (ws / "main.py's").write_text("OWN-NAME\n")
    (ws / "notes(1)").write_text("PARENTHESES\n")
    (ws / "?").write_text("QUESTION-NAME\n")
    assert "OWN-NAME" in _added("read @main.py's")
    assert "MAIN-TEXT" not in _added("read @main.py's")
    assert "PARENTHESES" in _added("read (@notes(1))")
    assert "QUESTION-NAME" in _added('read "@./?"')


@pytest.mark.parametrize(
    "ref", ['"@gone.py"', "(@gone.py)", "@gone.py:10", "@gone.py's"]
)
def test_missing_file_is_named(ws, ref, caplog):
    assert _added(f"fix {ref} please") == ""
    assert "no such file: @gone.py" in caplog.text


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize("wildcard", ["*", "?", "??"])
@pytest.mark.parametrize(
    "template",
    ["{}", '"{}"', "({})", "*{}*", "**{}**", "_{}_", "__{}__", "(**{}**)"],
)
def test_wildcard_does_not_attach_the_folder(
    ws, monkeypatch, template, wildcard, auto_include
):
    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if auto_include else "0")
    (ws / "src").mkdir()
    (ws / "src" / "a.py").write_text("A\n")
    assert _added("read " + template.format("@src/" + wildcard)) == ""


@pytest.mark.parametrize(
    "prompt",
    [
        "me@main.py",
        "wait @...",
        '"@..."',
        '"@bob" said',
        "(@/)",
        '{"@types/node": "^20"}',
    ],
)
def test_prose_is_not_a_reference(ws, prompt):
    assert _added(prompt) == ""


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("separator", ["", " ", "\t", "\n", "\r\n", " \n\t "])
@pytest.mark.parametrize(
    "prompt",
    [
        '{"@main.py": true}',
        '{"first": false, "@main.py": true}',
        '{\n  "@main.py": true\n}',
        '{"nested": {"@main.py": true}}',
        "{'@main.py': True}",
    ],
)
def test_quoted_mapping_keys_are_not_references(
    ws, monkeypatch, prompt, separator, fresh, auto_include
):
    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if auto_include else "0")
    monkeypatch.setattr("gptme.util.context.use_fresh_context", lambda: fresh)
    prompt = prompt.replace('":', f'"{separator}:').replace("':", f"'{separator}:")
    included = _include_paths(Message("user", prompt), workspace=ws)
    assert included.content == prompt
    assert not included.files


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("quote", ['"', "'"])
def test_mapping_key_does_not_hide_deliberate_quoted_reference(
    ws, monkeypatch, auto_include, fresh, quote
):
    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if auto_include else "0")
    monkeypatch.setattr("gptme.util.context.use_fresh_context", lambda: fresh)
    prompt = f"{{{quote}@main.py{quote} \n : true}} then read {quote}@main.py{quote}"
    included = _include_paths(Message("user", prompt), workspace=ws)
    if fresh:
        assert ws / "main.py" in included.files
    else:
        assert included.content[len(prompt) :].count("MAIN-TEXT") == 1


def test_model_is_told_about_every_skipped_file(ws):
    for name in ("jan", "feb"):
        (ws / f"{name}.csv").write_text("1,2,3\n" * 20_000)
    added = _added("compare @jan.csv @feb.csv")
    assert (
        "Not included, because this message is over its size limit: feb.csv." in added
    )


@pytest.mark.parametrize("auto_include", [False, True])
def test_exhausted_budget_only_names_existing_resources(
    ws, monkeypatch, caplog, auto_include
):
    from gptme.util.context import _resource_to_codeblock

    if auto_include:
        monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
    (ws / "second.txt").write_text("SECOND\n")
    first = _resource_to_codeblock("main.py", literal_path=True)
    assert first is not None
    monkeypatch.setattr("gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", len(first))

    added = _added("read @main.py @src/gone.py and/or @second.txt")
    assert "MAIN-TEXT" in added
    assert (
        "Not included, because this message is over its size limit: second.txt."
        in added
    )
    assert "src/gone.py" not in added
    assert "and/or" not in added
    assert "no such file: @src/gone.py" in caplog.text


@pytest.mark.parametrize("exhausted", [False, True])
@pytest.mark.parametrize("extra", ["", " ./other.sh"])
def test_skipped_legacy_phrase_names_its_resources(ws, monkeypatch, exhausted, extra):
    from gptme.util.context import _resource_to_codeblock

    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
    (ws / "build.sh").write_text("BUILD\n" * 20)
    (ws / "other.sh").write_text("OTHER\n" * 20)
    first = _resource_to_codeblock("main.py", literal_path=True)
    assert first is not None
    monkeypatch.setattr(
        "gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", len(first) if exhausted else 10
    )

    prefix = "`@main.py` " if exhausted else ""
    added = _added(f"read {prefix}`./build.sh{extra} --target x`")
    names = "./build.sh, ./other.sh" if extra else "./build.sh"
    assert (
        f"Not included, because this message is over its size limit: {names}." in added
    )
    assert "--target" not in added
    assert "BUILD" not in added
    assert "OTHER" not in added


@pytest.mark.parametrize("remaining", [0, 1])
@pytest.mark.parametrize("phrase_first", [False, True])
def test_skipped_note_excludes_already_included_aliases(
    ws, monkeypatch, remaining, phrase_first
):
    from gptme.util.context import _resource_to_codeblock

    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
    first_name = "./main.py" if phrase_first else "main.py"
    first = _resource_to_codeblock(first_name, literal_path=True)
    assert first is not None
    monkeypatch.setattr(
        "gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", len(first) + remaining
    )
    prompt = (
        "run `./main.py --help`, then read @main.py"
        if phrase_first
        else "read @main.py, then run `./main.py --help`"
    )
    added = _added(prompt)
    assert added.count("MAIN-TEXT") == 1
    assert "Not included" not in added


@pytest.mark.parametrize("remaining", [0, 1])
def test_skipped_note_deduplicates_resources_in_command_phrases(
    ws, monkeypatch, remaining
):
    from gptme.util.context import _resource_to_codeblock

    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1")
    (ws / "build.sh").write_text("BUILD\n" * 20)
    first = _resource_to_codeblock("main.py", literal_path=True)
    assert first is not None
    monkeypatch.setattr(
        "gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", len(first) + remaining
    )
    added = _added(
        "read @main.py, run `./main.py ./build.sh --help` "
        "and `./build.sh --target x`, then read @build.sh"
    )
    assert added.count("MAIN-TEXT") == 1
    assert "BUILD" not in added
    assert added.split("Not included", 1)[1] == (
        ", because this message is over its size limit: ./build.sh. "
        "Read them with a tool if you can. Otherwise say that they were "
        "left out instead of answering as if you had read them."
    )


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize("remaining", [0, 1])
@pytest.mark.parametrize("relative_attachment", [False, True])
def test_skipped_note_excludes_incoming_attachments(
    ws, monkeypatch, auto_include, remaining, relative_attachment
):
    from gptme.util.context import _resource_to_codeblock, embed_attached_file_content

    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if auto_include else "0")
    (ws / "notes.txt").write_text("INCOMING-NOTES\n" * 20)
    first = _resource_to_codeblock("main.py", literal_path=True)
    assert first is not None
    monkeypatch.setattr(
        "gptme.util.context.INCLUDE_PATHS_MAX_CONTENT", len(first) + remaining
    )
    attachment = Path("notes.txt") if relative_attachment else ws / "notes.txt"
    msg = Message("user", "read @main.py, then @notes.txt", files=[attachment])
    attached = _include_paths(msg, workspace=ws)
    embedded = embed_attached_file_content(attached, workspace=ws)
    assert "MAIN-TEXT" in embedded.content
    assert "INCOMING-NOTES" in embedded.content
    assert "Not included" not in embedded.content


@pytest.mark.parametrize("auto_include", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("relative_attachment", [False, True])
def test_looping_attachment_does_not_drop_unrelated_reference(
    ws, monkeypatch, auto_include, fresh, relative_attachment
):
    monkeypatch.setenv("GPTME_AUTO_INCLUDE_PATHS", "1" if auto_include else "0")
    monkeypatch.setattr("gptme.util.context.use_fresh_context", lambda: fresh)
    (ws / "loop").symlink_to("loop")
    attachment = Path("loop") if relative_attachment else ws / "loop"
    msg = Message("user", "read @main.py", files=[attachment])
    attached = _include_paths(msg, workspace=ws)
    assert attachment in attached.files
    if fresh:
        assert ws / "main.py" in attached.files
    else:
        assert "MAIN-TEXT" in attached.content


def test_strip_xml_elements_matches_the_plain_regex():
    plain = re.compile(r"<([a-zA-Z_][a-zA-Z0-9_-]*)(?:\s[^>]*)?>[\s\S]*?</\1>")
    parts = ["<a>", "<a x='1'>", "<a\n", "<a", "<ab>", "</a>", "</ab>", "</a >", "<b >"]
    parts += [
        "</b>",
        ">",
        "<",
        "</",
        " ",
        "\n",
        "x",
        "<1>",
        "<_a-b>",
        "</_a-b>",
        "<a/>",
    ]
    rng = random.Random(0)
    removed = 0
    for _ in range(20_000):
        text = "".join(rng.choices(parts, k=rng.randint(1, 14)))
        expected = plain.sub("", text)
        removed += expected != text
        assert _strip_xml_elements(text) == expected, repr(text)
    assert removed > 2_000


@pytest.mark.parametrize("line", ["  <Function test_{}>\n", "<w a{} ", "<w a{}></x>\n"])
def test_pasted_tags_cost_linear_time(ws, line):
    text = "".join(line.format(i) for i in range(40_000))
    start = time.process_time()
    extract_urls(text)
    # A search to the end for every open tag takes minutes here
    assert time.process_time() - start < 5
