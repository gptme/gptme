"""What a new user of ``gptme-util memory`` tries first, on a plain install."""

import importlib
import json

import pytest
from click.testing import CliRunner

from gptme.cli.util import main as util_main
from gptme.memory import MemoryRoot, MemoryStore, RecallBackendUnavailable, recall
from gptme.memory.match import MemoryMatch, memory_lessons, render_matches
from gptme.memory.schema import MemoryEntry


@pytest.fixture
def store(tmp_path, monkeypatch) -> MemoryStore:
    """An empty store, with gptme-rag missing as after ``pipx install gptme``."""

    def unavailable(*_args, **_kwargs):
        raise RecallBackendUnavailable("gptme-rag unavailable")

    monkeypatch.setattr(
        importlib.import_module("gptme.memory.recall"), "_recall_tfidf", unavailable
    )
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path))
    return MemoryStore([MemoryRoot("explicit", tmp_path)])


def run(*args: str, **kwargs):
    return CliRunner().invoke(util_main, ["memory", *args], **kwargs)


@pytest.mark.parametrize(
    "query", ["answers", "answer", "how long should an answer be", "ANSWERS?"]
)
def test_recall_finds_an_entry_by_one_word(store, query):
    store.save("prefer-short-answers", "User prefers short, direct answers.")
    result = run("recall", query)
    assert result.exit_code == 0
    assert "User prefers short, direct answers." in result.output


@pytest.mark.parametrize(
    ("description", "query"),
    [
        ("Lönen kommer den 25:e", "lönen"),
        ("Отвечай на русском языке", "на каком языке"),
        ("短く答える", "短く答える"),
    ],
)
def test_recall_reads_every_script(store, description, query):
    store.save("note", description)
    hits = json.loads(run("recall", query, "--format", "json").output)["hits"]
    assert [hit["description"] for hit in hits] == [description]


def test_one_shared_word_only_counts_when_nothing_better_matches(store):
    store.save("deploy", "Deploy the website with make release")
    store.save("website", "The website has a dark theme")
    names = [
        hit.entry.name
        for hit in recall(store, "deploy the website", single_term=True).hits
    ]
    assert names == ["deploy"]


@pytest.mark.parametrize("stdin", [["--prompt", "-"], ["-"]])
def test_prompt_hook_still_wants_two_words(store, stdin):
    """A hook runs on every prompt, so one common word must not inject a memory."""
    store.save("prefer-short-answers", "User prefers short, direct answers.")
    payload = json.dumps(
        {"hook_event_name": "UserPromptSubmit", "prompt": "check my answers"}
    )
    result = run("recall", *stdin, "--format", "hook-json", input=payload)
    output = json.loads(result.output)["hookSpecificOutput"]
    assert output["additionalContext"] == ""


def test_the_model_sees_description_and_body(store):
    """The rule is often the description, and the body only adds a detail."""
    store.save(
        "release-rule",
        "Verify releases before declaring done",
        "Open the download page first.",
        keywords=["stable release"],
    )
    for text in (
        run("recall", "verify releases").output,
        run("match", "cut the stable release").output,
        memory_lessons(store)[0].body,
    ):
        assert "Verify releases before declaring done" in text
        assert "Open the download page first." in text


def test_description_repeated_in_the_body_is_shown_once(store):
    rule = "Stage explicit paths."
    store.save("staging", rule, f"{rule} Never use git add -A.", keywords=["git add"])
    assert run("recall", "stage explicit paths").output.count(rule) == 1
    assert run("match", "git add .").output.count(rule) == 1


def test_description_inside_another_word_is_not_repeated_text(store):
    store.save("uv", "Use uv", "Servers here use uvloop.", keywords=["pip install"])
    assert "Use uv\n" in run("match", "pip install x").output
    assert "uv: Use uv (" in run("recall", "uvloop servers").output


def test_description_repeated_only_past_the_cutoff_is_still_shown(store):
    store.save("late", "Stage paths.", "Intro words. " * 20 + "Stage paths.")
    text = run("recall", "stage paths", "--body-chars", "80").output
    assert "late: Stage paths. (" in text


def test_combining_marks_stay_inside_the_word(store):
    store.save("हिन्दी", "हिन्दी भाषा", "Hindi note.")
    assert "हिन्दी" in run("recall", "हिन्दी").output


def test_description_and_body_share_the_budget(store):
    store.save("long", "long description " * 5, "body text " * 50)
    text = run("recall", "long description", "--body-chars", "100").output
    entry = text.split("- [general] long: ")[1].split("</memory")[0]
    description, body = entry.split(" (score")[0], entry.splitlines()[-1].strip()
    assert body.endswith("...")
    assert len(description) + len(body) <= 100


def test_entry_is_found_by_the_name_an_older_gptme_shortened(store):
    """Names used to keep only their ASCII letters."""
    store.save(
        "kaffe-p-morgonen", "Före åtta", metadata={"source_name": "Kaffe på morgonen"}
    )
    assert "Före åtta" in run("show", "kaffe på morgonen").output


def test_no_result_is_said_on_stderr(store):
    assert "No memories" in run("list").stderr
    store.save("note", "something")
    for command in ("recall", "search"):
        result = run(command, "unrelated")
        assert result.exit_code == 0
        assert result.stdout == ""
        assert "No matching memories" in result.stderr


def test_list_marks_superseded_entries(store):
    store.save("old", "Short answers")
    store.save("new", "Long answers")
    assert run("supersede", "old", "new").exit_code == 0
    lines = run("list").stdout.splitlines()
    assert [line for line in lines if "superseded by new" in line] == [
        "general    old (superseded by new)  — Short answers"
    ]


def test_errors_are_plain_sentences(store):
    store.save("old", "Short answers")
    assert "Error: no memory entry named 'new'" in run("supersede", "old", "new").output
    result = run("save", "x", "y", "--scope", "project", input="")
    assert "Error: no memory root for scope 'project'" in result.output


def test_triggered_memory_keeps_a_description_repeated_past_the_cutoff(store):
    entry = MemoryEntry(
        name="late",
        description="Stage paths.",
        body="Intro words. " * 20 + "Stage paths.",
    )

    text = render_matches(
        [MemoryMatch(entry=entry, score=1.0, matched_by=[])], body_chars=80
    )

    assert "Stage paths." in text


@pytest.mark.parametrize(
    ("description", "query", "term"),
    [
        ("来月日本へ出張します", "日本", "日本"),
        ("黒猫を飼っている", "猫", "猫"),
        ("りんごが好きです", "りんご", "りんご"),
        ("データベースの移行手順", "データベース", "データベース"),
        ("用户喜欢简洁的回答", "简洁回答", "简洁"),
        ("서울에서 회의가 있다", "서울", "서울"),
    ],
)
def test_recall_finds_words_in_text_without_spaces(store, description, query, term):
    store.save("note", description, "")
    store.save("other", "東京都の天気です", "")
    hits = json.loads(run("recall", query, "--format", "json").output)["hits"]
    assert [hit["name"] for hit in hits] == ["note"]
    assert term in hits[0]["matched_terms"]


def test_recall_counts_one_long_word_once(store):
    """A shared word plus shared grammar is weak: not injected into a prompt."""
    store.save("weather", "東京都の天気です", "")
    assert not recall(store, "東京都の会社です", backend="overlap").hits
    assert recall(store, "東京都の天気は", backend="overlap").hits


def test_recall_keeps_two_words_apart_that_share_a_character(store):
    store.save("trip", "東京と京都に行った", "")
    [hit] = recall(store, "東京と京都", backend="overlap").hits
    assert hit.matched_terms == ["京都", "東京"]


def test_recall_in_auto_mode_does_not_ask_tfidf_about_japanese(store, monkeypatch):
    module = importlib.import_module("gptme.memory.recall")
    monkeypatch.setattr(module, "_recall_tfidf", lambda *_: [])
    store.save("trip", "来月日本へ出張します", "")
    result = recall(store, "日本", single_term=True)
    assert result.backend == "overlap" and len(result.hits) == 1


def test_index_check_without_memories(store, tmp_path):
    """Nothing saved yet is not drift, but an index of something gone is."""
    result = run("index", "--check")
    assert result.exit_code == 0, result.output
    assert "no memories yet" in result.output

    (tmp_path / "MEMORY.md").write_text("- [gone](gone.md)\n", encoding="utf-8")
    result = run("index", "--check")
    assert result.exit_code == 1 and "DRIFT" in result.output


def test_index_check_reports_memories_it_cannot_read(store, tmp_path):
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe not UTF-8")
    result = run("index", "--check")
    assert result.exit_code == 1 and "DRIFT" in result.output
