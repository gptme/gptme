"""Tests for the dirty-working-tree diff injection hook (gptme/gptme#4009 follow-on)."""

import subprocess
from pathlib import Path

import pytest

from gptme.hooks import StopPropagation
from gptme.message import Message


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", "-b", "test-branch", cwd=repo)
    _git("config", "user.email", "bob@superuserlabs.org", cwd=repo)
    _git("config", "user.name", "Test", cwd=repo)
    _git("config", "commit.gpgsign", "false", cwd=repo)
    (repo / "file.txt").write_text("original\n")
    _git("add", "file.txt", cwd=repo)
    _git("commit", "-q", "-m", "initial", cwd=repo)
    return repo


class _FakeManager:
    def __init__(self, messages, workspace):
        self.log = messages
        self.logdir = None
        self.workspace = workspace


def _run(initial_msgs, workspace: Path | None, manager=None):
    from gptme.hooks.dirty_diff import inject_dirty_diff

    return [
        item
        for item in inject_dirty_diff(
            logdir=None,
            workspace=workspace,
            initial_msgs=initial_msgs,
            manager=manager,
        )
        if not isinstance(item, StopPropagation)
    ]


def test_hook_yields_hidden_system_message_for_dirty_tree(git_repo):
    from gptme.hooks.dirty_diff import _INJECT_SENTINEL

    (git_repo / "file.txt").write_text("changed\n")

    out = _run([], git_repo)

    assert len(out) == 1
    msg = out[0]
    assert msg.role == "system"
    assert msg.hide is True
    assert msg.content.lstrip().startswith(_INJECT_SENTINEL)
    assert "```diff" in msg.content
    assert "-original" in msg.content
    assert "+changed" in msg.content


def test_hook_yields_nothing_for_clean_tree(git_repo):
    assert _run([], git_repo) == []


def test_hook_yields_nothing_without_workspace():
    assert _run([], None) == []


def test_hook_yields_nothing_for_non_git_directory(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _run([], plain) == []


def test_hook_skips_when_already_injected(git_repo):
    from gptme.hooks.dirty_diff import _INJECT_SENTINEL

    (git_repo / "file.txt").write_text("changed\n")
    prior = Message(
        "system",
        f"{_INJECT_SENTINEL}\nalready injected\n",
        hide=True,
    )
    manager = _FakeManager([prior], git_repo)
    assert _run(None, git_repo, manager=manager) == []


def test_hook_reads_workspace_from_manager(git_repo):
    (git_repo / "file.txt").write_text("changed\n")
    manager = _FakeManager([], git_repo)
    out = _run([], None, manager=manager)
    assert len(out) == 1
    assert "+changed" in out[0].content


def test_hook_skips_the_patch_when_no_tracked_file_changed(git_repo, monkeypatch):
    """The patch takes most of a second in a large tree; don't ask for an empty one."""
    calls: list[Path] = []
    monkeypatch.setattr("gptme.hooks.dirty_diff._get_dirty_diff", calls.append)

    assert _run([], git_repo) == []
    (git_repo / "new.txt").write_text("new\n")
    assert "new.txt" in _run([], git_repo)[0].content
    assert calls == []


def test_hook_truncates_large_diffs(git_repo):
    from gptme.hooks.dirty_diff import _MAX_DIFF_CHARS

    (git_repo / "file.txt").write_text("x" * (_MAX_DIFF_CHARS * 2) + "\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "(truncated)" in out[0].content
    assert len(out[0].content) < _MAX_DIFF_CHARS * 2


def test_hook_swallows_unexpected_errors(git_repo, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("gptme.hooks.dirty_diff._get_dirty_diff", boom)
    (git_repo / "file.txt").write_text("changed\n")

    assert _run([], git_repo) == []


def test_register_adds_session_start_and_turn_pre_hooks():
    from gptme.hooks import HookType, clear_hooks, get_hooks
    from gptme.hooks.dirty_diff import register

    clear_hooks()
    register()
    start_names = [hook.name for hook in get_hooks(HookType.SESSION_START)]
    turn_names = [hook.name for hook in get_hooks(HookType.TURN_PRE)]
    assert "dirty_diff.session_start" in start_names
    assert "dirty_diff.turn_pre" in turn_names


def test_hook_redacts_secret_assignments(git_repo):
    (git_repo / "file.txt").write_text("GITHUB_TOKEN=ghp_supersecretvalue\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "GITHUB_TOKEN=[REDACTED]" in out[0].content
    assert "ghp_supersecretvalue" not in out[0].content


def test_hook_lists_untracked_files(git_repo):
    (git_repo / "brand_new.py").write_text("print('hi')\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "brand_new.py" in out[0].content
    assert "Untracked files" in out[0].content
    # Untracked contents are not diffed, so no diff fence is emitted.
    assert "```diff" not in out[0].content


def test_hook_marks_content_untrusted(git_repo):
    (git_repo / "file.txt").write_text("changed\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "untrusted repository data" in out[0].content


def test_hook_redacts_secrets_in_untracked_filenames(git_repo):
    (git_repo / "GITHUB_TOKEN=ghp_supersecretvalue").write_text("x\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "GITHUB_TOKEN=[REDACTED]" in out[0].content
    assert "ghp_supersecretvalue" not in out[0].content


def test_hook_redacts_secrets_in_cquoted_untracked_filename(git_repo):
    # A name containing a double-quote is C-quoted by `git ls-files`; without
    # unquoting, the leading `"` defeats the redactor's anchored regex.
    (git_repo / 'GITHUB_TOKEN=ghp_abc"').write_text("x\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "GITHUB_TOKEN=[REDACTED]" in out[0].content
    assert "ghp_abc" not in out[0].content


@pytest.mark.parametrize(
    ("name", "spelling"),
    [
        ("line\nbreak.py", '"line\\nbreak.py"'),
        ("tab\tname.py", '"tab\\tname.py"'),
        ('with"quote.py', '"with\\"quote.py"'),
        ("invalid\udcff.py", '"invalid\\377.py"'),
    ],
)
def test_hook_preserves_untracked_path_spelling(git_repo, name, spelling):
    import os

    if os.name == "nt":
        pytest.skip("These filenames require POSIX filesystem semantics")
    # The expected spellings are git's default; a developer's global
    # core.quotePath=false would print the non-ASCII bytes raw.
    _git("config", "core.quotePath", "true", cwd=git_repo)
    (git_repo / name).write_text("x\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert f"- {spelling}\n" in out[0].content
    assert "�" not in out[0].content


def test_hook_keeps_non_utf8_untracked_path_without_quoting(git_repo):
    # With core.quotePath=false git prints the raw filename bytes. A strict
    # decode killed the reader thread and dropped the whole message.
    import os
    import sys

    if os.name == "nt" or sys.platform == "darwin":
        pytest.skip("Requires a filesystem that accepts non-UTF-8 names")
    _git("config", "core.quotePath", "false", cwd=git_repo)
    (git_repo / "invalid\udcff.py").write_text("x\n")
    (git_repo / "café.py").write_text("x\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "- invalid\\xff.py\n" in out[0].content
    assert "- café.py\n" in out[0].content
    out[0].content.encode("utf-8")  # no lone surrogates reach the log


def test_hook_keeps_patch_preview_for_non_utf8_content(git_repo):
    # One Latin-1 byte in a tracked file must not drop the patch preview, and
    # redaction still applies to the lines around it.
    (git_repo / "file.txt").write_bytes(b"caf\xe9\nGITHUB_TOKEN=ghp_supersecretvalue\n")

    out = _run([], git_repo)

    assert len(out) == 1
    content = out[0].content
    assert "Patch preview" in content
    assert "+caf\\xe9\n" in content
    assert "GITHUB_TOKEN=[REDACTED]" in content
    assert "ghp_supersecretvalue" not in content


def test_redacted_untracked_path_escapes_control_characters():
    import json

    from gptme.hooks.dirty_diff import _redact_untracked_path

    result = _redact_untracked_path('"GITHUB_TOKEN=ghp_abc notes\\tfile.py"')

    assert "ghp_abc" not in result
    assert "\t" not in result
    assert json.loads(result) == "GITHUB_TOKEN=[REDACTED] notes\tfile.py"


def test_unquote_git_path_octal_and_escapes():
    from gptme.hooks.dirty_diff import _unquote_git_path

    assert _unquote_git_path("plain.py") == "plain.py"
    assert _unquote_git_path('"with\\"quote.py"') == 'with"quote.py'
    assert _unquote_git_path('"back\\\\slash.py"') == "back\\slash.py"
    assert _unquote_git_path('"caf\\303\\251.py"') == "café.py"


def test_hook_bounds_untracked_enumeration(git_repo):
    from gptme.hooks.dirty_diff import _MAX_UNTRACKED_PATHS

    for i in range(_MAX_UNTRACKED_PATHS + 5):
        (git_repo / f"new_{i:03d}.py").write_text("x\n")

    out = _run([], git_repo)

    assert len(out) == 1
    content = out[0].content
    assert "new_000.py" in content
    # Only the cap is listed; the overflow is summarized rather than counted.
    assert f"new_{_MAX_UNTRACKED_PATHS - 1:03d}.py" in content
    assert f"new_{_MAX_UNTRACKED_PATHS:03d}.py" not in content
    assert "list truncated" in content


def test_git_capture_bounded_times_out(git_repo, monkeypatch):
    import threading

    from gptme.hooks import dirty_diff

    class _BlockingStdout:
        def __init__(self, stop: threading.Event):
            self._stop = stop

        def __iter__(self):
            # Block like a hung git until the fake process is killed.
            self._stop.wait()
            return
            yield  # pragma: no cover

        def close(self):
            pass

    class _FakeProc:
        def __init__(self):
            self._stop = threading.Event()
            self.stdout = _BlockingStdout(self._stop)
            self.returncode: int | None = None

        def poll(self):
            return None

        def kill(self):
            self.returncode = -9
            self._stop.set()

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(dirty_diff, "git_inspect_cmd", lambda repo: ["git"])
    monkeypatch.setattr(dirty_diff.subprocess, "Popen", lambda *a, **k: _FakeProc())
    monkeypatch.setattr(dirty_diff, "_DIFF_TIMEOUT_SECONDS", 0.05)

    assert dirty_diff._git_capture_bounded(git_repo, "ls-files", max_lines=50) is None


def test_git_capture_bounded_reaps_after_timeout(git_repo, monkeypatch):
    import threading

    from gptme.hooks import dirty_diff

    class _BlockingStdout:
        def __init__(self, stop: threading.Event):
            self._stop = stop

        def __iter__(self):
            self._stop.wait()
            return
            yield  # pragma: no cover

        def close(self):
            pass

    class _FakeProc:
        def __init__(self):
            self._stop = threading.Event()
            self.stdout = _BlockingStdout(self._stop)
            self.returncode: int | None = None
            self.wait_calls = 0

        def poll(self):
            return None

        def kill(self):
            self.returncode = -9
            self._stop.set()

        def wait(self, timeout=None):
            self.wait_calls += 1
            return self.returncode

    fake = _FakeProc()
    monkeypatch.setattr(dirty_diff, "git_inspect_cmd", lambda repo: ["git"])
    monkeypatch.setattr(dirty_diff.subprocess, "Popen", lambda *a, **k: fake)
    monkeypatch.setattr(dirty_diff, "_DIFF_TIMEOUT_SECONDS", 0.05)

    assert dirty_diff._git_capture_bounded(git_repo, "ls-files", max_lines=50) is None
    # The killed child must be reaped, not left as a zombie.
    assert fake.wait_calls >= 1


def test_hook_no_double_inject_on_resume_with_nonempty_log(git_repo):
    # Resumed session: manager log is non-empty but does not yet contain the
    # historical inject, which lives in initial_msgs. Must not re-inject.
    prior = Message("system", "some prior context", hide=False)
    sentinel_msg = Message("system", "<!-- gptme-dirty-diff -->\nold diff", hide=True)
    manager = _FakeManager([prior], git_repo)

    out = _run([sentinel_msg], git_repo, manager=manager)

    assert out == []


def test_redact_diff_handles_content_starting_with_marker():
    from gptme.hooks.dirty_diff import _redact_diff

    # An added line whose own content begins with `+++` renders as `++++...`.
    assert (
        _redact_diff("++++GITHUB_TOKEN=ghp_leak\n") == "++++GITHUB_TOKEN=[REDACTED]\n"
    )
    # A deleted line whose content begins with `---`.
    assert _redact_diff("----PASSWORD=hunter2\n") == "----PASSWORD=[REDACTED]\n"
    # Header paths are redacted after their `a/`/`b/` prefix.
    assert (
        _redact_diff("+++ b/GITHUB_TOKEN=ghp_leak\n")
        == "+++ b/GITHUB_TOKEN=[REDACTED]\n"
    )
    # ... including the `diff --git` line, which has no +/- marker.
    assert (
        _redact_diff("diff --git a/GITHUB_TOKEN=ghp_leak b/GITHUB_TOKEN=ghp_leak\n")
        == "diff --git a/GITHUB_TOKEN=[REDACTED] b/GITHUB_TOKEN=[REDACTED]\n"
    )


def test_get_dirty_diff_disables_ext_and_textconv(git_repo, monkeypatch):
    import io

    from gptme.hooks import dirty_diff

    captured: dict = {}

    class _FakeProc:
        def __init__(self):
            self.stdout = io.StringIO("diff --git a/f b/f\n")
            self.returncode = 0

        def poll(self):
            return 0

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc()

    monkeypatch.setattr(dirty_diff, "git_inspect_cmd", lambda repo: ["git"])
    monkeypatch.setattr(dirty_diff.subprocess, "Popen", fake_popen)

    result = dirty_diff._get_dirty_diff(git_repo)

    assert result is not None
    assert "--no-ext-diff" in captured["argv"]
    assert "--no-textconv" in captured["argv"]


def test_redact_diff_keeps_legitimate_assignment_filenames():
    from gptme.hooks.dirty_diff import _redact_diff

    # A filename that merely looks like an assignment is not a secret: the
    # value (`parser.py`) has no credential shape, so the path stays readable.
    assert _redact_diff("+++ b/token=parser.py\n") == "+++ b/token=parser.py\n"
    assert (
        _redact_diff("diff --git a/token=parser.py b/token=parser.py\n")
        == "diff --git a/token=parser.py b/token=parser.py\n"
    )
    # A secret-shaped value in the same position is still redacted.
    assert (
        _redact_diff("diff --git a/GITHUB_TOKEN=ghp_leak b/GITHUB_TOKEN=ghp_leak\n")
        == "diff --git a/GITHUB_TOKEN=[REDACTED] b/GITHUB_TOKEN=[REDACTED]\n"
    )


def test_hook_lists_legit_assignment_filename_untracked(git_repo):
    (git_repo / "token=parser.py").write_text("print('hi')\n")

    out = _run([], git_repo)

    assert len(out) == 1
    assert "token=parser.py" in out[0].content
    assert "token=[REDACTED]" not in out[0].content


def test_redact_secret_values_in_path_unit():
    from gptme.util.redact import redact_secret_values_in_path

    assert redact_secret_values_in_path("token=parser.py") == "token=parser.py"
    assert redact_secret_values_in_path("config/token=parser.py") == (
        "config/token=parser.py"
    )
    assert redact_secret_values_in_path("GITHUB_TOKEN=ghp_abc123") == (
        "GITHUB_TOKEN=[REDACTED]"
    )
    assert redact_secret_values_in_path("api_key=sk-proj-abcdef123456") == (
        "api_key=[REDACTED]"
    )
    # Unprefixed but clearly opaque: long mixed-case or long hex runs redact.
    assert redact_secret_values_in_path("token=AbCdEf0123456789AbCdEf01") == (
        "token=[REDACTED]"
    )
    assert redact_secret_values_in_path("token=abcdef0123456789abcdef01") == (
        "token=[REDACTED]"
    )
    # Not an assignment-shaped path → untouched.
    assert redact_secret_values_in_path("src/main.py") == "src/main.py"
    # Assignment-shaped but a plausible filename → preserved.
    assert redact_secret_values_in_path("token=config.json") == "token=config.json"


def test_redact_diff_handles_quoted_paths_with_spaces():
    from gptme.hooks.dirty_diff import _redact_diff

    # Git quotes paths containing spaces; the quoted path must stay one token
    # so the a//b/ prefix is recognised and a secret value inside is redacted.
    assert (
        _redact_diff(
            'diff --git "a/GITHUB_TOKEN=ghp_leak dir/x" "b/GITHUB_TOKEN=ghp_leak dir/x"\n'
        )
        == 'diff --git "a/GITHUB_TOKEN=[REDACTED] dir/x" "b/GITHUB_TOKEN=[REDACTED] dir/x"\n'
    )
    assert (
        _redact_diff('+++ "b/GITHUB_TOKEN=ghp_leak file.py"\n')
        == '+++ "b/GITHUB_TOKEN=[REDACTED] file.py"\n'
    )
    assert (
        _redact_diff('--- "a/my plain token=parser.py"\n')
        == '--- "a/my plain token=parser.py"\n'
    )
    # Unquoted single-token quoted-form mixed in stays readable.
    assert (
        _redact_diff('diff --git "a/token=parser.py" b/token=parser.py\n')
        == 'diff --git "a/token=parser.py" b/token=parser.py\n'
    )


def test_redact_secret_values_in_path_redacts_all_assignments():
    from gptme.util.redact import redact_secret_values_in_path

    # Multiple credentials in one filename: the suffix after the first
    # secret must be redacted too, not passed through as "filename remainder".
    assert redact_secret_values_in_path(
        "GITHUB_TOKEN=ghp_example PASSWORD=hunter2"
    ) == ("GITHUB_TOKEN=[REDACTED] PASSWORD=[REDACTED]")
    # Non-secret remainder stays readable.
    assert redact_secret_values_in_path("GITHUB_TOKEN=ghp_example dir/file.txt") == (
        "GITHUB_TOKEN=[REDACTED] dir/file.txt"
    )


def test_redact_diff_tokenizer_survives_escaped_quotes():
    from gptme.hooks.dirty_diff import _redact_diff

    # Git C-quotes an embedded quote as \" — the tokenizer must treat it as a
    # literal so the quoted path stays one token and gets redacted.
    line = 'diff --git "a/GITHUB_TOKEN=\\"ghp_leak file.txt\\"" "b/GITHUB_TOKEN=\\"ghp_leak file.txt\\""\n'
    redacted = _redact_diff(line)
    assert "ghp_leak" not in redacted
    assert "[REDACTED]" in redacted


@pytest.mark.parametrize(
    "lockfile",
    [
        "uv.lock",
        "web/package-lock.json",
        "yarn.lock",
        "Cargo.lock",
        "pnpm-lock.yaml",
        "go.sum",
    ],
)
def test_hook_summarizes_lockfiles_without_injecting_their_patch(git_repo, lockfile):
    path = git_repo / lockfile
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("old dependency\n")
    _git("add", lockfile, cwd=git_repo)
    _git("commit", "-qm", "add lockfile", cwd=git_repo)
    path.write_text("dependency-noise\n" * 2000)
    (git_repo / "file.txt").write_text("source-change\n")

    content = _run([], git_repo)[0].content

    assert lockfile in content
    assert "dependency-noise" not in content
    assert "+source-change" in content
    assert "lockfile" in content.lower()
    assert "git diff HEAD -- <path>" in content


def test_hook_reports_lockfile_only_change(git_repo):
    path = git_repo / "uv.lock"
    path.write_text("old\n")
    _git("add", "uv.lock", cwd=git_repo)
    _git("commit", "-qm", "add lockfile", cwd=git_repo)
    path.write_text("dependency-noise\n")

    content = _run([], git_repo)[0].content

    assert "uv.lock" in content
    assert "dependency-noise" not in content
    assert "```diff" not in content


def test_hook_compact_preview_keeps_staged_and_unstaged_summary(git_repo):
    (git_repo / "staged.py").write_text("staged change\n")
    _git("add", "staged.py", cwd=git_repo)
    (git_repo / "file.txt").write_text("unstaged change\n")

    content = _run([], git_repo)[0].content

    assert "A\tstaged.py" in content
    assert "M\tfile.txt" in content
    assert "+staged change" in content
    assert "+unstaged change" in content


def test_hook_total_automatic_context_stays_small(git_repo):
    for i in range(100):
        (git_repo / f"tracked-{i:03}-{'x' * 150}.py").write_text("original\n")
    _git("add", ".", cwd=git_repo)
    _git("commit", "-qm", "add many files", cwd=git_repo)
    for path in git_repo.glob("tracked-*"):
        path.write_text("changed\n" * 100)
    for i in range(100):
        (git_repo / f"untracked-{i:03}-{'x' * 150}.py").write_text("untracked\n")

    content = _run([], git_repo)[0].content

    assert len(content) < 8000
    assert "truncated" in content
    assert "git status --short" in content


def test_summary_redacts_secret_shaped_paths(git_repo):
    path = git_repo / 'GITHUB_TOKEN=ghp_example".lock'
    path.write_text("old\n")
    _git("add", ".", cwd=git_repo)
    _git("commit", "-qm", "add unusual path", cwd=git_repo)
    path.write_text("new\n")

    content = _run([], git_repo)[0].content

    assert "ghp_example" not in content
    assert "[REDACTED]" in content


@pytest.mark.parametrize(
    "name", ["assets/app.min.js", "assets/style.min.css", "assets/app.js.map"]
)
def test_generated_asset_is_summary_only(git_repo, name):
    path = git_repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("old\n")
    _git("add", name, cwd=git_repo)
    _git("commit", "-qm", "add generated asset", cwd=git_repo)
    path.write_text("generated-noise\n")

    content = _run([], git_repo)[0].content

    assert name in content
    assert "generated-noise" not in content
    assert "```diff" not in content


def test_nested_workspace_includes_root_changes(git_repo):
    nested = git_repo / "src"
    nested.mkdir()
    (git_repo / "file.txt").write_text("root change\n")

    content = _run([], nested)[0].content

    assert "+root change" in content


def test_truncated_summary_discards_incomplete_quoted_path(git_repo, monkeypatch):
    from gptme.hooks import dirty_diff

    monkeypatch.setattr(
        dirty_diff,
        "_git_capture_bounded",
        lambda *a, **k: ('M\tfile.txt\nM\t"GITHUB_TOKEN=ghp_secret', True),
    )

    result = dirty_diff._get_dirty_summary(git_repo)
    assert result is not None
    summary, truncated = result

    assert summary == "M\tfile.txt"
    assert truncated


def test_truncated_summary_keeps_complete_final_entry(git_repo, monkeypatch):
    from gptme.hooks import dirty_diff

    monkeypatch.setattr(
        dirty_diff,
        "_git_capture_bounded",
        lambda *a, **k: ("M\tfile.txt\nM\tuv.lock\n", True),
    )

    result = dirty_diff._get_dirty_summary(git_repo)

    assert result == ("M\tfile.txt\nM\tuv.lock", True)


@pytest.mark.parametrize("fmt", ["jsonl", "toml"])
def test_hook_skips_conversation_started_without_workspace(git_repo, fmt):
    """The marker must survive the log, so a resume skips too (gptme/gptme#6641)."""
    from gptme.logmanager import Log
    from gptme.message import msgs_to_toml, toml_to_msgs
    from gptme.prompts.workspace import mark_no_workspace

    (git_repo / "file.txt").write_text("changed\n")
    marked = mark_no_workspace([Message("system", "identity")])
    if fmt == "jsonl":
        path = git_repo.parent / "conversation.jsonl"
        Log(marked).write_jsonl(path)
        reloaded = list(Log.read_jsonl(path).messages)
    else:
        reloaded = toml_to_msgs(msgs_to_toml(marked))

    assert _run(reloaded, git_repo) == []
    # Resume and TURN_PRE pass the history through the manager only.
    assert _run([], git_repo, manager=_FakeManager(reloaded, git_repo)) == []


def test_hook_checks_a_clean_tree_once_per_conversation(
    git_repo, tmp_path, monkeypatch
):
    """A clean result counts as checked: gptme's own later edit is not reported,
    and later turns run no git command."""
    from types import SimpleNamespace

    from gptme.hooks import dirty_diff

    manager = SimpleNamespace(workspace=git_repo, logdir=tmp_path / "conv", log=[])
    assert _run([], None, manager) == []

    calls: list[str] = []
    monkeypatch.setattr(
        dirty_diff, "_capture_dirty_summary", lambda ws: calls.append("summary")
    )
    monkeypatch.setattr(
        dirty_diff, "_capture_untracked", lambda ws: calls.append("untracked")
    )
    (git_repo / "file.txt").write_text("edited by gptme\n")
    assert _run([], None, manager) == []
    assert calls == []

    # Another conversation in the same workspace still sees the change.
    monkeypatch.undo()
    other = SimpleNamespace(workspace=git_repo, logdir=tmp_path / "other", log=[])
    assert "file.txt" in _run([], None, other)[0].content


def test_hook_rechecks_after_a_failed_git_run(git_repo, tmp_path, monkeypatch):
    """A timeout looks like a clean tree but proves nothing: the next turn asks
    git again and reports the changes once it answers."""
    from types import SimpleNamespace

    from gptme.hooks import dirty_diff

    (git_repo / "file.txt").write_text("changed\n")
    manager = SimpleNamespace(workspace=git_repo, logdir=tmp_path / "conv", log=[])

    real = dirty_diff._git_capture_bounded
    monkeypatch.setattr(dirty_diff, "_git_capture_bounded", lambda *a, **k: None)
    assert _run([], None, manager) == []

    monkeypatch.setattr(dirty_diff, "_git_capture_bounded", real)
    assert "file.txt" in _run([], None, manager)[0].content


def test_hook_does_not_cache_a_dirty_tree(git_repo, tmp_path):
    """A resumed conversation can drop the message the first call yielded; the
    next turn must report the changes again, not trust a cached key."""
    from types import SimpleNamespace

    (git_repo / "file.txt").write_text("changed\n")
    manager = SimpleNamespace(workspace=git_repo, logdir=tmp_path / "conv", log=[])

    assert "file.txt" in _run([], None, manager)[0].content
    assert "file.txt" in _run([], None, manager)[0].content


@pytest.mark.parametrize("init", [True, False], ids=["no-commit-yet", "not-a-repo"])
def test_hook_does_not_report_gptmes_own_file_in_a_new_project(tmp_path, init):
    """`git diff HEAD` fails without a commit; that is an answer, not a timeout."""
    from types import SimpleNamespace

    project = tmp_path / "project"
    project.mkdir()
    if init:
        subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    manager = SimpleNamespace(workspace=project, logdir=tmp_path / "conv", log=[])
    assert _run([], None, manager) == []

    if not init:
        subprocess.run(["git", "init", "-q"], cwd=project, check=True)
    (project / "main.py").write_text("print('written by gptme')\n")
    assert _run([], None, manager) == []


def test_hook_reports_files_staged_before_the_first_commit(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("1\n")
    subprocess.run(["git", "add", "a.py"], cwd=tmp_path, check=True)
    assert "a.py" in _run([], tmp_path)[0].content
