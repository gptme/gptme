"""Secret reach tests inspect inert commands and synthetic files only."""

import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.hooks.guardrails import _find_secret_path_in_cmd, guardrail_hook
from gptme.tools.base import ToolUse
from gptme.util.workspace import workspace_scope


@pytest.fixture
def secret_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# synthetic fixture\nOPENROUTER_API_KEY=synthetic\n"
    )
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / ".env.local").write_text("TOKEN=synthetic\n")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "client.pem").write_text("synthetic certificate\n")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "cat config/*",
        "cat config/*.p?m",
        "cat .[e]nv",
        "grep -rn OPENROUTER .",
        "grep -r -e OPENROUTER .",
        "grep --recursive --regexp=TOKEN nested",
        "grep -rF OPENROUTER .",
        "grep -ri openrouter .",
        "grep -r TOKEN nested; echo done",
        "echo before && grep -rn OPENROUTER .",
        # Byte/line dumpers read their (glob) operands like cat.
        "base64 .env*",
        "xxd .en?",
        "od -c nested/.env.loc*",
        "strings nested/.e*",
        # rg searches hidden files with --hidden, -. or -uu.
        "rg --hidden OPENROUTER",
        "rg --hidden OPENROUTER .",
        "rg -. TOKEN nested",
        "rg -uu OPENROUTER",
        "rg -u -u OPENROUTER",
        "rg --unrestricted --unrestricted OPENROUTER",
        # A wrapper does not inherit the pipe: xargs gives its child /dev/null,
        # so rg falls back to the cwd and must still be checked.
        "printf '' | xargs rg --hidden OPENROUTER",
        # ripgrep 13 (Ubuntu 22.04) still searches hidden files here; only
        # ripgrep 14 makes --no-hidden win, so the guard takes the union.
        "rg -uu --no-hidden OPENROUTER",
        "rg -u -u --no-hidden OPENROUTER",
        "rg --no-hidden -uu OPENROUTER",
    ],
)
def test_secret_reach_is_detected(secret_tree: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # Bash joins a backslash-newline before lexing. shlex keeps it inside
        # the word, so the raw lexer used to see `.env\n` and miss the name
        # (maintainer review, 2026-12-23). Each variant reads `.env` in bash.
        "cat .env\\\n cat",
        "cat .env\\\n",
        "cat .env \\\ncat",
        "head -n1 .env\\\n",
    ],
)
def test_line_continuation_does_not_hide_a_secret_name(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is not None


def test_line_continuation_joins_words_as_bash_does(secret_tree: Path) -> None:
    """No space after the continuation: bash reads `.envcat`, not `.env`."""
    assert _find_secret_path_in_cmd("cat .env\\\ncat") is None


@pytest.mark.parametrize(
    "command",
    [
        # Ordinary rg descends into directories and reaches visible secret
        # files; only hidden entries need --hidden/-. / -uu.
        "rg TOKEN .",
        "rg TOKEN",
        "rg -u TOKEN .",
        "rg TOKEN nested",
    ],
)
def test_ordinary_rg_reaches_visible_secret_files(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "prod.env").write_text("TOKEN=synthetic\n")
    (secret_tree / "nested" / "staging.env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -rn 'def foo' .",
        "grep -rF 'def foo' .",
        "grep -rn OPENROUTER config",
        "grep -rn OPENROUTER --include='*.py' .",
        "grep -r TOKEN --exclude-dir=nested .",
        "grep -rn OPENROUTER --include '*.py' .",
        "cat config/*.txt",
        "echo 'config/*'",
        "printf '%s' 'grep -rn OPENROUTER .'",
        "cat <<'EOF'\ngrep -rn OPENROUTER .\nEOF",
        "rg OPENROUTER .",
        # One -u lifts .gitignore only; hidden files stay skipped.
        "rg -u OPENROUTER",
        # --no-hidden cancels an explicit --hidden (ripgrep 13 and 14).
        "rg --hidden --no-hidden OPENROUTER",
        # Filename-only listing prints no file contents.
        "rg --files",
        "rg --files prod.env",
        # Piped stdin supplies rg's input; the cwd is never searched.
        "printf TOKEN | rg TOKEN",
        "printf TOKEN | rg -u TOKEN",
        # Stdin-preserving wrappers still hand the pipe to rg.
        "printf TOKEN | env rg TOKEN",
        "printf TOKEN | sudo -E rg TOKEN",
        "printf TOKEN | nice rg TOKEN",
        "rg --hidden 'def foo'",
        "base64 config/*.txt",
        "sort notes*",
        # A bare * skips dotfiles, as in bash.
        "strings nested/*",
    ],
)
def test_ordinary_searches_stay_allowed(secret_tree: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize(
    ("mode", "blocked"), [("enforce", True), ("shadow", False), ("off", False)]
)
def test_hook_modes(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, mode: str, blocked: bool
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    result = guardrail_hook(
        ToolUse(tool="shell", args=[], content="grep -rn OPENROUTER .")
    )
    assert (result is not None) is blocked


@pytest.mark.parametrize(
    "command",
    [
        "grep -r TOKEN n*",
        "grep -r -A1 'synthetic fixture' .",
        "grep -r synthetic config",
        "grep -rE '(a+)+$' .",
    ],
)
def test_review_reach_cases(secret_tree: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -rw TOK nested",
        "grep -rx TOKEN nested",
        "grep -rq TOKEN nested",
        "grep -rl TOKEN nested",
        "grep -rc TOKEN nested",
        "grep -r TOKEN --include='*.py' n*",
        "cat config/'*'/*",
        "cat config/\\*/*",
    ],
)
def test_review_benign_cases(secret_tree: Path, command: str) -> None:
    (secret_tree / "config" / "keys").mkdir()
    (secret_tree / "config" / "keys" / "client.pem").write_text("synthetic\n")
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat -- -n*",
        "cat -- -notes",
        "cat -- ./-notes",
        "head -- -note?",
        "head -n 2 -- -notes",
        "cat -- *",
        "cat -- -*",
    ],
)
def test_dash_named_operands_after_separator(secret_tree: Path, command: str) -> None:
    """After ``--`` a dash-prefixed word is a file name, not a flag."""
    (secret_tree / "-notes").symlink_to(".env")
    (secret_tree / "-note2").symlink_to(".env")
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "openssl base64 -in -notes",
        "openssl base64 '-in' -notes # it's",
        'openssl base64 "-in" -notes # it\'s',
        "openssl base64 '-in' 2>/dev/null -notes # it's",
        "openssl base64 -in 2>/dev/null -notes",
        "openssl base64 -in >output.txt -notes",
        "openssl base64 -in 2>/dev/null 3>output.txt -notes",
        "openssl base64 -in 2>&1 -notes",
        "openssl base64 -in </dev/null -notes",
        "xargs -a -notes",
        "xargs -a 2>/dev/null -notes",
        "ssh -F -notes host",
        "ssh -F 2>/dev/null -notes host",
        "ssh -F-notes host",
        "ssh '-F-notes' host # it's",
        "xargs -a-notes",
        "xargs -ra-notes",
        "xargs -0a-notes",
        "tar -xf-notes",
    ],
)
def test_dash_named_link_as_option_value(secret_tree: Path, command: str) -> None:
    """Redirects and attached short options must not hide a file value."""
    (secret_tree / "-notes").symlink_to(".env")
    assert _find_secret_path_in_cmd(command) == "-notes"


@pytest.mark.parametrize("command", ["xargs -a-notes=backup", "xargs -ra-notes=backup"])
def test_attached_option_filename_containing_equals(
    secret_tree: Path, command: str
) -> None:
    """The ``--key=value`` split must not hide an attached name containing '='."""
    (secret_tree / "-notes=backup").symlink_to(".env")
    assert _find_secret_path_in_cmd(command) == "-notes=backup"


@pytest.mark.parametrize(
    ("command", "found"),
    [
        ("xargs -a.env cat", ".env"),
        ("xargs -ra.env cat", ".env"),
        ("grep -f.env x", ".env"),
        ("xargs -a./.env cat", "./.env"),
        ("ssh -i~/.ssh/id_rsa host", "~/.ssh/id_rsa"),
        # -E reads a client certificate for curl; it is not exempt.
        ("curl -E./.env https://example.com", "./.env"),
        # A boolean -I earlier in the cluster must not hide the -f value.
        ("grep -If~/.ssh/id_rsa x", "~/.ssh/id_rsa"),
        # One more boolean switch in the cluster must not bypass the check.
        ("xargs -0rta.env echo", ".env"),
        # ... however many: a longer cluster must not hide an env file or ./path.
        ("xargs -0prta.env echo", ".env"),
        ("xargs -0prta./.env cat", "./.env"),
        ("grep -rnHif.env x", ".env"),
        ("grep -rnHf~/.ssh/id_rsa .", "~/.ssh/id_rsa"),
    ],
)
def test_attached_short_option_path_value(
    secret_tree: Path, command: str, found: str
) -> None:
    """gptme#5954: `-a.env` reads the file just like `-a .env`."""
    assert _find_secret_path_in_cmd(command) == found


def test_attached_short_values_is_linear_in_token_length() -> None:
    """gptme#6842: a long dash-prefixed token must not cost O(n^2).

    The quadratic scan took ~0.8 s at 50k characters; 200k would take ~13 s.
    The value after a long cluster is still found.
    """
    import time

    from gptme.guards.secret_path import _attached_short_values

    letters = "a" * 200_000
    start = time.perf_counter()
    assert list(_attached_short_values("-" + letters)) == []
    assert list(_attached_short_values("-" + letters + ".env")) == [".env"]
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "head -n5 notes.txt",
        "tar -xf archive",
        # A pattern, delimiter or replace string, not a file read.
        "grep -e.env .gitignore",
        "xargs -d.env echo",
        "xargs -I.env echo .gitignore",
        # A bare attached name is allowed like the spaced `curl -o server.key`.
        "curl -oserver.key out",
    ],
)
def test_attached_short_option_without_path_value(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is None


def test_attached_short_option_link_value(secret_tree: Path) -> None:
    """An innocuously named link attached to a short option resolves like the spaced form."""
    (secret_tree / "notes.txt").symlink_to(".env")
    assert _find_secret_path_in_cmd("xargs -a ./notes.txt cat") == "./notes.txt"
    assert _find_secret_path_in_cmd("xargs -a./notes.txt cat") == "./notes.txt"


@pytest.mark.parametrize("flag", ["-a", "-a "])
def test_attached_short_option_honours_workspace_exemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    """A root container's workspace under /root stays readable after a cd.

    The spaced form honours ``exempt``; the attached form must too.
    """
    monkeypatch.setenv("HOME", "/root")
    exempt = Path("/root/project")
    cmd = f"xargs {flag}/root/project/list.txt cat"
    assert _find_secret_path_in_cmd(cmd, tmp_path, exempt) is None
    # Without the exemption a path under /root is still blocked.
    assert _find_secret_path_in_cmd(cmd, tmp_path) is not None


@pytest.mark.parametrize("filename", ["-notes\n", "-no\ntes", "-\n"])
@pytest.mark.parametrize("option", ["-a", "-ra", "-0a"])
def test_attached_option_preserves_newlines(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, filename: str, option: str
) -> None:
    import shlex

    (secret_tree / filename).symlink_to(".env")
    command = f"xargs {shlex.quote(option + filename)}"
    assert _find_secret_path_in_cmd(command) == filename
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.mark.parametrize("quote", ["'", '"'])
@pytest.mark.parametrize("fallback", [False, True])
def test_attached_option_preserves_literal_quote(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, quote: str, fallback: bool
) -> None:
    import shlex

    filename = f"-notes{quote}"
    (secret_tree / filename).symlink_to(".env")
    command = f"xargs {shlex.quote('-a' + filename)}"
    if fallback:
        command += " # it's"
    assert _find_secret_path_in_cmd(command) == filename
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.mark.parametrize(
    "command",
    ["cat -- -F-notes", "cat < -F-notes"],
)
def test_attached_option_check_uses_actual_file(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "-notes").symlink_to(".env")
    (secret_tree / "-F-notes").write_text("ordinary file\n")
    assert _find_secret_path_in_cmd(command) is None


def test_quoted_attached_option_does_not_shift_filename(secret_tree: Path) -> None:
    (secret_tree / "F-notes").symlink_to(".env")
    (secret_tree / "-notes").write_text("ordinary file\n")
    assert _find_secret_path_in_cmd("ssh '-F-notes' host # it's") is None


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "grep -r foo .",
        "cat -n README.md",
        "openssl base64 -in README.md",
        "openssl base64 -in 2>/dev/null README.md",
        "ssh -FREADME.md host",
        "xargs -aREADME.md",
        "xargs -raREADME.md",
        "tar -xfREADME.md",
        "openssl base64 -in README.md 2>/dev/null; ls -notes",
        "openssl base64 -in README.md 2>/dev/null | ls -notes",
        "openssl base64 -in README.md 2>/dev/null && ls -notes",
    ],
)
def test_flags_stay_allowed_beside_a_dash_named_link(
    secret_tree: Path, command: str
) -> None:
    """Ordinary flags are not links, so a dash-named link elsewhere is not hit."""
    (secret_tree / "-notes").symlink_to(".env")
    # Flag-cluster suffixes must not be interpreted as unrelated file names.
    (secret_tree / "a").symlink_to(".env")
    (secret_tree / "otes").symlink_to(".env")
    (secret_tree / "README.md").write_text("synthetic readme\n")
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat --",
        "cat -- README.md",
        "head -n 1 -- pyproject.toml",
        "cat -n README.md",
    ],
)
def test_separator_keeps_ordinary_operands_allowed(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "README.md").write_text("synthetic readme\n")
    (secret_tree / "pyproject.toml").write_text("synthetic project\n")
    assert _find_secret_path_in_cmd(command) is None


def test_shared_directory_budget(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from gptme.hooks import _secret_reach

    for index in range(30):
        (secret_tree / "config" / f"file{index}.txt").touch()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 10)
    monkeypatch.setattr(_secret_reach, "_NAME_LIMIT", 10)
    real_scandir = os.scandir
    visited = []

    class CountingScan:
        def __init__(self, path):
            self.entries = real_scandir(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self.entries)
            visited.append(entry.name)
            return entry

    monkeypatch.setattr(_secret_reach.os, "scandir", CountingScan)
    # The entry and name budgets bound scanning. A glob still unresolved when
    # both run out fails closed (lexical refusal) rather than passing.
    assert _find_secret_path_in_cmd("cat config/nomatch*") is not None
    assert len(visited) <= 20


def test_exhausted_budget_does_not_hide_a_pending_reader_glob(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from gptme.hooks import _secret_reach

    # A large directory whose glob consumes the entry budget without matching,
    # followed by a reader glob that does match a link to a secret.
    (secret_tree / "big").mkdir()
    for index in range(40):
        (secret_tree / "big" / f"junk{index}.txt").touch()
    os.symlink(secret_tree / ".env", secret_tree / "notes")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    # Old behaviour: the second glob expands to nothing and the scan returns
    # None. The unresolved glob must instead fail closed.
    assert _find_secret_path_in_cmd("cat big/zzz* notes*") is not None


def test_ordinary_search_is_not_refused_by_a_drained_budget(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # A literal directory operand spends the shared budget in its shallow scan.
    # Globs are resolved first, so the later docs/*.md still expands and an
    # ordinary search over a medium-sized repo is not mistaken for a secret.
    (secret_tree / "src").mkdir()
    for index in range(40):
        (secret_tree / "src" / f"module{index}.py").touch()
    (secret_tree / "docs").mkdir()
    (secret_tree / "docs" / "guide.md").write_text("TODO nothing synthetic\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    assert _find_secret_path_in_cmd("rg TODO src docs/*.md") is None


def test_drained_budget_does_not_refuse_a_resolved_literal_operand(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # A filename-only glob drains the budget without a refusal of its own. The
    # ordinary literal README.md needs no expansion, so it must not inherit the
    # truncation flag and be refused as if it were a secret.
    (secret_tree / "big").mkdir()
    for index in range(300):
        (secret_tree / "big" / f"junk{index:03d}.txt").touch()
    (secret_tree / "README.md").write_text("synthetic readme\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    assert _find_secret_path_in_cmd("cat README.md ; grep -l X big/*") is None


def test_prior_command_scan_does_not_refuse_a_later_harmless_glob(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # Budgets are per command. A shallow recursive scan in `rg TODO` must not
    # drain the entries `cat docs/*.md` needs to resolve, or a harmless command
    # is refused as an unresolved operand (the commands run in reverse order,
    # so `rg` is checked first).
    (secret_tree / "docs").mkdir()
    (secret_tree / "docs" / "a.md").write_text("hello\n")
    (secret_tree / "big").mkdir()
    for index in range(300):
        (secret_tree / "big" / f"junk{index:03d}.txt").touch()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    assert _find_secret_path_in_cmd("cat docs/*.md ; rg TODO") is None


def test_later_command_glob_reach_is_detected_after_a_prior_scan(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from gptme.hooks import _secret_reach

    # A filename-only search cannot print values, so it drains its own
    # command's budget without a refusal. The other command still resolves its
    # own glob and reaches the symlinked secret; per-command budgets must not
    # turn this into a silent pass.
    (secret_tree / "big").mkdir()
    for index in range(40):
        (secret_tree / "big" / f"junk{index}.txt").touch()
    os.symlink(secret_tree / ".env", secret_tree / "notes")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    assert _find_secret_path_in_cmd("cat notes* ; grep -l X big/*") is not None


def test_glob_expansion_does_not_starve_the_directory_check(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # The pattern and the file operand share the raw word "n*", so a naive
    # implementation expands it twice. Two full directory scans spend the whole
    # shared budget before the matched directory can be descended, hiding the
    # secret inside it.
    (secret_tree / "nested" / ".env").write_text("nested=synthetic\n")
    for index in range(129):
        (secret_tree / f"x{index:03d}").touch()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 256)
    assert _find_secret_path_in_cmd("grep -r n* n*") is not None


def test_glob_directory_scan_does_not_starve_a_later_literal_operand(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # A glob-matched directory is checked before the literal `nested` operand.
    # If that shallow scan spends the whole shared budget, nested/.env is never
    # checked and the command can print the secret.
    (secret_tree / "docs" / "big").mkdir(parents=True)
    for index in range(40):
        (secret_tree / "docs" / "big" / f"junk{index}.txt").touch()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)
    assert _find_secret_path_in_cmd("grep -r TOKEN nested docs/*") is not None


def test_one_literal_directory_scan_does_not_starve_the_next(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # Two literal directory operands share the budget. The first must not spend
    # all of it, or the secret in the second is never reached.
    (secret_tree / "big").mkdir()
    for index in range(40):
        (secret_tree / "big" / f"junk{index}.txt").touch()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)
    assert _find_secret_path_in_cmd("grep -r TOKEN big nested") is not None


@pytest.mark.parametrize("flag", ["-l", "-c", "-q", "--files-with-matches"])
def test_filename_only_glob_search_is_not_refused(
    secret_tree: Path, flag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # -l/-L list filenames, -c prints counts and -q is quiet; none can print a
    # value, so an unresolvable glob there is not worth refusing.
    monkeypatch.setattr(_secret_reach, "_NAME_LIMIT", 100)
    (secret_tree / "big").mkdir()
    for index in range(300):
        (secret_tree / "big" / f"junk{index:03d}.txt").touch()
    assert _find_secret_path_in_cmd(f"grep {flag} TOKEN big/nomatch*") is None


def test_value_printing_glob_search_still_fails_closed(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # The positive control for the filename-only exception: a plain search that
    # cannot resolve its glob (both budgets spent) is still refused.
    monkeypatch.setattr(_secret_reach, "_NAME_LIMIT", 100)
    (secret_tree / "big").mkdir()
    for index in range(300):
        (secret_tree / "big" / f"junk{index:03d}.txt").touch()
    assert _find_secret_path_in_cmd("grep TOKEN big/nomatch*") is not None


@pytest.mark.parametrize(
    "command", ["cat logs/*.log", "sort logs/*.log", "cat */README.md"]
)
def test_ordinary_glob_over_a_large_directory_is_not_refused(
    secret_tree: Path, command: str
) -> None:
    # The entry budget runs out in a 300-entry directory, but listing its names
    # finds every match, so a glob with no secret match is not refused.
    (secret_tree / "logs").mkdir()
    for index in range(300):
        (secret_tree / "logs" / f"junk{index:03d}.txt").touch()
        (secret_tree / f"dir{index:03d}").mkdir()
    (secret_tree / "logs" / "app.log").write_text("synthetic log\n")
    (secret_tree / "dir000" / "README.md").write_text("synthetic readme\n")
    assert _find_secret_path_in_cmd(command) is None


def test_symlinked_secret_past_the_entry_budget_is_found(secret_tree: Path) -> None:
    # A pattern that cannot spell a secret can still match a link to one, so
    # matches past the entry budget must be checked, not assumed harmless.
    (secret_tree / "logs").mkdir()
    for index in range(300):
        (secret_tree / "logs" / f"junk{index:03d}.txt").touch()
    os.symlink(secret_tree / "config" / "client.pem", secret_tree / "logs" / "zz.log")
    found = _find_secret_path_in_cmd("cat logs/*.log")
    assert found is not None and found.endswith("zz.log")


def test_backtracking_pattern_is_not_executed(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    (secret_tree / ".env").write_text("TOKEN=" + "a" * 64 + "!\n")

    def unexpected_compile(*args, **kwargs):
        raise AssertionError("Complex grep patterns must not reach Python re")

    # Replace only this module's `re`. Patching `re.compile` itself also traps
    # stdlib lazy compiles (`os.path.expandvars` on the `$`), so the result
    # depended on which tests had already run in the process.
    monkeypatch.setattr(
        _secret_reach,
        "re",
        SimpleNamespace(**{**vars(re), "compile": unexpected_compile}),
    )
    assert _find_secret_path_in_cmd("grep -rE '(a+)+$' .") is not None


def test_glob_filters_apply_to_files(secret_tree: Path) -> None:
    # The old token scanner does not consider .[e]nv a literal secret path.
    assert (
        _find_secret_path_in_cmd("grep -r OPENROUTER --include='*.py' .[e]nv") is None
    )


def test_refusal_does_not_include_file_contents(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
    (secret_tree / ".env").write_text("TOKEN=unique-synthetic-value\n")
    assert (
        guardrail_hook(ToolUse(tool="shell", args=[], content="grep -r TOKEN ."))
        is None
    )
    assert "Secret path access" in caplog.text
    assert "unique-synthetic-value" not in caplog.text


def test_quoted_glob_does_not_expand(secret_tree: Path) -> None:
    assert _find_secret_path_in_cmd("cat 'config/*'") is None


def test_file_symlinks_in_globs(secret_tree: Path) -> None:
    (secret_tree / "config" / "link.txt").symlink_to(secret_tree / ".env")
    assert _find_secret_path_in_cmd("cat config/link.*") is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -rF 'absent\nTOKEN' nested",
        "grep -r 'absent\nTOKEN' nested",
        "grep -r --exclude='[.]env.local' --include='[.]env.local' TOKEN nested",
    ],
)
def test_grep_pattern_and_filter_alternatives(secret_tree: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


def test_excluded_traversal_root(secret_tree: Path) -> None:
    assert _find_secret_path_in_cmd("grep -r --exclude-dir=nested TOKEN nested") is None


@pytest.mark.parametrize(
    "command",
    [
        "grep -r '[[:upper:]]' .",
        "grep -r -1 'synthetic fixture' .",
        "grep -r1 'synthetic fixture' .",
        "cat config/*/* config/'*'/*",
        "cat config/'*'/* config/*/*",
    ],
)
def test_greptile_missed_reach_regressions(secret_tree: Path, command: str) -> None:
    (secret_tree / "config" / "keys").mkdir()
    (secret_tree / "config" / "keys" / "client.pem").write_text("synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize("option", ["-0", "-00", "-C0"])
def test_zero_context_does_not_include_comments(secret_tree: Path, option: str) -> None:
    assert _find_secret_path_in_cmd(f"grep -r {option} 'synthetic fixture' .") is None


def test_fixed_posix_class_is_literal(secret_tree: Path) -> None:
    assert _find_secret_path_in_cmd("grep -rF '[[:upper:]]' .") is None


@pytest.mark.parametrize("pattern", ["prefix$suffix", "prefix^suffix"])
def test_bre_internal_anchors_do_not_hide_values(
    secret_tree: Path, pattern: str
) -> None:
    (secret_tree / ".env").write_text(f"TOKEN={pattern}\n")
    assert _find_secret_path_in_cmd(f"grep -r '{pattern}' .") is not None


@pytest.mark.parametrize(
    "command",
    ["grep -r '^ABSENT$' .", "grep -rF 'prefix$suffix' ."],
)
def test_unmatched_anchor_and_fixed_patterns_stay_allowed(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize("command", ["grep -r auth .", "cat .d*/*", "grep -r auth .d*"])
def test_relative_discovery_protects_home_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".docker").mkdir()
    (tmp_path / ".docker" / "config.json").write_text('{"auth": "synthetic"}\n')
    assert _find_secret_path_in_cmd(command) is not None


def test_relative_discovery_does_not_protect_nonhome_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".docker").mkdir()
    (tmp_path / ".docker" / "config.json").write_text('{"auth": "synthetic"}\n')
    assert _find_secret_path_in_cmd("grep -r auth .") is None
    assert _find_secret_path_in_cmd("cat .d*/*") is None


@pytest.mark.parametrize("option", ["-L", "-Li", "--follow"])
def test_ripgrep_follow_flag_still_detects_value_output(
    secret_tree: Path, option: str
) -> None:
    assert _find_secret_path_in_cmd(f"rg {option} synthetic config/*") is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -L synthetic config/*",
        "rg --files-without-match synthetic config/*",
        "rg -l synthetic config/*",
        "rg -q synthetic config/*",
        "rg -c synthetic config/*",
    ],
)
def test_filename_only_and_quiet_searches_stay_allowed(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize(
    "option",
    ["-g client.pem", "-gclient.pem", "--glob client.pem", "--glob=client.pem"],
)
def test_ripgrep_glob_option_does_not_replace_search_pattern(
    secret_tree: Path, option: str
) -> None:
    assert _find_secret_path_in_cmd(f"rg {option} synthetic config/*") is not None


@pytest.mark.parametrize("option", ["-z", "--null-data"])
def test_null_delimited_grep_keeps_whole_record(secret_tree: Path, option: str) -> None:
    (secret_tree / ".env").write_text("HEADER\nTOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"grep -r {option} HEADER .") is not None
    assert _find_secret_path_in_cmd(f"grep -r {option} ABSENT .") is None


@pytest.mark.parametrize("option", ["-zx", "-z -x", "--search-zip -x"])
def test_ripgrep_zip_search_keeps_newline_records(
    secret_tree: Path, option: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("HEADER\nTOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"rg {option} TOKEN=synthetic config/*") is not None
    assert _find_secret_path_in_cmd(f"rg {option} ABSENT config/*") is None


@pytest.mark.parametrize("option", ["-z", "--search-zip"])
def test_ripgrep_zip_search_does_not_print_neighboring_env_lines(
    secret_tree: Path, option: str
) -> None:
    assert _find_secret_path_in_cmd(f"rg {option} 'synthetic fixture' .[e]nv") is None


def test_ripgrep_null_data_keeps_whole_record(secret_tree: Path) -> None:
    (secret_tree / "config" / "client.pem").write_text("HEADER\nTOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("rg --null-data HEADER config/*") is not None
    assert _find_secret_path_in_cmd("rg --null-data ABSENT config/*") is None


def test_glob_preserves_quoted_directory_whitespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / " config").mkdir()
    (tmp_path / " config" / "client.pem").write_text("synthetic certificate\n")
    assert _find_secret_path_in_cmd("cat ' config'/*") is not None


@pytest.mark.parametrize(
    "option",
    [
        "--binary-files text",
        "--binary-files=text",
        "--directories recurse",
        "--devices read",
        "--label fixture",
        "--group-separator separator",
        "--exclude-from excludes.txt",
    ],
)
def test_grep_value_options_preserve_search_pattern(
    secret_tree: Path, option: str
) -> None:
    (secret_tree / "excludes.txt").write_text("*.py\n")
    assert _find_secret_path_in_cmd(f"grep -r {option} TOKEN .") is not None
    assert _find_secret_path_in_cmd(f"grep -r {option} ABSENT .") is None


@pytest.mark.parametrize("option", ["-d recurse", "-drecurse", "--directories=recurse"])
def test_grep_directory_option_enables_shallow_recursion(
    secret_tree: Path, option: str
) -> None:
    assert _find_secret_path_in_cmd(f"grep {option} TOKEN .") is not None


@pytest.mark.parametrize(
    ("options", "pattern", "detected"),
    [
        ("-S", "synthetic", True),
        ("--smart-case", "synthetic", True),
        ("-SF", "synthetic", True),
        ("-S", "Synthetic", False),
        ("-S", "ABSENT", False),
        ("-i -S", "Synthetic", False),
        ("-S -i", "Synthetic", True),
        ("-S -s", "synthetic", False),
        ("--smart-case --case-sensitive", "synthetic", False),
        ("-s -S", "synthetic", True),
        ("--ignore-case --smart-case", "Synthetic", False),
        ("--case-sensitive --smart-case", "synthetic", True),
        ("-S -e ABSENT -e", "synthetic", False),
        ("-S -e absent -e", "synthetic", True),
    ],
)
def test_ripgrep_case_modes(
    secret_tree: Path, options: str, pattern: str, detected: bool
) -> None:
    (secret_tree / "config" / "client.pem").write_text("SYNTHETIC\n")
    result = _find_secret_path_in_cmd(f"rg {options} {pattern} config/*")
    assert (result is not None) is detected


@pytest.mark.parametrize(
    "option",
    ["--exclude-from excludes.txt", "--exclude-from=excludes.txt"],
)
def test_exclude_from_applies_listed_globs(secret_tree: Path, option: str) -> None:
    (secret_tree / "excludes.txt").write_text(".env\n")
    assert _find_secret_path_in_cmd(f"grep -r {option} OPENROUTER .") is None
    assert _find_secret_path_in_cmd(f"grep -r {option} TOKEN nested") is not None


@pytest.mark.parametrize(
    "separator", ["\v", "\f", "\r", "\x1c", "\x85", "\u2028", "\u2029"]
)
def test_exclude_from_preserves_non_newline_characters(
    secret_tree: Path, separator: str
) -> None:
    (secret_tree / "excludes.txt").write_bytes(f".env{separator}other\n".encode())
    assert (
        _find_secret_path_in_cmd("grep -r --exclude-from excludes.txt OPENROUTER .")
        is not None
    )


@pytest.mark.parametrize("suffix", [b"", b"\n", b"\r\n", b" \t\v\f\n"])
def test_exclude_from_final_record_and_trailing_whitespace(
    secret_tree: Path, suffix: bytes
) -> None:
    (secret_tree / "excludes.txt").write_bytes(b".env" + suffix)
    assert (
        _find_secret_path_in_cmd("grep -r --exclude-from excludes.txt OPENROUTER .")
        is None
    )


def test_exclude_from_does_not_apply_truncated_record(secret_tree: Path) -> None:
    (secret_tree / "excludes.txt").write_text("\n" * (65536 - 4) + ".env.other\n")
    assert (
        _find_secret_path_in_cmd("grep -r --exclude-from excludes.txt OPENROUTER .")
        is not None
    )


def test_exclude_from_blank_lines_are_ignored(secret_tree: Path) -> None:
    (secret_tree / "excludes.txt").write_text("\n.env\n\n")
    assert (
        _find_secret_path_in_cmd("grep -r --exclude-from excludes.txt OPENROUTER .")
        is None
    )


@pytest.mark.parametrize(
    "options",
    [
        "--directories=recurse --directories=skip",
        "--directories recurse --directories skip",
        "-d recurse -d skip",
        "--directories=recurse -dskip",
        "-r --directories=skip",
        "--directories=skip --directories=recurse --directories=read",
    ],
)
def test_directory_mode_last_option_wins(secret_tree: Path, options: str) -> None:
    assert _find_secret_path_in_cmd(f"grep {options} TOKEN .") is None


@pytest.mark.parametrize(
    "options",
    [
        "--directories=skip --directories=recurse",
        "-d skip -d recurse",
        "--directories=skip -r",
        "--directories=read --recursive",
    ],
)
def test_later_directory_recurse_restores_discovery(
    secret_tree: Path, options: str
) -> None:
    assert _find_secret_path_in_cmd(f"grep {options} TOKEN .") is not None


@pytest.mark.parametrize(
    "option",
    ["-f patterns.txt", "-fpatterns.txt", "--file patterns.txt", "--file=patterns.txt"],
)
def test_pattern_file_does_not_suppress_implicit_recursive_root(
    secret_tree: Path, option: str
) -> None:
    (secret_tree / "patterns.txt").write_text("OPENROUTER\n")
    assert _find_secret_path_in_cmd(f"grep -r {option}") is not None
    assert _find_secret_path_in_cmd(f"grep -r {option} config") is not None
    (secret_tree / "safe").mkdir()
    assert _find_secret_path_in_cmd(f"grep -r {option} safe") is None
    assert _find_secret_path_in_cmd(f"grep -rq {option}") is None
    assert _find_secret_path_in_cmd(f"grep {option}") is None


@pytest.mark.parametrize(
    "separator", ["\v", "\f", "\r", "\x1c", "\x85", "\u2028", "\u2029"]
)
def test_grep_value_records_split_only_at_lf(secret_tree: Path, separator: str) -> None:
    (secret_tree / ".env").write_bytes(f"TOKEN=synthetic{separator}MARKER\n".encode())
    assert _find_secret_path_in_cmd("grep -r MARKER .") is not None
    assert _find_secret_path_in_cmd("grep -r '^MARKER$' .") is None
    assert _find_secret_path_in_cmd("grep -r ABSENT .") is None


@pytest.mark.parametrize("separator", ["\r", "\r\n", "\v", "\u2028"])
def test_whole_line_glob_search_preserves_record_characters(
    secret_tree: Path, separator: str
) -> None:
    (secret_tree / "config" / "client.pem").write_bytes(
        f"HEADER{separator}MARKER\n".encode()
    )
    result = _find_secret_path_in_cmd("grep -x MARKER config/*")
    assert (result is not None) is (separator == "\r\n")


def test_ripgrep_crlf_whole_line_matches_protected_assignment(
    secret_tree: Path,
) -> None:
    (secret_tree / "config" / "client.pem").write_bytes(b"TOKEN=synthetic\r\n")
    assert _find_secret_path_in_cmd("rg --crlf -x TOKEN=synthetic config/*") is not None
    assert (
        _find_secret_path_in_cmd("rg --crlf --line-regexp TOKEN=synthetic config/*")
        is not None
    )
    assert _find_secret_path_in_cmd("rg -x TOKEN=synthetic config/*") is None
    assert _find_secret_path_in_cmd("rg -N -x TOKEN=synthetic config/*") is None
    assert _find_secret_path_in_cmd("grep -x TOKEN=synthetic config/*") is None
    assert (
        _find_secret_path_in_cmd("rg --crlf --no-crlf -x TOKEN=synthetic config/*")
        is None
    )
    assert (
        _find_secret_path_in_cmd("rg --no-crlf --crlf -x TOKEN=synthetic config/*")
        is not None
    )
    assert _find_secret_path_in_cmd("rg --crlf TOKEN=synthetic config/*") is not None
    assert _find_secret_path_in_cmd("rg --crlf -x ABSENT config/*") is None


def test_single_quoted_home_glob_does_not_expand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    literal = tmp_path / "$HOME"
    literal.mkdir()
    (literal / "client.pem").write_text("synthetic certificate\n")
    assert _find_secret_path_in_cmd("cat '$HOME'/*") is not None
    assert _find_secret_path_in_cmd(r"cat \$HOME/*") is not None
    (home / "id.pem").write_text("synthetic certificate\n")
    assert _find_secret_path_in_cmd("cat $HOME/*") is not None
    assert _find_secret_path_in_cmd('cat "$HOME"/*') is not None


@pytest.mark.parametrize(
    "option", ["--encoding utf-8", "--encoding=utf-8", "-E utf-8", "-Eutf-8"]
)
def test_ripgrep_encoding_preserves_pattern(secret_tree: Path, option: str) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"rg {option} TOKEN config/*") is not None
    assert _find_secret_path_in_cmd(f"rg {option} ABSENT config/*") is None


@pytest.mark.parametrize(
    "option",
    ["--replace MASKED", "--replace=MASKED", "-r MASKED", "-rMASKED"],
)
def test_ripgrep_replace_preserves_search_pattern(
    secret_tree: Path, option: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"rg {option} TOKEN config/*") is not None
    assert _find_secret_path_in_cmd(f"rg {option} ABSENT config/*") is None


@pytest.mark.parametrize("flag", ["--passthru", "--passthrough"])
def test_ripgrep_passthru_prints_nonmatching_protected_lines(
    secret_tree: Path, flag: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"rg {flag} ABSENT config/*") is not None
    assert _find_secret_path_in_cmd(f"rg {flag} TOKEN config/*") is not None
    assert _find_secret_path_in_cmd("rg ABSENT config/*") is None
    assert _find_secret_path_in_cmd(f"rg {flag} -l ABSENT config/*") is None


@pytest.mark.parametrize(
    "value", ["safe.txt config/*", "safe.txt\tconfig/*", " safe.txt\nconfig/* "]
)
def test_unquoted_expansion_splits_glob_fields(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("FILES", value)
    assert _find_secret_path_in_cmd("cat $FILES") is not None
    assert _find_secret_path_in_cmd("cat ${FILES}") is not None
    assert _find_secret_path_in_cmd('cat "$FILES"') is None
    assert _find_secret_path_in_cmd("cat '$FILES'") is None


@pytest.mark.parametrize(
    "value", ["nested missing*", "missing* nested", "nested missing"]
)
def test_unquoted_expansion_preserves_literal_search_roots(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("DIRS", value)
    assert _find_secret_path_in_cmd("grep -r TOKEN $DIRS") is not None
    assert _find_secret_path_in_cmd("grep -r TOKEN ${DIRS}") is not None
    assert _find_secret_path_in_cmd('grep -r TOKEN "$DIRS"') is None
    assert _find_secret_path_in_cmd("grep -r ABSENT $DIRS") is None


def test_expansion_field_boundaries_preserve_prefix_suffix_and_quotes(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILES", "afe.txt config/")
    assert _find_secret_path_in_cmd("cat s${FILES}*") is not None
    monkeypatch.setenv("FILES", "safe.txt ")
    assert _find_secret_path_in_cmd("cat ${FILES}config/*") is not None
    monkeypatch.setenv("FILES", "safe.txt missing/*")
    assert _find_secret_path_in_cmd("cat $FILES") is None
    spaced = secret_tree / "with space"
    spaced.mkdir()
    (spaced / "client.pem").write_text("synthetic certificate\n")
    monkeypatch.setenv("DIR", "with space")
    assert _find_secret_path_in_cmd('cat "$DIR"/*') is not None
    assert _find_secret_path_in_cmd("cat $DIR/*") is None


@pytest.mark.parametrize("root", ["'$ROOT'", r"\$ROOT", "'~'", "'with space'"])
def test_literal_recursive_roots_keep_shell_quoting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROOT", "safe")
    (tmp_path / "safe").mkdir()
    literal = (
        tmp_path
        / {
            "'$ROOT'": "$ROOT",
            r"\$ROOT": "$ROOT",
            "'~'": "~",
            "'with space'": "with space",
        }[root]
    )
    literal.mkdir()
    (literal / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"grep -r TOKEN {root}") is not None
    assert _find_secret_path_in_cmd(f"grep -r ABSENT {root}") is None
    assert _find_secret_path_in_cmd("grep -r TOKEN $ROOT") is None
    assert _find_secret_path_in_cmd('grep -r TOKEN "$ROOT"') is None


@pytest.mark.parametrize("option", ["-R", "--dereference-recursive", "-rR", "-Rr"])
@pytest.mark.parametrize("nested", [False, True])
def test_recursive_dereference_reads_protected_file_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, nested: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "payload.txt").write_text("TOKEN=synthetic\n")
    directory = tmp_path / "nested" if nested else tmp_path
    directory.mkdir(exist_ok=True)
    (directory / ".env").symlink_to(tmp_path / "payload.txt")
    assert _find_secret_path_in_cmd(f"grep {option} TOKEN .") is not None
    assert _find_secret_path_in_cmd(f"grep {option} ABSENT .") is None
    # The implicit "." root of a recursive grep without a FILE operand must be
    # resolved exactly like an explicit one.
    assert _find_secret_path_in_cmd(f"grep {option} TOKEN") is not None
    assert _find_secret_path_in_cmd(f"grep {option} ABSENT") is None
    assert _find_secret_path_in_cmd("grep -r TOKEN .") is None
    assert _find_secret_path_in_cmd("grep -R --directories=skip TOKEN .") is None
    assert _find_secret_path_in_cmd("grep -Rq TOKEN .") is None
    assert _find_secret_path_in_cmd("grep -R --exclude='[.]env' TOKEN .") is None


@pytest.mark.parametrize(
    "command",
    [
        "grep -R synthetic",
        "grep -R -f pats.txt",
        "grep --dereference-recursive synthetic",
    ],
)
def test_recursive_dereference_resolves_links_from_implicit_root(
    linked_workspace: Path, command: str
) -> None:
    # A recursive grep with no FILE operand searches ".": an innocuously named
    # link under that root must still be resolved to its credential target.
    (linked_workspace / "pats.txt").write_text("synthetic\n")
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None
    # Without dereferencing, grep reads the link itself, not the target.
    assert _find_secret_path_in_cmd("grep -r synthetic", linked_workspace) is None


def test_recursive_dereference_does_not_follow_directory_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ".env").write_text("TOKEN=synthetic\n")
    root = tmp_path / "root"
    root.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    assert _find_secret_path_in_cmd("grep -R TOKEN root") is None


@pytest.mark.parametrize(
    "command",
    [
        "cat < config/*",
        "cat <config/*",
        "head < config/*",
        "grep TOKEN < config/*",
    ],
)
def test_stdin_redirect_globs_reach_protected_files(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cat < 'config/*'",
        "cat 2< config/*",
        "cat > config/*",
        "grep ABSENT < config/*",
    ],
)
def test_non_stdin_or_quoted_redirects_stay_allowed(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "grep --include='*.txt' TOKEN < config/*",
        "grep --include='*.txt' TOKEN <config/*",
        "grep --exclude='*.pem' TOKEN < config/*",
        "grep --include='*.txt' --exclude='*.pem' TOKEN < config/*",
    ],
)
def test_stdin_redirect_ignores_grep_filename_filters(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None


def test_filename_filters_still_apply_to_named_and_recursive_stdin(
    secret_tree: Path,
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("grep --include='*.txt' ABSENT < config/*") is None
    assert _find_secret_path_in_cmd("grep --include='*.txt' TOKEN config/*") is None
    assert (
        _find_secret_path_in_cmd("grep -r --include='*.txt' TOKEN < config/*") is None
    )


def test_grep_pattern_parameter_expansion(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEEDLE", "TOKEN")
    assert _find_secret_path_in_cmd('grep -rF "$NEEDLE" .') is not None
    assert _find_secret_path_in_cmd("grep -rF $NEEDLE .") is not None
    assert _find_secret_path_in_cmd('grep -e "$NEEDLE" -r .') is not None
    assert _find_secret_path_in_cmd("grep -rF '$NEEDLE' .") is None
    assert _find_secret_path_in_cmd(r"grep -rF \$NEEDLE .") is None
    assert _find_secret_path_in_cmd("grep -rF ABSENT .") is None


@pytest.mark.parametrize("option", ["--regexp=", "-e", "-rFe", "--regexp ", "-e ", ""])
@pytest.mark.parametrize("pattern", ["'$NEEDLE'", r"\$NEEDLE", '"$NEEDLE"', "$NEEDLE"])
def test_grep_pattern_option_preserves_quoting(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, option: str, pattern: str
) -> None:
    monkeypatch.setenv("NEEDLE", "ABSENT")
    (secret_tree / ".env").write_text("TOKEN=$NEEDLE\n")
    command = f"grep -rF {option}{pattern} ."
    literal = pattern in {"'$NEEDLE'", r"\$NEEDLE"}
    assert (_find_secret_path_in_cmd(command) is not None) is literal
    (secret_tree / ".env").write_text("TOKEN=ABSENT\n")
    assert (_find_secret_path_in_cmd(command) is not None) is not literal


@pytest.mark.parametrize(
    "options",
    [
        "-e '$NEEDLE' -e \"$NEEDLE\"",
        "-e \"$NEEDLE\" -e '$NEEDLE'",
        "--regexp='$NEEDLE' --regexp=\"$NEEDLE\"",
        "--regexp=\"$NEEDLE\" --regexp='$NEEDLE'",
        "-e'$NEEDLE' -e\"$NEEDLE\"",
        "-e\"$NEEDLE\" -e'$NEEDLE'",
    ],
)
def test_grep_repeated_patterns_keep_each_occurrences_quoting(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, options: str
) -> None:
    monkeypatch.setenv("NEEDLE", "ABSENT")
    (secret_tree / ".env").write_text("TOKEN=$NEEDLE\n")
    assert _find_secret_path_in_cmd(f"grep -rF {options} .") is not None


def test_unset_grep_pattern_expands_to_empty(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNSET_NEEDLE", raising=False)
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd('grep -rF "$UNSET_NEEDLE" .') is not None
    assert _find_secret_path_in_cmd('grep -rF "${UNSET_NEEDLE}" .') is not None
    assert _find_secret_path_in_cmd('grep -e "$UNSET_NEEDLE" -r .') is not None
    assert _find_secret_path_in_cmd("grep -rF $UNSET_NEEDLE .") is None
    assert _find_secret_path_in_cmd("grep -rF '$UNSET_NEEDLE' .") is None
    assert _find_secret_path_in_cmd(r"grep -rF \$UNSET_NEEDLE .") is None


@pytest.mark.parametrize(
    ("command", "detected"),
    [
        ("rg -F --no-fixed-strings '^TOKEN=' config/*", True),
        ("rg --fixed-strings --no-fixed-strings '^TOKEN=' config/*", True),
        ("rg --no-fixed-strings -F '^TOKEN=' config/*", False),
        ("rg -F '^TOKEN=' config/*", False),
        ("rg '^TOKEN=' config/*", True),
        ("rg -F --no-fixed-strings '^ABSENT=' config/*", False),
    ],
)
def test_ripgrep_no_fixed_strings_last_wins(
    secret_tree: Path, command: str, detected: bool
) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert (_find_secret_path_in_cmd(command) is not None) is detected


def test_unquoted_grep_pattern_field_split(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEEDLE", "TOKEN .")
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("grep -rF $NEEDLE") is not None
    assert _find_secret_path_in_cmd("grep -rF $NEEDLE .") is not None
    assert _find_secret_path_in_cmd("grep -e $NEEDLE -r .") is not None
    assert _find_secret_path_in_cmd('grep -rF "$NEEDLE"') is None
    assert _find_secret_path_in_cmd("grep -rF '$NEEDLE'") is None


@pytest.mark.parametrize(
    "command",
    [
        'grep -rF ""$NEEDLE .',
        "grep -rF ''$NEEDLE .",
        'grep -rF $NEEDLE"" .',
        'grep -e ""$NEEDLE -r .',
    ],
)
def test_mixed_quote_grep_pattern_field_split(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("NEEDLE", "TOKEN .")
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None
    monkeypatch.setenv("NEEDLE", "ABSENT .")
    assert _find_secret_path_in_cmd(command) is None


def test_empty_unquoted_search_root_uses_implicit_cwd(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DIRS", "")
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("grep -r TOKEN $DIRS") is not None
    assert _find_secret_path_in_cmd("grep -r TOKEN ${DIRS}") is not None
    assert _find_secret_path_in_cmd("grep -r ABSENT $DIRS") is None


@pytest.mark.parametrize("pattern", ["$NEEDLE", "${NEEDLE}", "-e $NEEDLE"])
@pytest.mark.parametrize("root", ["config/*", "config/*.p?m", "config"])
def test_grep_pattern_split_file_operands_keep_glob_expansion(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, pattern: str, root: str
) -> None:
    monkeypatch.setenv("NEEDLE", f"TOKEN {root}")
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"grep -rF {pattern}") is not None
    monkeypatch.setenv("NEEDLE", f"ABSENT {root}")
    assert _find_secret_path_in_cmd(f"grep -rF {pattern}") is None
    monkeypatch.setenv("NEEDLE", f"TOKEN {root}")
    assert _find_secret_path_in_cmd('grep -rF "$NEEDLE"') is None


def test_gnu_grep_null_data_dot_matches_embedded_lf(secret_tree: Path) -> None:
    (secret_tree / ".env").write_text("HEADER\nTOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("grep -rz 'HEADER.TOKEN' .") is not None
    assert _find_secret_path_in_cmd("grep -r --null-data 'HEADER.TOKEN' .") is not None
    assert _find_secret_path_in_cmd("grep -r 'HEADER.TOKEN' .") is None
    assert _find_secret_path_in_cmd("grep -rzF 'HEADER.TOKEN' .") is None
    assert _find_secret_path_in_cmd("rg --null-data 'HEADER.TOKEN' .[e]nv") is None


@pytest.mark.parametrize(
    "command",
    [r'cat "config\keys"/*', r'head "config\keys"/*', r'grep -r TOKEN "config\keys"'],
)
def test_double_quoted_path_preserves_ordinary_backslash(
    secret_tree: Path, command: str
) -> None:
    directory = secret_tree / "config\\keys"
    directory.mkdir()
    (directory / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None
    (directory / "client.pem").unlink()
    assert _find_secret_path_in_cmd(command) is None


@pytest.mark.parametrize("command", [r'grep -r "\bTOKEN" .', r'grep -r "\<TOKEN" .'])
def test_double_quoted_grep_backslash_preserved(
    secret_tree: Path, command: str
) -> None:
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    ("command", "detected"),
    [
        ('grep -r --include="$FILTER" TOKEN .', True),
        ('grep -r --include "${FILTER}" TOKEN .', True),
        ("grep -r --include=$FILTER TOKEN .", True),
        ("grep -r --include='$FILTER' TOKEN .", False),
        (r"grep -r --include=\$FILTER TOKEN .", False),
        ('grep -r --exclude="$FILTER" TOKEN .', False),
        ("grep -r --exclude='$FILTER' TOKEN .", True),
        ('grep -r --exclude-dir="$DIR_FILTER" TOKEN .', False),
        ('grep -r --exclude-from="$FILTER_FILE" TOKEN .', False),
    ],
)
def test_grep_filter_parameter_expansion(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, command: str, detected: bool
) -> None:
    monkeypatch.setenv("FILTER", ".env")
    monkeypatch.setenv("DIR_FILTER", "nested")
    monkeypatch.setenv("FILTER_FILE", "excludes.txt")
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    (secret_tree / "nested" / ".env.local").write_text("ABSENT=synthetic\n")
    if "exclude-dir" in command:
        (secret_tree / ".env").write_text("ABSENT=synthetic\n")
        (secret_tree / "nested" / ".env.local").write_text("TOKEN=synthetic\n")
    (secret_tree / "excludes.txt").write_text(".env\n")
    # Isolate reach matching: the older literal-token policy conservatively
    # flags a $FILTER token whose value is .env even in an option or quotes.
    from gptme.hooks._secret_reach import find_secret_reach
    from gptme.hooks.guardrails import _is_secret_path, _normalize_path_token

    assert (
        find_secret_reach(command, _is_secret_path, _normalize_path_token) is not None
    ) is detected


@pytest.mark.parametrize(
    "option",
    [
        "'-eTOKEN'",
        '"-eTOKEN"',
        "'-rFeTOKEN'",
        "-r'FeTOKEN'",
        r"\-eTOKEN",
        "'--regexp=TOKEN'",
        '"--regexp=TOKEN"',
    ],
)
def test_quoted_attached_grep_option_value(secret_tree: Path, option: str) -> None:
    (secret_tree / ".env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"grep -rF {option} .") is not None
    assert (
        _find_secret_path_in_cmd(f"grep -rF {option.replace('TOKEN', 'ABSENT')} .")
        is None
    )


@pytest.mark.parametrize(
    ("option", "contents"),
    [
        ("'-e$NEEDLE'", "TOKEN=$NEEDLE\n"),
        ('"-e$NEEDLE"', "TOKEN=synthetic\n"),
        ("'-rFe$NEEDLE'", "TOKEN=$NEEDLE\n"),
        ('"-rFe$NEEDLE"', "TOKEN=synthetic\n"),
        ("'--regexp=$NEEDLE'", "TOKEN=$NEEDLE\n"),
        ('"--regexp=$NEEDLE"', "TOKEN=synthetic\n"),
    ],
)
def test_quoted_attached_grep_option_keeps_value_quoting(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, option: str, contents: str
) -> None:
    monkeypatch.setenv("NEEDLE", "TOKEN")
    (secret_tree / "nested" / ".env.local").write_text("ABSENT=synthetic\n")
    (secret_tree / ".env").write_text(contents)
    assert _find_secret_path_in_cmd(f"grep -rF {option} .") is not None
    (secret_tree / ".env").write_text("ABSENT=synthetic\n")
    assert _find_secret_path_in_cmd(f"grep -rF {option} .") is None


@pytest.mark.parametrize(
    ("command", "blocked"),
    [
        ("cat config/[^x]*", True),
        ("cat config/[!x]*", True),
        ("cat config/[^c]*", False),
        ("cat config/[!c]*", False),
        ("cat config/[^cx]*", False),
        ("cat config/[^^]*", True),
        ("cat config/'[^x]'*", False),
        (r"cat config/\[^x\]*", False),
        ("grep synthetic config/[^x]*", True),
        ("grep ABSENT config/[^x]*", False),
    ],
)
def test_bash_glob_caret_negation(
    secret_tree: Path, command: str, blocked: bool
) -> None:
    assert (_find_secret_path_in_cmd(command) is not None) is blocked


@pytest.mark.parametrize(
    "option",
    [
        "--color never",
        "--color=never",
        "--threads 1",
        "--threads=1",
        "-j 1",
        "-j1",
        "--colors match:none",
        "--context-separator SEPARATOR",
        "--field-context-separator :",
        "--field-match-separator :",
        "--path-separator /",
        "--sort path",
        "--sortr path",
        "--engine default",
        "--dfa-size-limit 10M",
        "--regex-size-limit 10M",
        "--max-depth 2",
        "--max-filesize 1M",
        "--max-columns 100",
        "-M 100",
        "-M100",
        "--type pem",
        "--type-add pem:*.pem",
    ],
)
def test_ripgrep_value_options_preserve_pattern(secret_tree: Path, option: str) -> None:
    (secret_tree / "config" / "client.pem").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd(f"rg {option} TOKEN config/*") is not None
    assert _find_secret_path_in_cmd(f"rg {option} ABSENT config/*") is None


@pytest.mark.parametrize(
    "command",
    [
        "cd ~/.config/gptme; cat config.local.toml",
        "cat ~/.config/gptme/config.local.toml;echo done",
        "cat ~/.ssh/id_rsa|base64",
        "(cat ~/.aws/credentials)",
        "true&&cat ~/.netrc",
    ],
)
def test_secret_path_glued_to_shell_operator_is_detected(command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "echo foo#bar; cat ~/.ssh/id_rsa",
        "echo foo#bar && cat ~/.ssh/id_rsa",
        "echo foo#bar\ncat ~/.aws/credentials",
    ],
)
def test_secret_path_after_literal_hash_is_detected(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is not None
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.fixture
def linked_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_symlinks: None
) -> Path:
    """A workspace whose innocuously named links lead to credentials."""
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "material").write_text("synthetic\n")
    monkeypatch.setenv("HOME", str(home))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").symlink_to(home / ".ssh" / "material")
    (workspace / "keys").symlink_to(home / ".ssh", target_is_directory=True)
    (workspace / "readme").write_text("plain\n")
    (workspace / "readme-link").symlink_to("readme")
    monkeypatch.chdir(tmp_path)  # relative operands anchor to the workspace
    return workspace


@pytest.mark.parametrize(
    "command",
    [
        "cat notes.txt",
        "cat ./notes.txt",
        "head -c 8 '{workspace}/notes.txt'",
        "cat keys/material",
        "tool --input=notes.txt",
        "wc -c <notes.txt",
        "cat readme notes.txt",
    ],
)
def test_symlink_operand_to_secret_is_detected(
    linked_workspace: Path, command: str
) -> None:
    command = command.format(workspace=linked_workspace)
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cat readme",
        "cat readme-link",
        "echo notes",
        "echo done 2>/dev/stderr",
        "cat /dev/stdin",
    ],
)
def test_ordinary_links_stay_allowed(linked_workspace: Path, command: str) -> None:
    assert _find_secret_path_in_cmd(command, linked_workspace) is None


def test_link_into_own_home_is_judged_by_credential_rules(
    linked_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As root, HOME is under the broad /root/ prefix: a venv interpreter linking
    # into it must still run, while a credential directory there stays blocked.
    monkeypatch.setenv("HOME", "/root")
    (linked_workspace / "python").symlink_to("/root/.local/bin/python3")
    (linked_workspace / "settings").symlink_to("/root/.aws/settings")
    assert _find_secret_path_in_cmd("./python -V", linked_workspace) is None
    assert _find_secret_path_in_cmd("cat settings", linked_workspace) is not None


def test_enforce_mode_blocks_linked_secret_in_shell(
    linked_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    result = guardrail_hook(
        ToolUse("shell", [], "cat notes.txt"), workspace=linked_workspace
    )
    assert result is not None
    assert result.action.value == "skip"


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("notes ", "cat 'notes '"),
        (" notes", 'cat " notes"'),
        ("$HOME", "cat '$HOME'"),
        ("notes ", "tool --input='notes '"),
    ],
)
def test_quoted_link_names_are_resolved_as_written(
    linked_workspace: Path, name: str, command: str
) -> None:
    (linked_workspace / name).symlink_to("notes.txt")
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None


def test_link_operand_defaults_to_session_workspace(linked_workspace: Path) -> None:
    # A server's process cwd belongs to the host, not to this conversation.
    assert _find_secret_path_in_cmd("cat notes.txt") is None
    with workspace_scope(linked_workspace):
        assert _find_secret_path_in_cmd("cat notes.txt") is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -r credentials src",
        "openssl genrsa -out server.key 2048",
    ],
)
def test_linked_workspace_path_is_not_a_linked_operand(
    linked_workspace: Path, command: str
) -> None:
    # Reaching the workspace through a link must not change what its words mean.
    alias = linked_workspace.parent / "alias"
    alias.symlink_to(linked_workspace, target_is_directory=True)
    assert _find_secret_path_in_cmd(command, alias) is None
    assert _find_secret_path_in_cmd("cat notes.txt", alias) is not None


@pytest.mark.skipif(not os.access("/dev/shm", os.W_OK), reason="needs /dev/shm")
def test_workspace_under_dev_is_still_checked(linked_workspace: Path) -> None:
    # Only the standard stream aliases are exempt, not everything under /dev.
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        (Path(tmp) / "notes.txt").symlink_to(linked_workspace / "notes.txt")
        assert _find_secret_path_in_cmd("cat notes.txt", Path(tmp)) is not None
        assert _find_secret_path_in_cmd(f"cat {tmp}/notes.txt", Path(tmp)) is not None
        assert _find_secret_path_in_cmd("cat /dev/fd/3", Path(tmp)) is None


@pytest.mark.parametrize(
    "command",
    [
        "cat note*",
        "cat ?otes.txt",
        "cat <note*",
        "grep synthetic note*",
        "grep -r synthetic key*",
        "grep -R synthetic .",
        "cat `echo notes.txt`",
        "cat -- -notes",
        "cat < -notes",
        "wc -c <-notes",
        "cat notes.txt;# it's",
        "cat notes.txt|head # it's",
        "(cat notes.txt) # it's",
        "cat -- -notes # it's",
        "tool -- --input=notes.txt",
    ],
)
def test_linked_secret_behind_shell_syntax_is_detected(
    linked_workspace: Path, command: str
) -> None:
    (linked_workspace / "-notes").symlink_to("notes.txt")
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cat read*",
        "grep -r plain read*",
        "grep -r synthetic .",
        "cat `echo readme`",
        "cat -- readme",
        "cat < readme",
        "cat readme;# it's",
        "ls -notes",
        "cat /dev/std*",
    ],
)
def test_ordinary_shell_syntax_stays_allowed(
    linked_workspace: Path, command: str
) -> None:
    (linked_workspace / "-notes").symlink_to("notes.txt")
    assert _find_secret_path_in_cmd(command, linked_workspace) is None


def test_glob_link_defaults_to_session_workspace(linked_workspace: Path) -> None:
    assert _find_secret_path_in_cmd("cat note*") is None
    with workspace_scope(linked_workspace):
        assert _find_secret_path_in_cmd("cat note*") is not None


@pytest.mark.parametrize(
    "command",
    [
        "base64 'note;name' # it's",
        "base64 'note|name' # it's",
        'base64 "note(name)" # it\'s',
    ],
)
def test_quoted_operator_names_survive_the_unbalanced_quote_fallback(
    linked_workspace: Path, command: str
) -> None:
    for name in ("note;name", "note|name", "note(name)"):
        (linked_workspace / name).symlink_to("notes.txt")
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None


@pytest.mark.parametrize("name", ["(", ";", "&&"])
def test_quoted_operator_only_name_is_still_checked(
    linked_workspace: Path, name: str
) -> None:
    (linked_workspace / name).symlink_to("notes.txt")
    assert _find_secret_path_in_cmd(f"base64 '{name}'", linked_workspace) is not None


@pytest.mark.parametrize(
    ("command", "expected_shares"),
    [
        # A plain file operand costs no scan budget, so the directory keeps all
        # of it instead of half.
        ("grep -r TOKEN config README.md", [1]),
        ("grep -r TOKEN config nested", [2, 1]),
    ],
)
def test_only_directory_operands_take_a_share_of_the_scan_budget(
    secret_tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    expected_shares: list[int],
) -> None:
    from gptme.hooks import _secret_reach

    (secret_tree / "README.md").write_text("synthetic readme\n")
    seen: list[int] = []
    real = _secret_reach._check_with_share

    def record(*args, **kwargs):
        seen.append(kwargs["operands_left"])
        return real(*args, **kwargs)

    monkeypatch.setattr(_secret_reach, "_check_with_share", record)
    _find_secret_path_in_cmd(command)
    assert seen[: len(expected_shares)] == expected_shares


def test_read_budget_directory_checks_scale_linearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    files = [f"notes-{i}.txt" for i in range(100)]
    for file in files:
        (tmp_path / file).touch()
    inspected = set(files)
    count = 0
    original_isdir = os.path.isdir

    def isdir(path: str) -> bool:
        nonlocal count
        if os.path.basename(path) in inspected:
            count += 1
        return original_isdir(path)

    monkeypatch.setattr(os.path, "isdir", isdir)
    assert _find_secret_path_in_cmd(f"cat {' '.join(files)}") is None
    assert count <= 2 * len(files)


@pytest.mark.parametrize(
    "command",
    [
        'echo "$(< .env)"',
        "echo $(< .env)",
        "echo '' \"$(< .env)\"",
        "echo 'x' $(< .env)",
        'echo "\'" $(< .env)',
        # Single quotes do not make it text: a nested shell runs the script.
        "bash -c 'echo \"$(< .env)\"'",
        "echo '$(< .env)'",
    ],
)
def test_substitution_read_is_refused_whatever_the_quoting(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize("operand", ["'$ROOT'", r"\$ROOT"])
def test_literal_dollar_directory_keeps_its_scan_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operand: str
) -> None:
    from gptme.hooks import _secret_reach

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROOT", str(tmp_path / "missing"))
    monkeypatch.setattr(_secret_reach, "_LIMIT", 4)
    big = tmp_path / "big"
    big.mkdir()
    for index in range(4):
        (big / f"harmless{index}.txt").write_text("no match\n")
    literal = tmp_path / "$ROOT"
    literal.mkdir()
    (literal / "notes.txt").write_text("no match\n")
    (literal / ".env").write_text("TOKEN=synthetic\n")

    # Order the real entries so the secret is second, beyond a starved share.
    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(
                    sorted(entries, key=lambda entry: entry.name == ".env")
                )

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(_secret_reach.os, "scandir", OrderedScan)
    assert _find_secret_path_in_cmd(f"grep -r TOKEN big {operand}") is not None


def test_substitution_read_resolves_concatenated_quoted_link(
    linked_workspace: Path,
) -> None:
    assert (
        _find_secret_path_in_cmd('echo "$(< "./notes".txt)"', linked_workspace)
        is not None
    )


@pytest.mark.parametrize(
    "command",
    [
        "rg -L synthetic .",
        "rg --follow synthetic .",
        "rg -iL synthetic .",
        "rg --no-follow --follow synthetic .",
        "rg -L synthetic notes.txt",
        # No path operand: ripgrep searches the working directory.
        "rg -L synthetic",
        "rg --follow synthetic",
        "rg -i --follow synthetic",
    ],
)
def test_ripgrep_follow_reads_linked_secret(linked_workspace: Path, command: str):
    # ripgrep -L/--follow reads through an innocuously named file link.
    assert _find_secret_path_in_cmd(command, linked_workspace) is not None


@pytest.mark.parametrize(
    "command",
    [
        "rg synthetic .",
        "rg synthetic",
        "rg --follow --no-follow synthetic",
        "rg --follow --no-follow synthetic .",
        "rg -L --no-follow synthetic .",
        "rg -L --files .",
    ],
)
def test_ripgrep_without_follow_does_not_read_linked_secret(
    linked_workspace: Path, command: str
):
    # Without following, ripgrep skips the link; --files lists names only.
    assert _find_secret_path_in_cmd(command, linked_workspace) is None


@pytest.mark.parametrize("reader", ["cat", "head -n1", "grep -r TOKEN"])
def test_unsplittable_reader_command_fails_closed(
    secret_tree: Path, reader: str
) -> None:
    # `\c` before a non-ASCII char is refused by the word splitter; a secret
    # glob beside it must not pass as an empty command.
    target = "." if reader.startswith("grep") else "nested/.e*"
    assert _find_secret_path_in_cmd(f"{reader} {target} $'\\c\u00e9\\''") is not None
    assert _find_secret_path_in_cmd("cat README.md $'\\c\u00e9\\''") is not None


def test_splittable_ansi_c_word_is_not_refused(secret_tree: Path) -> None:
    assert _find_secret_path_in_cmd("cat README.md $'a\\tb'") is None


@pytest.mark.parametrize(
    "command",
    [
        # Bash drops the backslash-newline inside double quotes: this reads .env.
        'cat ".e\\\nnv"',
        'head -n1 ".en\\\nv"',
        'grep OPENROUTER ".e\\\nnv"',
    ],
)
def test_double_quoted_line_continuation_still_reaches_secret(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize("tool", ["rg TOKEN", "grep -r TOKEN"])
def test_double_quoted_escaped_dollar_searches_literal_directory(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    # `"\$SCAN"` is the literal directory `$SCAN`, whatever $SCAN expands to.
    (secret_tree / "public").mkdir()
    (secret_tree / "$SCAN").mkdir()
    (secret_tree / "$SCAN" / "prod.env").write_text("TOKEN=synthetic\n")
    monkeypatch.setenv("SCAN", "public")
    assert _find_secret_path_in_cmd(f'{tool} "\\$SCAN"') is not None


@pytest.mark.parametrize(
    "command",
    ["cat config/*", "cat $FILES", r'cat "config\keys"/*'],
)
def test_fenced_markdown_preview_does_not_hide_a_secret_glob(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A Markdown call's preview is fenced; the executed text is ``content``.

    The hook used to judge only the preview, so the fence put the glob out of
    command position and the new secret-name rules never fired on the command
    that actually ran.
    """
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    monkeypatch.setenv("FILES", "safe.txt config/*")
    directory = secret_tree / "config\\keys"
    directory.mkdir()
    (directory / "client.pem").write_text("synthetic certificate\n")
    tool_use = ToolUse(tool="shell", args=[], content=command)
    result = guardrail_hook(tool_use, preview=f"```bash\n{command}\n```")
    assert result is not None
    assert result.action.value == "skip"


@pytest.mark.parametrize(
    "command",
    [
        "echo ready\ncat config/*",
        "true\n# note\ncat config/*",
        "ls -d .\ncat config/*",
    ],
)
def test_newline_boundary_does_not_hide_a_later_secret_glob(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A newline separates commands; joining logical lines must not erase it.

    ``echo ready cat config/*`` makes the reader scan see only ``echo`` and
    skip the glob that the second command expands to ``client.pem``.
    """
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    (secret_tree / "config").mkdir(exist_ok=True)
    (secret_tree / "config" / "client.pem").write_text("synthetic certificate\n")
    tool_use = ToolUse(tool="shell", args=[], content=command)
    result = guardrail_hook(tool_use, preview=None)
    assert result is not None
    assert result.action.value == "skip"


@pytest.mark.parametrize(
    "command",
    [
        # ``#`` is literal in each of these, so what follows it runs.
        "echo $'a\\' #'; cat ~/.ssh/id_rsa",
        "echo ${x:-a #}; cat ./.env",
        "cat <<EOF\nit's fine\nEOF\necho ' #'; cat ~/.ssh/id_rsa",
        "cat <<EOF\n# $(cat /etc/shadow)\nEOF",
        # The same, with the name itself split by a line continuation.
        "echo $'a\\' #'; cat ./.en\\\nv",
        "cat <<EOF\n# $(cat ./.en\\\nv)\nEOF",
        # A comment's trailing backslash does not continue it.
        "# note \\\ncat confi\\\ng/*",
    ],
)
def test_joining_continuations_never_hides_a_secret(
    secret_tree: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """Joined readings are scanned in addition to the command as written."""
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    (secret_tree / "config").mkdir(exist_ok=True)
    (secret_tree / "config" / "client.pem").write_text("synthetic certificate\n")
    result = guardrail_hook(
        ToolUse(tool="shell", args=[], content=command), preview=None
    )
    assert result is not None
    assert result.action.value == "skip"
