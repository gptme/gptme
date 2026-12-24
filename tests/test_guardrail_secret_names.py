"""Secret-name rules in the guardrail reach scan: continuations, previews, newlines.

Split out of ``test_guardrail_secret_reach.py`` to keep that file under the
source-file size limit. Inert commands and synthetic files only.
"""

from pathlib import Path

import pytest

from gptme.guards import secret_path
from gptme.hooks.guardrails import _find_secret_path_in_cmd, guardrail_hook
from gptme.tools.base import ToolUse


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


@pytest.mark.parametrize(
    ("glob", "secret"),
    [
        # The wildcard stands for the stem and part of the marker, before a
        # qualifier no list knows.
        ("*v.qa", "prod.env.qa"),
        ("*nv.ci", "prod.env.ci"),
        ("staging*v.preview", "staging.env.preview"),
        ("a????.qa", "a.env.qa"),
        (".e{m..o}v", ".env"),
        (".env{,.example}", ".env"),
        ("ID_RS[!b-z]", "ID_RSA"),
        ("ID_RS[!A]", "ID_RSa"),  # only the upper-case letter is excluded
    ],
)
def test_glob_that_reaches_a_secret_name(glob: str, secret: str) -> None:
    assert secret_path._is_secret_basename(secret)
    assert secret_path._glob_may_name_secret(glob)


@pytest.mark.parametrize(
    "glob",
    [
        # ``*`` alone would have to supply all of ``.env``.
        "*.py",
        "*.qa",
        "test_*.py",
        "package*.json",
        # A trailing ``*`` would have to supply the dot.
        "log*",
        "dev*",
        # Only templates match.
        "*.env.example",
        ".env.{example,sample}",
        "file{1..3}.txt",
    ],
)
def test_ordinary_glob_does_not_name_a_secret(glob: str) -> None:
    assert not secret_path._glob_may_name_secret(glob)


def test_glob_check_is_bounded() -> None:
    """A hostile token is refused or answered quickly, never enumerated."""
    assert secret_path._glob_may_name_secret("*a" * 5000)
    assert not secret_path._glob_may_name_secret("*x" * 500 + "y")
    # Every brace alternative counts towards the limit.
    assert secret_path._glob_may_name_secret("{a,b}" * 6 + "*x" * 490 + "y")
    # A range is cut to ASCII instead of expanded to a million characters.
    element = secret_path._parse_glob("[a-\U0010ffff]")[0]
    assert element is not None and len(element[0]) < 128
