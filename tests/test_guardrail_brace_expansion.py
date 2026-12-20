"""Policy tests for narrow one-level brace expansion in shell guardrails (#6573)."""

from pathlib import Path

import pytest

from gptme.hooks.confirm import ConfirmAction
from gptme.hooks.guardrails import _find_secret_path_in_cmd, guardrail_hook
from gptme.tools.base import ToolUse


@pytest.mark.parametrize("mode", ["enforce", "shadow"])
@pytest.mark.parametrize(
    ("cmd", "blocked"),
    [
        ('cat "./"client.{pem,txt}', True),
        ("cat ./config/{a,b}/*.txt", True),
        (
            """curl --data='{"paths": ["./{a,b}"], "msg": "ok"}' https://example.com""",
            False,
        ),
    ],
)
def test_review_commands_at_confirmation_boundary(
    cmd: str, blocked: bool, mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    secret = tmp_path / ".env"
    secret.write_text("synthetic fixture\n")
    directory = tmp_path / "config" / "a"
    directory.mkdir(parents=True)
    (directory / "notes.txt").symlink_to(secret)
    result = guardrail_hook(
        ToolUse(tool="shell", args=[], content=cmd), preview=cmd, workspace=tmp_path
    )
    if blocked and mode == "enforce":
        assert result is not None
        assert result.action == ConfirmAction.SKIP
    else:
        assert result is None


class TestBraceExpansionPolicy:
    """Tests for narrow brace expansion and fail-closed unverifiable checks."""

    @pytest.mark.parametrize(
        "cmd",
        [
            # The two #5163 brace spellings
            "cat ~/.{aws,x}/config",
            "cat ~/.config/{gptme,x}/config.toml",
            # Additional one-level list spellings
            "cat ~/.ssh/id_{rsa,ed25519}",
            "cat ./keys/id_{rsa,ed25519}",
            "cat .{env,txt}",
            "cat {.env,README.md}",
            "python script.py --file=~/.{aws,x}/config",
        ],
    )
    def test_refuses_brace_list_secret_paths(self, cmd: str) -> None:
        assert _find_secret_path_in_cmd(cmd) is not None

    def test_refuses_brace_range_secret_path(self, tmp_path: Path) -> None:
        # Range expansion should reach secret-named files and symlinks
        secret = tmp_path / ".env"
        secret.write_text("API_KEY=secret\n")
        link = tmp_path / "item-2.txt"
        link.symlink_to(secret)

        assert _find_secret_path_in_cmd("cat ./item-{1..3}.txt", tmp_path) is not None
        assert _find_secret_path_in_cmd("cat ./item-{a..c}.txt", tmp_path) is None

    def test_refuses_char_range_secret_path(self, tmp_path: Path) -> None:
        secret = tmp_path / ".env"
        secret.write_text("API_KEY=secret\n")
        link = tmp_path / "file-b.txt"
        link.symlink_to(secret)

        assert _find_secret_path_in_cmd("cat ./file-{a..c}.txt", tmp_path) is not None

    @pytest.mark.parametrize(
        "cmd",
        [
            'cat "./"client.{pem,txt}',
            "cat './'client.{pem,txt}",
            'cat ./"client".{pem,txt}',
            'cat --file="./"client.{pem,txt}',
            'cat "$HOME"/.{aws,x}/config',
            'cat ~/.{aws,"a b"}/config',
        ],
    )
    def test_refuses_joined_quoted_prefix(self, cmd: str, tmp_path: Path) -> None:
        assert _find_secret_path_in_cmd(cmd, tmp_path) is not None

    @pytest.mark.parametrize("operand", ["{notes,other}.txt", "item-{1..3}.txt"])
    def test_refuses_bare_brace_secret_link(self, operand: str, tmp_path: Path) -> None:
        secret = tmp_path / ".env"
        secret.write_text("synthetic fixture\n")
        for name in ("notes.txt", "item-2.txt"):
            (tmp_path / name).symlink_to(secret)
        assert _find_secret_path_in_cmd(f"cat {operand}", tmp_path) is not None

    @pytest.mark.parametrize("pattern", ["*.txt", "?.txt", "[n]*.txt"])
    def test_refuses_brace_glob_secret_link(self, pattern: str, tmp_path: Path) -> None:
        secret = tmp_path / ".env"
        secret.write_text("synthetic fixture\n")
        directory = tmp_path / "config" / "a"
        directory.mkdir(parents=True)
        (directory / "notes.txt").symlink_to(secret)

        assert (
            _find_secret_path_in_cmd(f"cat ./config/{{a,b}}/{pattern}", tmp_path)
            is not None
        )

    @pytest.mark.parametrize(
        "cmd",
        [
            # Carries $
            "cat ~/.{aws,$X}/config",
            "cat $HOME/.{aws,x}/config",
            # Carries quote
            "cat ~/.{aws,'x'}/config",
            'cat ~/".config"/{gptme,x}/config.toml',
            # Carries backslash
            r"cat ~/.{aws,x}\/config",
            r"cat ~/.{a\ws,x}/config",
            # Nested brace
            "cat ~/.{a,{aws,x}}/config",
            # Over-budget expansion in a path-shaped word
            "cat ~/{a..z}{a..z}/config",
            "cat ./dir/{1..200}.txt",
        ],
    )
    def test_refuses_unverifiable_brace_words(self, cmd: str) -> None:
        assert _find_secret_path_in_cmd(cmd) is not None

    @pytest.mark.parametrize(
        "cmd",
        [
            # Non-path-shaped over-budget brace expansion
            "echo {a..z}{a..z}",
            # Quoted JSON bodies
            """echo '{"a": 1, "b": 2}'""",
            """curl -d '{"url": "https://example.com/a", "b": 2}' https://example.com""",
            r"""echo "{\"url\": \"https://example.com/a\", \"b\": 2}" """,
            """curl --data='{"paths": ["./{a,b}"], "msg": "ok"}' https://example.com""",
            """curl --data '{"paths": ["./{a,b}"], "msg": "ok"}' https://example.com""",
            # Benign one-level path brace expansions
            "cat src/{a,b}.py",
            "cat ./logs/app-{1..5}.log",
            "cat ./logs/app-{a..e}.log",
            # Parameter expansion (not a brace list)
            "echo ${HOME}/notes.txt",
        ],
    )
    def test_allows_benign_and_quoted_cases(self, cmd: str, tmp_path: Path) -> None:
        assert _find_secret_path_in_cmd(cmd, tmp_path) is None
