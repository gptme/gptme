"""Brace lists in shell commands must not hide secret paths (#6573)."""

import shutil
import subprocess
from pathlib import Path

import pytest

from gptme.guards._brace_expand import MAX_BRACE_WORDS, expand_braces
from gptme.hooks.confirm import ConfirmAction
from gptme.hooks.guardrails import _find_secret_path_in_cmd, guardrail_hook
from gptme.tools.base import ToolUse


@pytest.fixture
def linked(tmp_path: Path) -> Path:
    """A workspace where innocent-looking names link to a secret file."""
    secret = tmp_path / ".env"
    secret.write_text("synthetic fixture\n")
    (tmp_path / "config" / "a").mkdir(parents=True)
    for name in ("notes.txt", "item-2.txt", "file-b.txt", "config/a/notes.txt"):
        (tmp_path / name).symlink_to(secret)
    return tmp_path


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
def test_confirmation_boundary(
    cmd: str, blocked: bool, mode: str, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    result = guardrail_hook(
        ToolUse(tool="shell", args=[], content=cmd), preview=cmd, workspace=linked
    )
    if blocked and mode == "enforce":
        assert result is not None
        assert result.action == ConfirmAction.SKIP
    else:
        assert result is None


@pytest.mark.parametrize(
    "cmd",
    [
        # The two #5163 spellings
        "cat ~/.{aws,x}/config",
        "cat ~/.config/{gptme,x}/config.toml",
        "cat ./keys/id_{rsa,ed25519}",
        "cat .{env,txt}",
        "cat {.env,README.md}",
        "cat ~/.{aws,x}/{config,credentials}",
        "python script.py --file=~/.{aws,x}/config",
        "true;cat ~/.{aws,x}/config|wc",
        # Quotes, variables and escapes around the braces do not stop bash
        'cat "$HOME"/.{aws,x}/config',
        "cat $HOME/.{aws,x}/config",
        "cat ${HOME}/.{aws,x}/config",
        'cat ~/.{aws,"a b"}/config',
        "cat ~/.{aws,$X}/config",
        r"cat ~/.{a\ws,x}/config",
        'cat ~/".config"/{gptme,x}/config.toml',
        'cat ./"client".{pem,txt}',
        'cat --file="./"client.{pem,txt}',
        # A substitution runs its own braces, and is opaque to the word around it
        'cat "$(cat ~/.{aws,x}/config)"',
        # A quoted prefix stays joined to its word inside the substitution
        'echo "$(cat "$HOME"/.{aws,x}/config)"',
        'echo `cat "$HOME"/.{aws,x}/config`',
        'echo "$(cat ~/".config"/{gptme,x}/config.toml)"',
        "echo `cat ~/.{aws,x}/config`",
        "cat ~/.{aws,$(echo x)}/config",
        "cat ~/.{aws,`echo x`}/config",
        'cat "$(echo ~/.{aws,x}/config)"',
        # A ")" in a quote inside the substitution does not end it
        'echo "$(echo ")"; cat ~/.{aws,x}/config)"',
        "echo $(echo ')'; cat ~/.{aws,x}/config)",
        "echo $(echo \\); cat ~/.{aws,x}/config)",
        'echo $(echo "$(echo ")")"; cat ~/.{aws,x}/config)',
        # No quote spelling may hide the substitution that follows it. ANSI-C
        # quotes end at an escaped ' that a plain single-quote reading misses
        "echo $'it\\'s' \"$(cat ~/.{aws,x}/config)\" 'ok'",
        "echo $'it\\'s' `cat ~/.{aws,x}/config` 'ok'",
        # With the quotes gone, a backslash that was quoted or sits before a quote
        # must not escape the space and glue the next path onto its word
        "echo $(cat 'x\\' ~/.{aws,x}/config)",
        'echo $(cat \\" ~/.{aws,x}/config)',
        "echo `cat 'x\\' ~/.{aws,x}/config`",
        'echo $(cat "y\\\\" ~/.{aws,x}/config)',
        # Single-quoted text that only prints a secret path is refused as well,
        # as it is on master (`echo '~/.aws/credentials'`)
        "echo '$(cat ~/.{aws,x}/config)'",
        "echo '`cat ~/.{aws,x}/config`'",
        "echo 'x`'; echo `cat ~/.{aws,x}/config`",
        "echo 'it'\\''s `'; echo `cat ~/.{aws,x}/config`",
        "echo '$(' ; echo $(cat ~/.{aws,x}/config)",
        'echo "it\'s `cat ~/.{aws,x}/config`"',
        # Bash keeps these inside the word; only space, tab and newline split it
        "cat {\v,~/.aws/credentials}",
        "cat {\f,~/.aws/credentials}",
        "cat {\r,~/.aws/credentials}",
        "cat {\u00a0,~/.aws/credentials}",
        "cat {\x85,~/.ssh/id_rsa}",
        "cat ~/.{aws,\v}/config",
    ],
)
def test_refuses_expanded_secret_path(cmd: str, tmp_path: Path) -> None:
    assert _find_secret_path_in_cmd(cmd, tmp_path) is not None


@pytest.mark.parametrize(
    "operand",
    [
        "{notes,other}.txt",
        "item-{1..3}.txt",
        "./item-{3..1}.txt",
        "./file-{a..c}.txt",
        # The glob check sees each written-out word
        "./config/{a,b}/*.txt",
        "./config/{a,b}/[n]*.txt",
        "{notes,other}*",
    ],
)
def test_refuses_expanded_link_to_secret(operand: str, linked: Path) -> None:
    assert _find_secret_path_in_cmd(f"cat {operand}", linked) is not None


@pytest.mark.parametrize(
    "cmd",
    [
        # Nested
        "cat ~/.{a,{aws,x}}/config",
        "cat {b,{.env,x}}",
        # Unbalanced: bash reads one list, `~/.a}/config ~/.ssh/config`
        "cat ~/.{a},ssh}/config",
        # A dot-file name after a closing brace, behind an empty alternative
        "cat {,{a,b}}.env",
        "cat {a},}.env",
        "cat {,x}.env" + "{,}" * 10,
        # A list that runs through a substitution bash reads whole but a regex
        # cannot (nested or quoted parens, case patterns, arithmetic)
        "cat ~/.{aws,$((1+(2*3)))}/config",
        "cat ~/.{aws,$(echo $(echo $(echo x)))}/config",
        'cat ~/.{aws,$(echo ")")}/config',
        "cat ~/.{aws,$(echo '(')}/config",
        "cat ~/.{aws,$(case a in a) echo y;; esac)}/config",
        'echo "$(cat ~/.{aws,$((1+(2*3)))}/config)"',
        "cat ~/.{aws,`echo x y`}/config",
        # ... as the first alternative
        "cat ~/.{$((1+(2*3))),aws}/config",
        'cat ~/.{$(echo ")"),aws}/config',
        # ... behind a group that is already closed
        'cat ${HOME}/.{$(echo ")"),aws}/config',
        "cat ~/{x,y}/.{aws,$((1+(2*3)))}/config",
        'echo "$(cat ~/.{$((1+(2*3))),aws}/config)"',
        # Over budget
        f"cat ./dir/{{1..{MAX_BRACE_WORDS + 1}}}.txt",
        "cat ~/{a..z}{a..z}{a..z}/config",
        "cat ./{1.." + "9" * 5000 + "}",
        # Earlier words spent the budget: refused even if not path-shaped
        f"echo {{1..{MAX_BRACE_WORDS}}}; cat {{notes,other}}.txt",
        f"echo {{1..{MAX_BRACE_WORDS - 1}}}; cat {{notes,other}}.txt",
    ],
)
def test_refuses_unverifiable_word(cmd: str, tmp_path: Path) -> None:
    assert _find_secret_path_in_cmd(cmd, tmp_path) is not None


@pytest.mark.parametrize(
    "cmd",
    [
        "echo {a..z}{a..z}",
        "echo {1..99999}",
        # Quoted JSON bodies
        """echo '{"a": 1, "b": 2}'""",
        """curl -d '{"url": "https://example.com/a", "b": 2}' https://example.com""",
        r"""echo "{\"url\": \"https://example.com/a\", \"b\": 2}" """,
        """curl --data='{"paths": ["./{a,b}"], "msg": "ok"}' https://example.com""",
        """curl -d '{"url":"https://example.com/a","b":"'"$X"'"}' example.com""",
        'cat > f.json <<EOF\n{"url":"https://example.com/a","b":2}\nEOF',
        # Everyday path lists
        "cat src/{a,b}.py",
        "cat ./logs/app-{1..200}.log",
        "grep -rn foo src/*.{ts,tsx}",
        "cp $SRC/{a,b}.txt /tmp",
        'mkdir -p "$DIR"/{x,y}',
        # Not brace lists
        "echo ${HOME}/notes.txt ${X,,}/a",
        "git show HEAD@{1}:./a,b",
        "find . -name '*.py' -exec echo ./{} ,",
        # Substitutions without a secret path stay allowed
        'echo "$(date +%s)"',
        "echo `uname -s`",
        'cat "$(printf %s config)"',
        'echo "$(echo ")")" ~/notes.{md,txt}',
        'echo "$(echo (a,b))" ~/notes.md',
        "cat src/{a,b}.py $((1+(2*3)))",
        'echo "$(cat ./other.{md,txt})" ~/notes.md',
        # Quoted prose is not flattened unless a substitution is present
        'git commit -m "fix: handle {} and never commit .env files"',
        'gh pr comment 1 --body "use ${VAR} not ~/.aws/credentials directly"',
        'echo "see /proc/cpuinfo" && echo {a,b}',
        'echo "${PWD}: $(git rev-parse HEAD)"; echo "do not commit .env"',
    ],
)
def test_allows_benign_command(cmd: str, linked: Path) -> None:
    assert _find_secret_path_in_cmd(cmd, linked) is None


@pytest.mark.parametrize("tail", ["", " {a,b}"])
def test_many_substitutions_cost_linear_time_and_memory(
    tail: str, tmp_path: Path
) -> None:
    """Without braces the scan stops early; with a list it runs the whole pass."""
    import tracemalloc

    cmd = "echo '" + "`" * 60_000 + "'" + tail
    tracemalloc.start()
    try:
        assert _find_secret_path_in_cmd(cmd, tmp_path) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 50_000_000


def test_repeated_operands_cost_linear_time(tmp_path: Path) -> None:
    """A repeated word extended its own pattern list, so N operands cost N^2.

    Flattening substitutions turns each backtick span into a word, which made
    `cat {a,b} \`a\`a...` stall the hook for seconds at about 4 KB.
    """
    import time

    for cmd in ("cat {a,b} " + "`a" * 2000, "cat " + " ".join(["a"] * 2000)):
        start = time.monotonic()
        assert _find_secret_path_in_cmd(cmd, tmp_path) is None
        assert time.monotonic() - start < 5


def test_brace_read_among_many_substitutions_is_found(tmp_path: Path) -> None:
    many = " ".join(["$(date)"] * 80)
    for read in ('"$(cat ~/.{aws,x}/config)"', "`cat ~/.{ssh,x}/id_rsa`"):
        assert _find_secret_path_in_cmd(f"echo {many} {read}", tmp_path)
        assert _find_secret_path_in_cmd(f"echo {read} {many}", tmp_path)
    assert _find_secret_path_in_cmd(f"echo {many} ./notes.{{md,txt}}", tmp_path) is None


def _bash5() -> str | None:
    bash = shutil.which("bash")
    if bash is None:
        return None
    major = subprocess.run(
        [bash, "-c", "echo $BASH_VERSINFO"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return bash if major.isdecimal() and int(major) >= 5 else None


@pytest.mark.parametrize(
    "word",
    [
        "a{b,c}d{e,f}",
        "{a,}x",
        "{a}{b,c}",
        "{}{a,b}",
        "{a}",
        "{a..}{1..x}",
        "{1..3}",
        "{3..1}",
        "{+1..3}",
        "{-2..1}",
        "{1..10..3}",
        "{10..1..-4}",
        "{1..3..0}",
        "{08..11}",
        "{-01..1}",
        "{a..e..2}",
        "{c..a}",
        "\\{a,b}",
        "{a\\,b}",
        "{'a,b',c}",
        '{"a b",c}"d e"',
        "'{a,b}'",
        "$'\\'{a,b}'{c,d}",
        "${X}{a,b}",
        "${X,,}{a}",
        "{\v,b}",
        "{a,\u00a0}x",
        "{\r,b}",
    ],
)
def test_matches_bash(word: str) -> None:
    """The rewrite, read with brace expansion off, gives the words bash makes."""
    bash = _bash5()
    if bash is None:
        pytest.skip("needs bash 5 or newer")
    rewritten, _ = expand_braces(f"printf '<%s>' {word}")

    def words(option: str, cmd: str) -> str:
        return subprocess.run(
            [bash, "-c", f"set -f; set {option}; X=v\n{cmd}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    assert words("+B", rewritten) == words("-B", f"printf '<%s>' {word}")


def test_refuses_quoted_comma_range() -> None:
    """Some bash versions drop these braces, so the bare path must be checked."""
    assert expand_braces("cat {a..'b,c'}")[0] == "cat a..'b,c'"
    assert _find_secret_path_in_cmd("cat {~/.aws/'x,y'/../config..}") is not None
