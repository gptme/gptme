"""The ``wide-search`` rule: no searches of the disk, a home folder or a large repository."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from gptme import guards
from gptme.guards.shell import Stdin, tokenize
from gptme.guards.wide_search import BIG_INDEX, detect
from gptme.hooks.confirm import ConfirmAction
from gptme.hooks.guardrails import guardrail_hook, guardrail_warning
from gptme.tools.base import ToolUse

HOME = "/home/sam"
REPO = "/home/sam/code/app"


@pytest.mark.parametrize(
    "command",
    [
        "find / -name foo.py",
        "find / -xdev -samefile a/b.mp4 2>/dev/null | head",
        # The two searches this guard was written after, in their real shape.
        'cd ~/code/app && git grep -n "x\\(a\\|b\\)" | head -20; cat README.md 2>/dev/null; '
        "find / -xdev -samefile library/a.mp4 2>/dev/null | head; du -sh .git",
        'cd ~; echo "== capped at 45 s"; timeout 45 nice -n 15 fd -HI --one-file-system '
        "-t f -S +100m -e mp4 --threads 4 -E Library . ~ 2>/dev/null | head > /tmp/big.txt",
        "find ~ -name '*.toml'",
        "find $HOME -type f",
        'find "${HOME}/" -type f',
        "find /home/sam -name x",
        "find /Users/sam/ -name x",
        "find -L /home -name x",
        "find ~/* -name x",
        "find /tmp / -name x",
        "find / -maxdepth 9 -name x",
        "sudo find / -name x",
        "timeout 60 find / -name x",
        "nice -n 19 ionice -c3 find / -name x",
        "FOO=1 find / -name x",
        "if true; then find / -name x; fi",
        "p=$(find / -name x | head -1)",
        'echo "at $(find / -name x)"',
        "echo `find / -name x`",
        "(cd /; find . -name x)",
        "cd && find . -name x",
        "cd ~ && find -name x",
        "ssh host 'find / -name x'",
        "ssh -o BatchMode=yes host 'find . -name x'",
        "ssh host find '~' -name x",
        "bash -lc 'find / -name x'",
        "bash <<'EOF'\nfind / -name x\nEOF",
        "fd foo ~",
        "fd --search-path / foo",
        "cd ~ && fd foo",
        "grep -r foo ~",
        "grep -rnI --include='*.py' foo /",
        "grep -R -e foo $HOME",
        "cd ~ && grep -rn foo .",
        "cd ~ && grep -rn foo",
        "rg foo ~",
        "rg --files /",
        "cd ~ && rg foo",
        "du -sh ~",
        "du -h --max-depth=1 /",
        "du -sh ~/*",
        "timeout 300 du -sh /",
        "timeout 5m du -sh /",
        "ls -R ~",
        "ls -laR /",
        "tree ~",
        "cd ~ && command fd foo",
        "command -v fd; find / -name x",
        "timeout 300 bash -c 'du -sh /'",
        # A local timeout ends ssh, not the search it started on the other host.
        "timeout 20 ssh host 'du -sh /'",
        "bash -c 'echo $(find / -name x)'",
        "grep --directories=recurse foo /",
        "grep --directories recurse foo /",
        "cat <<'EOF' | bash\nfind / -name x\nEOF",
        # A script sent over ssh starts in the home folder there.
        "ssh host <<'EOF'\nfind . -name x\nEOF",
        "ssh host 'bash -s' <<'EOF'\ncd /\nfind . -name x\nEOF",
        "ssh host 'sudo bash <<EOF\nfind / -name x\nEOF'",
        "ssh host 'sudo -n bash -s' <<'EOF'\nfind / -name x\nEOF",
        "timeout 0 du -sh /",
        "timeout 0s du -sh ~",
        "(cd ~ && find . -name x)",
        "(cd ~; (ls; find . -name x))",
        "ls # it's a comment\nfind / -name x",
        "grep -rn '|' ~",
        "find ~ \\( -name a -o -name b \\) -print",
        "echo `cd ~; find . -name x`",
        "cat <(find / -name x)",
        'echo "$(echo "$(find / -name x)")"',
        'echo "at `find / -name x`"',
        "grep -rn '2>&1' /",
        'ssh host "echo $(find / -name x)"',
        "grep -rFf <(cut -d, -f1 ids.csv) ~",
        "2>/dev/null sudo find / -name x",
        ">/tmp/log timeout 300 du -sh /",
        "bash -s one two <<'EOF'\nfind / -name x\nEOF",
        "env FOO=1 grep -r -C 3 foo ~",
        "ls &&\n  find / -name x",
        "find / -name x 2>&1 | head",
        "sleep 1 & find / -name x",
        "fd foo ~ --exec-batch ls",
        "pushd ~ && find . -name x",
        "find / -name x >| out.txt",
        # One part that can't be read doesn't hide the rest.
        "bash -c 'echo \"' ; find / -name x",
    ],
)
def test_denied(command: str) -> None:
    reason = detect(command, REPO, HOME)
    assert reason and "Blocked" in reason


@pytest.mark.parametrize(
    "command",
    [
        "find . -name foo.py",
        "find -name foo.py",
        "find src tests -name '*.py'",
        "find ~/code -name foo.py",
        "find /etc /opt -name foo.conf",
        "find ~ -maxdepth 2 -name '*.toml'",
        "find / -maxdepth 1",
        "find ~/.config -type f",
        "find $DIR -name x",
        "cd ~ && cd code && find . -name x",
        "cd - && find . -name x",
        'cd "$REPO" && find . -name x',
        "fd foo",
        "fd foo ~/code ~/Downloads",
        "fd -d 2 foo ~",
        "fd -t f '~' src",
        "grep foo /etc/hosts",
        "grep -r foo src",
        "grep -r / src",
        "grep -n foo ~/.bashrc",
        "cd ~ && grep foo .bashrc",
        "rg foo",
        "rg / src",
        "rg -g '*.py' foo ~/code",
        "cd ~ && cat notes.txt | rg foo",
        "rg --max-depth 1 foo ~",
        "du -sh .",
        "du -sh ~/code",
        "timeout 30 du -xsh /",
        "ls -la ~",
        "ls -lr /",
        "tree -L 2 ~",
        "df -h /",
        "cd / && ls",
        "ssh host 'find /var/log -name x'",
        "git commit -m 'never run find / -name x'",
        "echo 'find / -name x'",
        "cat > notes.md <<'EOF'\nfind / -name x\nEOF",
        "cat <<EOF > a.md\nfind / -name x\nEOF\nls",
        "# find / -name x\nls",
        "git log --grep find / -- .",
        "echo 'unbalanced; find / -name x",
        "cd ~ && command -v fd rg",
        "cd ~ && rg foo <<< .",
        "cd ~ && rg foo code/app >| /dev/null",
        "cd ~ && pushd code/app && find . -name x",
        "pushd ~ && popd && find . -name x",
        "cd ~ && git -C code/app log |\n  rg foo",
        "cd ~ && git -C code/app log | # newest first\n  rg foo",
        "cd ~ && rg foo 2>&1 code/app",
        "cd ~ && rg foo &>out.txt code/app",
        "cd ~ && fd foo code/app --exec grep -l x /",
        "bash import.sh <<'EOF'\nfind / -name x\nEOF",
        "ssh host 'bash import.sh' <<'EOF'\nfind / -name x\nEOF",
        "cd ~ && env -C code/app grep -rn foo .",
        "cd ~ && env --chdir=code/app grep -rn foo .",
        "cd ~ && grep -rn '2>&1' code/app",
        # The shell here runs a "$(...)" before ssh or bash sees it.
        'git commit -m "never run \\`find / -name x\\`"',
        'echo "`date` and $(date)"; find . -name x',
        "cd ~ && rg '|' code/app",
        'cd ~ && grep -rn "(" code/app',
        "cd ~ && rg \\; code/app",
        "find ~ -maxdepth 2 \\( -name a -o -name b \\)",
        "n=`cd ~; pwd`; find . -name x",
        "bash -c 'cat > notes.md <<EOF\nfind / -name x\nEOF'",
        "ssh host 'cat > notes.md <<EOF\nfind / -name x\nEOF'",
        "(cd ~ && ls); find . -name x",
        "(cd ~); (find . -name x)",
        "n=$(cd / && pwd); find . -name x",
        "case $x in a) ls;; esac; find . -name x",
        "ls # not this; find / -name x",
        "git commit -m 'one\nfind / -name x\ntwo'",
        "cat > a.md <<'END-NOTES'\nfind / -name x\nEND-NOTES",
        "cat > a.md <<EOF.md\nfind / -name x\nEOF.md",
        "cat > a.md <<\\EOF\nfind / -name x\nEOF",
        "cd ~ && tree --version; rg --help; fd --version",
        "cd ~ && rg foo < notes.txt",
        "cd ~ && rg foo <<'EOF'\nfoo\nEOF",
        "cd ~ && rg foo <<< bar",
        "grep --directories=skip foo /etc/*",
        "ssh host <<'EOF'\ncd /srv/app\nfind . -name x\nEOF",
        "ssh host 'cat > notes.md' <<'EOF'\nfind / -name x\nEOF",
        "bash run.sh; cat > notes.md <<'EOF'\nfind / -name x\nEOF",
        "cd ~ && command -V du",
        "git commit -m 'avoid $(find / -name x)'",
        "echo '$(find ~ -name x)' >> notes.md",
        'echo "\\$(find / -name x)"',
        "timeout 20 bash -c 'du -sh /'",
        "ssh host 'timeout 20 du -xsh /'",
        "",
    ],
)
def test_allowed(command: str) -> None:
    assert detect(command, REPO, HOME) is None


def test_the_folder_the_call_runs_in_counts() -> None:
    assert detect("find . -name x", HOME, HOME)
    assert detect("rg foo", "/", HOME)
    assert detect("find . -name x", None, HOME) is None


def test_reason_names_the_command_and_what_to_do_instead() -> None:
    reason = detect("ls; find / -name foo | head", REPO, HOME)
    assert reason and "`find / -name foo`" in reason and "the whole disk" in reason
    assert "git ls-files" in reason


@pytest.mark.parametrize(
    ("command", "cwd", "folder"),
    [
        ("fd foo ~", REPO, "the home folder"),
        ("rg foo", "/", "the whole disk"),
        ("cd / && find . -name x", REPO, "the whole disk"),
        ("find /System/Volumes/Data -name x", REPO, "the whole disk"),
        ("find /home -name x", REPO, "every home folder"),
    ],
)
def test_reason_names_the_folder(command: str, cwd: str, folder: str) -> None:
    reason = detect(command, cwd, HOME)
    assert reason and f"searches {folder}," in reason


def _repo(path: Path, index_bytes: int) -> str:
    (path / ".git").mkdir(parents=True)
    with open(path / ".git" / "index", "wb") as f:
        f.truncate(index_bytes)
    return str(path)


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("grep -rn foo .", True),
        ("grep -rln foo --include='*.py' . | head", True),
        ("grep -rn foo", True),
        ("cd src && grep -rn foo ..", True),
        ("grep -rn foo src", False),
        ("grep -rn '<div' src", False),
        ('grep -rn ">=" src', False),
        ("grep -rn \\<foo src", False),
        ("grep -rn '<div' .", True),
        ("grep -rn foo 2>/dev/null", True),
        ("grep -rn foo src > out.txt", False),
        ("grep -rn foo src #< note", False),
        ("grep -rn 'a\\\\b' src", False),
        ("grep -rn a\\\\ src", False),
        ("grep -rn '' src", False),
        ("grep -rn '2>&1' src", False),
        ('grep -rn "2>/dev/null" src', False),
        ("grep -rn '2>&1' .", True),
        ("grep -rn foo -m2 <(ls | head)", False),
        ("grep -rFf <(cut -d, -f1 ids.csv) src", False),
        ("grep -rn $(cat pattern) src", False),
        ("grep -rn `cat pattern` src", False),
        ("grep -rn $(cat pattern) .", True),
        ("n=$((1 + 2)); grep -rn foo src", False),
        ('grep -n "a|b" -r <(gh api "x/y") | grep -in z', False),
        ("echo \"== $n $(grep -rlE \"#$n\" src | head -4 | tr 'x' ' ')\"", False),
        ('echo "== $(grep -rlE "#$n" . | head -4)"', True),
        ('f="$(dirname "$0")"; grep -rn foo "$f/src"', False),
        ('f="$(dirname "$0")"; grep -rn foo .', True),
        ("cd src && grep -rn foo .", False),
        ("git grep -n foo", False),
        ("rg foo .", False),
        ("find . -name foo.py", False),
        ("grep -n foo README.md", False),
    ],
)
def test_grep_from_the_top_of_a_large_repository(
    tmp_path: Path, command: str, denied: bool
) -> None:
    repo = _repo(tmp_path / "big", BIG_INDEX)
    reason = detect(command, repo, HOME)
    assert bool(reason) is denied
    if reason:
        assert "git grep" in reason and repo in reason
    small = _repo(tmp_path / "small", 1000)
    assert detect(command, small, HOME) is None


def test_repositories_here_say_nothing_about_another_host(tmp_path: Path) -> None:
    repo = _repo(tmp_path / "big", BIG_INDEX)
    assert detect(f"grep -rn foo {repo}", REPO, HOME)
    assert detect(f"ssh host 'grep -rn foo {repo}'", REPO, HOME) is None


def test_a_linked_worktree_of_a_large_repository(tmp_path: Path) -> None:
    _repo(tmp_path / "gitdir", BIG_INDEX)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".git").write_text("gitdir: ../gitdir/.git\n", encoding="utf-8")
    assert detect("grep -rn foo .", str(tree), HOME)
    (tree / ".git").write_text("gitdir: ../gone\n", encoding="utf-8")
    assert detect("grep -rn foo .", str(tree), HOME) is None


def test_paths_that_come_from_a_pipe_or_another_folder_are_not_judged() -> None:
    assert detect("git ls-files | xargs grep -rn foo", HOME, HOME) is None
    assert detect("env -C /srv/app find . -name x", HOME, HOME) is None


def test_check_uses_the_folder_and_home_it_is_given() -> None:
    env = {"HOME": "/srv/sam"}
    decision = guards.check("find . -name x", cwd=Path("/srv/sam"), env=env)
    assert (decision.action, decision.rule) == ("deny", "wide-search")
    assert guards.check("find . -name x", cwd=Path("/srv/sam/app"), env=env).action == (
        "allow"
    )


@pytest.mark.parametrize("mode", [None, "shadow", "enforce"])
@pytest.mark.parametrize(
    "call",
    [
        ToolUse("shell", [], "find / -name foo"),
        ToolUse("shell", None, None, {"command": "find / -name foo"}),
        ToolUse("watch", [], "run find / -name foo"),
        ToolUse("tmux", [], "new-session find / -name foo"),
    ],
)
def test_gptme_refuses_by_default(
    mode: str | None, call: ToolUse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    if mode:
        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    result = guardrail_hook(call)
    assert result is not None and result.action == ConfirmAction.SKIP
    assert not result.ends_turn
    message = result.message or ""
    assert message.startswith("Blocked: `find / -name foo` searches the whole disk")
    assert "[rule: wide-search]" in message
    # That would forbid another way to the same answer, and count towards ending
    # the session.
    assert "[policy-block]" not in message


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_gptme_lets_a_person_search_everything(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", mode)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    call = ToolUse("shell", [], "find / -name foo")
    assert guardrail_hook(replace(call, _human_approved=True)) is None
    # The card that asks for the approval says what it will cost.
    assert "searches the whole disk" in (guardrail_warning(call) or "")
    monkeypatch.setenv("GPTME_GUARDRAILS", "off")
    assert guardrail_hook(call) is None
    assert guardrail_warning(call) is None


def test_the_other_rules_still_only_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    call = ToolUse("shell", [], "git add . && cat ~/.ssh/id_rsa; ls")
    assert guardrail_hook(call) is None
    # A warning about a secret file doesn't hide the slow search next to it.
    both = ToolUse("shell", [], "cat ~/.ssh/id_rsa; find / -name foo")
    result = guardrail_hook(both)
    assert result is not None and "[rule: wide-search]" in (result.message or "")
    assert "Secret path" in (guardrail_warning(both) or "")
    # Told to enforce, it is a policy block.
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    result = guardrail_hook(both)
    assert result is not None and "[policy-block]" in (result.message or "")
    assert guardrail_warning(call) is None


def test_a_bug_in_the_rule_does_not_stop_work(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object) -> str:
        raise RuntimeError("synthetic parser failure")

    monkeypatch.setattr("gptme.guards.wide_search.detect", boom)
    assert guards.check("find / -name foo").action == "allow"
    assert guardrail_hook(ToolUse("shell", [], "find / -name foo")) is None


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("timeout 300 nice -n 10 du -sh /", True),
        ("timeout -k 5 300 ionice -c 3 du -sh ~", True),
        ("timeout -vk 5 300 du -sh /", True),
        ("timeout 10 nice -n 40 du -sh /", False),
        ("nice -n 40 timeout --signal=KILL 10s du -sh /", False),
        ("timeout --signal KILL 10s du -sh /", False),
        ("timeout .5 du -sh /", False),
        ("timeout 1e4 du -sh /", True),
        ("timeout infinity du -sh /", True),
        ("timeout $LIMIT du -sh /", False),
        ("cd ~ && rg '<div'", True),
        ("cd ~ && rg foo; echo '<done>'", True),
        ("cd ~ && rg foo 3< notes.txt", True),
        ("cd ~ && rg foo < notes.txt", False),
        ("cd ~ && rg foo 0<notes.txt", False),
        ("cd ~ && rg foo<notes.txt", False),
        ("cd ~ && rg foo <<< text", False),
        ("cd ~ && rg foo <<'EOF'\ntext\nEOF", False),
        ("bash < find.sh", False),
        ("bash <<< 'find / -name x'", True),
        ("ssh host <<< 'find . -name x'", True),
        ("cat <<< 'find / -name x'", False),
        ("sudo -C 3 find / -name x", True),
        ("sudo -D /srv/app find . -name x", False),
        ("cd ~ && env -C/srv/app find . -name x", False),
        ("fd --base-directory ~ foo", True),
        ("fd --base-directory ~ foo code/app", False),
        ("fd --base-directory /srv foo ~", True),
        ("pushd; find . -name x", False),
    ],
)
def test_timeouts_and_input_belong_to_their_own_command(
    command: str, denied: bool
) -> None:
    assert bool(detect(command, REPO, HOME)) is denied


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("bash -ce 'find / -name x'", True),
        ("bash -c -e 'find / -name x'", True),
        ("bash -o pipefail -c 'find / -name x'", True),
        ("bash --norc import.sh 'find / -name x'", False),
        ("bash -oc pipefail 'find / -name x'", True),
        ("bash -euo pipefail <<'EOF'\nfind / -name x\nEOF", True),
        ("bash --rcfile rc -O extglob <<'EOF'\nfind / -name x\nEOF", True),
        ("bash -eu import.sh <<'EOF'\nfind / -name x\nEOF", False),
        ("ssh host 'bash -euo pipefail' <<'EOF'\nfind . -name x\nEOF", True),
        ("ssh host bash -euo pipefail -s a b <<'EOF'\nfind . -name x\nEOF", True),
        ("ssh -B eth0 host 'find / -name x'", True),
        ("ssh -Tp 2222 host 'find / -name x'", True),
        ("ssh -p2222 host 'find / -name x'", True),
        ("ssh host -t 'find / -name x'", True),
        ("ssh host -p 2222 -- find / -name x", True),
        ("ssh host -t 'find /srv -name x'", False),
        ("ssh host", False),
        ("ssh", False),
    ],
)
def test_options_of_a_shell_and_ssh_are_not_the_script(
    command: str, denied: bool
) -> None:
    assert bool(detect(command, REPO, HOME)) is denied


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("cd ~ | cat; find . -name x", False),
        ("cd ~ & wait; find . -name x", False),
        ("true || cd ~; find . -name x", False),
        ("f() { cd ~; }; find . -name x", False),
        ("(cd ~); find . -name x", False),
        ("x=$(cd ~; pwd); find . -name x", False),
        ("echo '; cd ~;'; find . -name x", False),
        ("cd ~; cd -; find . -name x", False),
        ("(case $x in a) cd ~;; esac); find . -name x", False),
        ("case $x in a) cd ~;; b) ls;; esac; find . -name x", False),
        ("(cd src; case $x in a) ls;; esac); find . -name x", False),
        ("for i in 1; do case $x in a) cd ~;; esac; find . -name x; done", False),
        ("case $x in a) ls;; esac; cd ~; find . -name x", True),
        ("(cd ~; case $x in a) ls;; b) ls;; esac; find . -name x)", True),
        ("{ cd ~; }; find . -name x", True),
        ("if cd ~; then find . -name x; fi", True),
        ("if true; then cd ~; else find . -name x; fi", False),
        ("if true; then cd ~; fi; find . -name x", False),
        ("if true; then ls; fi; cd ~; find . -name x", True),
        ("cd ~; if true; then ls; fi; find . -name x", True),
        ("{ cd ~; ls; } | cat; find . -name x", False),
        ("{ cd ~; ls; } & find . -name x", False),
        ("{ cd ~; find . -name x; } | cat", True),
        ("ls | while read x; do cd ~; done; find . -name x", False),
        ("ls | { cd ~; find . -name x; }", True),
        ("ls | { cd ~; rg foo; }", False),
        ("cd src || { cd ~; find . -name x; }", True),
        ("cd src || { cd ~; }; find . -name x", False),
        ("cd ~; cd src || { echo no; exit 1; }; find . -name x", False),
        ("case $x in (a) cd ~;; (b) find . -name x;; esac", False),
        ("cd ~; case $x in (a) ls;; (b) find . -name x;; esac", True),
        ("cd ~; case $x in find) ls src;; esac", False),
        ("f() { ls; }; cd ~; find . -name x", True),
        ("f() { find / -name x; }; f", True),
        ("cd src || exit; cd ~; find . -name x &", True),
        # rg reads the rest of a script that comes from stdin.
        ("bash <<'EOF'\ncd ~; rg foo\nEOF", False),
        ("bash <<'EOF'\ncd ~; rg foo .\nEOF", True),
    ],
)
def test_only_a_cd_that_moves_the_shell_counts(command: str, denied: bool) -> None:
    assert bool(detect(command, REPO, HOME)) is denied


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("grep -r --exclude-from .gitignore foo", True),
        ("grep -r --exclude-from .gitignore foo code/app", False),
        ("rg --color always foo", True),
        ("rg --type-add 'web:*.html' -t web foo code/app", False),
        ("rg --maxdepth 2 foo", False),
        ("rg --in folders.txt foo", False),
        ("fd -C code/app foo", False),
        ("fd --and bar foo", True),
        ("du --files0-from folders.txt -c", False),
        ("du -X skip.txt code/app", False),
        ("tree --sort size code/app", False),
        ("find / -name a -exec find {} -maxdepth 1 \\;", True),
        ("find / -maxdepth 1 -exec ls {} \\;", False),
        ("find / -maxdepth", True),
        ("find --help", False),
        ("ls -R --sort size code/app", False),
    ],
)
def test_the_value_of_an_option_is_not_a_folder(command: str, denied: bool) -> None:
    assert bool(detect(command, HOME, HOME)) is denied


def test_a_project_can_be_where_homes_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert detect("rg foo .", "/home/app", "/root") is None
    assert detect("rg foo .", "/root", "/root")
    assert detect("find /home/kim -name x", REPO, HOME)
    assert detect("ssh host 'find /home/kim -name x'", REPO, "/root")
    # A container whose project is the home folder, with and without its .git.
    for command in ("rg foo .", "find ~ -name x", "cd; grep -rn foo ."):
        assert detect(command, "/app", "/app") is None
    assert detect("find / -name x", "/app", "/app")
    assert detect("rg foo .", "/srv/sam", "/srv/sam")
    home = str(tmp_path)
    assert detect("rg foo .", home, home)
    (tmp_path / ".git").mkdir()
    assert detect("rg foo .", home, home) is None
    assert detect("cd .. && rg foo /", home, home)
    # A repository here says nothing about the same folder on another host.
    monkeypatch.setattr("os.path.exists", lambda path: path == "/home/kim/.git")
    assert detect("find /home/kim -name x", REPO, HOME) is None
    assert detect("ssh host 'find /home/kim -name x'", REPO, HOME)


def test_a_folder_that_is_gone_is_not_the_whole_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone() -> str:
        raise FileNotFoundError

    monkeypatch.setattr("os.getcwd", gone)
    assert guards.check("find . -name x").action == "allow"
    assert guards.check("find . -name x", cwd=Path("/")).action == "deny"


def test_input_can_be_kept_as_words() -> None:
    command = "cat <<A | bash -s <<'B' x\none\nA\n$(two)\nB\nls"
    tokens = tokenize(command, keep_stdin=True)
    assert tokens == ["cat", "one", "|", "bash", "-s", "$(two)", "x", ";", "ls"]
    assert [t for t in tokens if isinstance(t, Stdin)] == ["one", "$(two)"]
    assert tokenize("rg a <b 2>c", keep_stdin=True) == ["rg", "a", ""]
    assert tokenize("rg a <<< 'b c' d", keep_stdin=True) == ["rg", "a", "b c", "d"]
    assert tokenize("rg a <b 2>c <<< d") == ["rg", "a"]


@pytest.mark.parametrize(
    "command",
    [
        "find . " + "-name x " * 20_000,
        "find src; " * 5_000,
        "echo $(ls) " * 2_000,
        "grep -rFf <(ls) src; " * 3_000,
        "ssh host <<A\nfind /tmp\nA\n" * 2_000,
        "find " + "$(" * 3_000,
        "find " + "$(" * 300 + "ls" + ")" * 300,
    ],
)
def test_long_commands_are_judged_quickly(command: str) -> None:
    start = time.perf_counter()
    assert detect(command, REPO, HOME) is None
    # Each takes well under a second; the rest is room for a busy CI runner.
    assert time.perf_counter() - start < 10
