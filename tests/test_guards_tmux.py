"""Tests for the tmux server guard rule.

Corpus ported from gptme-contrib #2958 and the follow-ups in #2963.
"""

from __future__ import annotations

import time

import pytest

from gptme.guards import tmux as guard


@pytest.mark.parametrize(
    "command",
    [
        "tmux kill-server",
        "TMUX_TMPDIR=/tmp/scratch/tmuxdir tmux kill-server",
        # The 2026-12-08 incident, verbatim shape.
        "cd ~/w && cp a b && grep -c x f; TMUX_TMPDIR=/tmp/s/tmuxdir tmux kill-server; "
        'tmux -L gf-fixture kill-server; pgrep -af "gf-fixture" | head',
        "tmux kill-ser",
        "tmux -f /dev/null kill-server",
        "env TMUX_TMPDIR=/tmp/x tmux kill-server",
        "env -u TMUX tmux kill-server",
        "sudo -u erb tmux kill-server",
        # Clustered short options: the cluster's last flag takes the next word.
        "sudo -Eu erb tmux kill-server",
        "env -iu TMUX tmux kill-server",
        "/usr/bin/tmux kill-server",
        "tmux ls \\; kill-server",
        "tmux kill-server 2>/dev/null || true",
        "out=$(tmux kill-server)",
        "pkill tmux",
        "pkill -f tmux",
        "pkill -9 -x tmux",
        "killall tmux",
        "pkill -f 'tmux: server'",
        "pkill tmux 2>/dev/null",
        "pkill -f 'tmux' 2>/dev/null",
        'out="$(tmux kill-server)" 2>/dev/null',
        "cat > f <<'EOF'\nharmless\nEOF\ntmux kill-server",
        # Wrappers and keywords (review P1 on #2958).
        "timeout 5 tmux kill-server",
        "TMUX_TMPDIR=/tmp/x timeout 5 tmux kill-server",
        "timeout -s KILL -k 2 5 tmux kill-server",
        "timeout --signal=TERM 5s tmux kill-server",
        "nice -n 10 tmux kill-server",
        "nice -10 tmux kill-server",
        "setsid tmux kill-server",
        "setsid -f tmux kill-server",
        "stdbuf -o0 tmux kill-server",
        "stdbuf -o 0 tmux kill-server",
        "time tmux kill-server",
        "watch -n 1 tmux kill-server",
        "doas -u erb tmux kill-server",
        "echo | xargs -I{} tmux kill-server",
        "echo | xargs -n 1 tmux kill-server",
        "command -p tmux kill-server",
        "if true; then tmux kill-server; fi",
        "while false; do tmux kill-server; done",
        "! tmux kill-server",
        "{ tmux kill-server; }",
        "env -i PATH=/usr/bin timeout 5 nice tmux kill-server",
        # tmux's own \; separator in the fallback path (review P1 on #2958).
        "tmux ls \\; kill-server 2>/dev/null",
        # Unbalanced quotes fail closed.
        "echo don't; tmux kill-server -t 'x' 2>/dev/null",
        # Sockets that still reach the user's own server.
        "tmux -L default kill-server",
        "tmux -Ldefault kill-server",
        "tmux -S /tmp/tmux-1000/default kill-server",
        'tmux -S "$TMUX" kill-server',
        "tmux -L default kill-server 2>/dev/null",
        "tmux -S /tmp/tmux-1000/default kill-server 2>/dev/null",
        # Quoted $TMUX in the fallback path (delta review on #2958).
        'tmux -S "$TMUX" kill-server 2>/dev/null',
        'tmux -S "${TMUX%%,*}" kill-server',
        # Follow-ups.
        "time -p tmux kill-server",
        "sudo --user erb tmux kill-server",
        "pkill -f /usr/bin/tmux",
        # -S beats -L whatever the order (second review round on #2958).
        "tmux -S /tmp/tmux-1000/default -L scratch kill-server",
        # Fourth review round: nested kill under an outer -L, and broad pkill patterns.
        'tmux -L scratch display-message "$(tmux kill-server)"',
        "tmux -L scratch display-message `tmux kill-server`",
        "pkill -f '.*tmux.*'",
        "pkill -f '.*tmux.*' 2>/dev/null",
        "pkill -SIGTERM tmux 2>/dev/null",
        "pkill -f 'tmux -L default'",
        "pgrep -f tmux | xargs kill",
        "kill $(pgrep tmux)",
        # Alternation can match the user's server despite a named socket (#2960).
        "pkill -f 'tmux|tmux -L scratch'",
        "tmux -L scratch -S /tmp/tmux-1000/default kill-server",
        "tmux -S /tmp/x/sock -S /tmp/tmux-1000/default kill-server",
        # Unquoted heredoc bodies run their command substitutions.
        "cat <<EOF\n$(tmux kill-server)\nEOF",
        # Quotes are literal in a heredoc body, so this substitution still runs.
        "cat <<EOF\n'$(tmux kill-server)'\nEOF",
        "cat <<EOF\nx `tmux kill-server` y\nEOF",
        "cat <<-EOF\n\t$(tmux kill-server)\n\tEOF\necho done",
        # Whole-body rule (third review round): nested and multi-line
        # substitutions, and bodies run by a shell.
        "cat <<EOF\n$(echo $(echo) && tmux kill-server)\nEOF",
        "cat <<EOF\n$(\ntmux kill-server\n)\nEOF",
        "cat <<EOF\n`\ntmux kill-server\n`\nEOF",
        "bash <<EOF\ntmux kill-server\nEOF",
        "bash <<'EOF'\ntmux kill-server\nEOF",
        "cat <<'EOF' | sh\ntmux kill-server\nEOF",
        "/bin/sh -s <<EOF\necho hi\ntmux kill-server\nEOF",
        "cat <<'EOF'\nunterminated\ntmux kill-server",
        # Follow-ups from #2960: shell headers without a space, quoted, or
        # piping on to the line after the terminator.
        "bash<<EOF\ntmux kill-server\nEOF",
        "bash<<'EOF'\ntmux kill-server\nEOF",
        '"bash" <<EOF\ntmux kill-server\nEOF',
        "'sh'<<EOF\ntmux kill-server\nEOF",
        "cat <<'EOF' |\ntmux kill-server\nEOF\nsh",
        "cat <<'EOF' | # to a shell\ntmux kill-server\nEOF\nsh",
        "cat <<'EOF' \\\n| sh\ntmux kill-server\nEOF",
        # A comment ends at the newline; '#' inside a word starts no comment.
        "ls 2>/dev/null # note\ntmux kill-server",
        "echo a#b; tmux kill-server 2>/dev/null",
        "echo ${#x} 2>/dev/null; tmux kill-server",
        "echo '#'; tmux kill-server 2>/dev/null",
        "echo don't # x\ntmux kill-server 2>/dev/null",
        # A quoted '<<' starts no heredoc, so the next lines are commands.
        'git commit -m "bash <<EOF" 2>&1\ntmux kill-server\nEOF',
        # Fallback socket precedence: -S beats -L, the last -S wins.
        "tmux -S /tmp/x/sock -L scratch -S /tmp/tmux-1000/default kill-server 2>/dev/null",
        "tmux -L scratch -S /tmp/tmux-1000/default kill-server 2>/dev/null",
        "tmux 2>/dev/null kill-server",
        # A socket flag of an earlier command does not carry past a separator.
        "tmux -L x ls; tmux kill-server 2>/dev/null",
        "tmux -L x ls && tmux kill-server 2>/dev/null",
        "tmux -L x ls\ntmux kill-server 2>/dev/null",
        # Heredoc ownership: the pipeline of the `<<`, not of the header's end.
        "(cat <<'EOF') | sh\ntmux kill-server\nEOF",
        "bash <<'EOF' && echo ok\ntmux kill-server\nEOF",
        "bash <<'EOF' \"$(date)\"\ntmux kill-server\nEOF",
        # A substitution in a later pipeline stage keeps the stage with the shell.
        "cat <<'EOF' | bash -s \"$(date)\"\ntmux kill-server\nEOF",
        "cat <<'EOF' | sh | cat \"$(date)\"\ntmux kill-server\nEOF",
        "coproc tmux kill-server",
        # A socket flag in part of a pattern does not exclude the real server.
        "pkill -f 'tmux| -L scratch'",
        "pkill -f 'tmux( -L scratch)?'",
    ],
)
def test_denied(command: str) -> None:
    assert guard.detect(command) is not None, command


@pytest.mark.parametrize(
    "command",
    [
        "tmux ls",
        "tmux -L gf-fixture kill-server",
        "env -u TMUX tmux -L gf-fixture kill-server",
        "tmux -S /tmp/x/sock kill-server",
        'tmux -S "$SOCK" kill-server',
        "tmux -Lfoo kill-server",
        "tmux -2L foo kill-server",
        "tmux -L gf-fixture kill-server 2>/dev/null",
        "tmux kill-session -t scratch",
        "tmux new-session -d -s main",
        "tmux send-keys -t main:1 'tmux kill-server' Enter",
        "echo 'never run tmux kill-server'",
        "git commit -m 'docs: warn about tmux kill-server'",
        "pkill -f 'tmux -L gf-fixture'",
        "pkill -f tmuxinator-helper",
        "ls ~/.tmux/resurrect",
        # Prose about the guard in heredocs, quotes and commit messages.
        "cat >> journal.md <<'EOF'\n- denies `tmux kill-server` without -L/-S\nEOF\necho ok",
        "cat > f <<-EOF\n\ttmux kill-server\n\tEOF\nls 2>/dev/null",
        "echo 'tmux kill-server' > notes.txt",
        'git commit -m "guard tmux kill-server" 2>&1 | tail -1',
        'git commit -m "pkill tmux is now denied" 2>&1',
        'git commit -m "pkill tmux is $bad" 2>&1',
        'pkill -f "tmux -L gf" 2>/dev/null',
        'echo "don\'t run tmux kill-server" 2>/dev/null',
        "timeout 5 tmux -L scratch kill-server",
        "timeout 5 tmux ls",
        "nice tmux -S /tmp/scratch/sock kill-server",
        "tmux -L defaults kill-server",
        "tmux -L default -S /tmp/x/sock kill-server",
        "tmux -S /tmp/tmux-1000/default-x kill-server 2>/dev/null",
        "tmux -L default-x kill-server 2>/dev/null",
        # Quoted heredoc: substitutions are literal text.
        "cat <<'EOF'\n$(tmux kill-server)\nEOF",
        # A here-string is not a heredoc header.
        "cat <<< 'tmux kill-server' 2>/dev/null",
        # Unquoted heredoc prose without a substitution is data.
        "cat >> notes.md <<EOF\nnever run tmux kill-server\nEOF",
        "ssh host <<'EOF'\nnever run tmux kill-server here\nEOF",
        "cat > f.md <<'EOF'\n$(tmux kill-server) is dangerous\nEOF\nbash f.sh",
        # False denies from #2960: comments, -S over -L in the fallback, and
        # heredoc-like text inside quotes.
        "ls 2>/dev/null # … tmux kill-server",
        "echo hi 2>&1 # pkill tmux",
        "tmux -L default -S /tmp/x/sock kill-server && echo $(date)",
        "tmux -S /tmp/x/sock -L default kill-server 2>/dev/null",
        'git commit -m "docs: mention bash <<EOF\nnever run tmux kill-server\nhere" 2>&1 | tail -1',
        "git commit -m 'a <<EOF\ntmux kill-server' 2>&1",
        # A quoted '<<EOF' used to swallow the real heredoc header below it,
        # so its literal body was scanned as commands.
        'git commit -m "guard: parse <<EOF" 2>&1\n'
        "cat > notes.md <<'EOF'\n`tmux kill-server` is denied now\nEOF",
        "cat <<'EOF' | tee x\ntmux kill-server prose\nEOF",
        # -f takes "L" as its file, so "scratch" is the tmux command and
        # kill-server only its argument: nothing is killed.
        "tmux -fL scratch kill-server 2>/dev/null",
        "cat <<'EOF' && bash y\ntmux kill-server\nEOF",
        "bash x.sh; cat <<'EOF'\ntmux kill-server\nEOF",
    ],
)
def test_allowed(command: str) -> None:
    assert guard.detect(command) is None, command


def test_own_tmux_socket_counts_as_default() -> None:
    own = "/tmp/tmux-1000/main,123,0"
    assert guard.detect("tmux -S /tmp/tmux-1000/main kill-server", own) is not None
    assert guard.detect("tmux -S /tmp/tmux-1000/main kill-server", None) is None
    assert guard.detect("tmux -S /tmp/other/sock kill-server", own) is None


def test_own_socket_by_label() -> None:
    own = "/tmp/tmux-1000/main,123,0"
    assert guard.detect("tmux -L main kill-server", own) is not None
    assert guard.detect("tmux -L main kill-server 2>/dev/null", own) is not None
    assert guard.detect("tmux -L main kill-server", None) is None
    assert guard.detect("tmux -L other kill-server", own) is None
    assert guard.detect("tmux -S /tmp/tmux-1000//main kill-server", own) is not None
    assert guard.detect("pkill -f 'tmux -L main'", own) is not None
    assert guard.detect("pgrep -f tmux", own) is None  # listing only, no kill


def test_own_tmux_socket_in_fallback_path() -> None:
    own = "/tmp/tmux-1000/main,123,0"
    cmd = "tmux -S /tmp/tmux-1000/main kill-server 2>/dev/null"
    assert guard.detect(cmd, own) is not None
    assert guard.detect(cmd, None) is None
    assert guard.detect("tmux -S /tmp/other/sock kill-server 2>/dev/null", own) is None
    # Repeated or trailing slashes still name the own socket, with redirection (#2960).
    for socket in ("/tmp/tmux-1000//main", "/tmp/tmux-1000/main/"):
        cmd = f"tmux -S {socket} kill-server 2>/dev/null"
        assert guard.detect(cmd, own) is not None
        assert guard.detect(cmd, None) is None
    assert (
        guard.detect("tmux -S /tmp/scratch/sock kill-server 2>/dev/null", own) is None
    )


@pytest.mark.parametrize(
    "command",
    [
        "tmux " * 10000,
        "tmux -L x " * 5000,
        "|" * 50000,
        "x <<EOF " + "|" * 50000 + "\nEOF",
        "'" + "tmux " * 10000,
        "<<A\n" * 12000,
        "'" + "pkill a " * 10000,
    ],
)
def test_scan_is_linear(command: str) -> None:
    # Inputs that took seconds with the old quadratic regex fallback.
    start = time.perf_counter()
    guard.detect(command)
    assert time.perf_counter() - start < 1.0


def test_pkill_regex_character_class_targets_tmux() -> None:
    assert guard.detect("pkill 'tm[u]x'") is not None
    assert guard.detect("pkill 't.ux'") is not None
    assert guard.detect("pkill python") is None


@pytest.mark.parametrize(
    "command",
    [
        "echo $((1 << (2))); pkill tmux",
        "echo $((1 << (2))); killall -9 tmux",
        # Unbalanced quote: no tokens, so the textual fallback must catch it.
        "echo 'oops; pkill tmux",
    ],
)
def test_untokenizable_command_still_denies_pkill_tmux(command: str) -> None:
    assert guard.detect(command) is not None
    assert guard.detect("echo $((1 << (2))); echo ok") is None


@pytest.mark.parametrize(
    "command",
    [
        "pkill -i TMUX",
        "pkill -if TMUX",
        "killall -I TMUX",
        "killall --ignore-case Tmux",
    ],
)
def test_case_insensitive_matching_still_denies(command: str) -> None:
    """pkill/pgrep -i and killall -I match names regardless of case."""
    assert guard.detect(command) is not None, command


@pytest.mark.parametrize(
    ("command", "denied"),
    [
        ("killall x", False),  # whole-name match: cannot hit a process named tmux
        ("killall tmux", True),
        ("killall -9 tmux", True),
        ("killall /usr/bin/tmux", True),  # a path kills every process running that file
        ("killall -9 /usr/local/bin/tmux", True),
        ("killall /usr/bin/tmuxinator", False),
        ("killall -r 'tm.x'", True),
        ("killall --regexp tm[u]x", True),
        ("killall -r x", True),  # regex `x` matches "tmux"
        ("killall -- tm.x -r", False),  # -r after -- is a literal name, not --regexp
        ("killall -r -- '-?tm.x'", True),  # pattern after -- starts with '-'
        ("pkill 'tm[u]x'", True),
    ],
)
def test_killall_matches_whole_names_unless_regexp(command, denied):
    assert (guard.detect(command) is not None) is denied


def test_tmux_tmpdir_socket_is_not_the_default_server() -> None:
    assert guard.detect('tmux -S "$TMUX_TMPDIR/scratch.sock" kill-server') is None
    assert guard.detect('tmux -S "$TMUX" kill-server') is not None
    assert guard.detect('tmux -S "${TMUX%%,*}" kill-server') is not None
