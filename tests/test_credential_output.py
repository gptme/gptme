"""Credential-output policy tests use inert source strings, never real dumps."""

import os
import shutil
import subprocess

import pytest

from gptme.hooks._credential_output import (
    _WRAPPER_LONG_OPTIONS,
    credential_output_reason,
)
from gptme.hooks.guardrails import guardrail_hook
from gptme.tools.base import ToolUse


@pytest.mark.parametrize(
    "command",
    [
        "bash -x script.sh",
        "bash -eux script.sh",
        "/bin/sh -x script.sh",
        "bash -o xtrace script.sh",
        "set -x; :",
        "set -eux",
        "set -o xtrace",
        "BASH_XTRACEFD=2 bash script.sh",
        "export BASH_XTRACEFD=2",
        "env BASH_XTRACEFD=2 bash script.sh",
        "printenv",
        "printenv OPENAI_API_KEY",
        "printenv SESSION_LABEL OPENAI_API_KEY",
        "printenv $(compgen -e)",
        'printenv "$NAME"',
        "printenv 'GITHUB_TOKEN'",
        "printenv -- -API_KEY SESSION_LABEL",
        "printenv --unexpected SESSION_LABEL",
        "printenv -$OPTIONS SESSION_LABEL",
        'printenv "-$OPTIONS" SESSION_LABEL',
        "printenv -- SESSION_LABEL -API_KEY",
        "printenv -0",
        "printenv --null",
        "printenv --",
        "env | grep '^SESSION_LABEL='",
        "env | grep -E '^(SESSION_LABEL|CARGO_TARGET_DIR)='",
        "env | grep '^PUBLIC_'",
        "printenv | grep '^SESSION_LABEL='",
        "env",
        "env -0",
        "/usr/bin/env --null",
        "set",
        "export -p",
        "declare -p",
        "typeset -p",
        # Bash prints values for `+p` too, with or without a name operand.
        "declare +p",
        "declare +p FOO",
        "typeset +p FOO",
        "bash -c 'declare +p FOO'",
        "declare -x",
        "typeset -x",
        "declare -rx",
        "declare -x | grep TOKEN",
        "shopt -os xtrace",
        "shopt -so xtrace",
        "shopt -s -o xtrace",
        "shopt -o -s xtrace",
        "export",
        "declare",
        "typeset",
        "bash --rcfile harmless.rc -x script.sh",
        "bash -O extglob -x script.sh",
        "echo $API_KEY",
        'printf "%s" "$SUPABASE_MANAGEMENT_TOKEN"',
        "bash -c 'printenv'",
        "bash -xc 'echo synthetic'",
        "echo $(printenv)",
        "sudo bash -x script.sh",
        "command printenv",
        "env A=b printenv",
        "LOCAL_FLAG=1 printenv",
        "LOCAL_FLAG=1 bash -x script.sh",
        "env -- LOCAL_FLAG=1 printenv",
        "env -uMISSING printenv",
        "env -C/tmp printenv",
        "bash -c -x 'printf synthetic'",
        'command echo "$API_KEY"',
        'env printf "%s" "$API_KEY"',
        "env bash <<'EOF'\nprintenv\nEOF",
        "bash <<'EOF'\nset -x\nEOF",
        "bash -s arg <<'EOF'\nprintenv\nEOF",
        "bash - <<'EOF'\nprintenv\nEOF",
        "bash -s -- arg <<'EOF'\nprintenv\nEOF",
        "bash -es arg <<'EOF'\nprintenv\nEOF",
        "bash -s - arg <<'EOF'\nprintenv\nEOF",
        'echo "$(printf %s "$API_KEY")"',
        'API_KEY=synthetic echo "$OTHER_TOKEN"',
        # In zsh and ksh, -F selects floating-point variables and prints values.
        "zsh -c 'typeset -F'",
        "ksh -c 'typeset -F'",
        "zsh <<'EOF'\ntypeset -F\nEOF",
        "zsh -c 'typeset -Fx'",
        "ksh -c 'typeset -F -x'",
        "zsh <<'EOF'\ntypeset -Fx\nEOF",
        "zsh -c 'typeset OPENAI_API_KEY'",
        "zsh -c 'declare GITHUB_TOKEN'",
        "zsh -c 'typeset -px OPENAI_API_KEY'",
        "zsh -c 'typeset -x +p OPENAI_API_KEY'",
        # `+m` forces matching parameters to print even inside a function.
        "zsh -c 'typeset -x +m OPENAI_API_KEY'",
        "zsh -c 'typeset +m OPENAI_API_KEY'",
        "zsh -c \"typeset -x +m '*TOKEN*'\"",
        "zsh -c 'declare -x +m GITHUB_TOKEN'",
        "zsh -c 'declare -x +p GITHUB_TOKEN'",
        "zsh -c 'typeset + -x OPENAI_API_KEY'",
        "zsh <<'EOF'\ntypeset -x +p OPENAI_API_KEY\nEOF",
        "zsh -c \"typeset -mx '*TOKEN*'\"",
        "zsh -c \"typeset -m '*TOKEN*'\"",
        "zsh <<'EOF'\ntypeset OPENAI_API_KEY\nEOF",
        "sh -c 'declare -Fx'",
        # An end-of-options marker names nothing, so these still dump.
        "export --",
        "declare --",
        "declare -- -x",
        "export -x --",
        "typeset --",
        "zsh -c 'typeset --'",
        "zsh -c 'typeset -'",
        "zsh -c 'export -'",
        # Zsh accepts a lone `+` as that marker too.
        "zsh -c 'typeset +'",
        "zsh -c 'export +'",
        "zsh -c 'declare +'",
        "zsh <<'EOF'\ntypeset +\nEOF",
        # `builtin NAME` runs the builtin with identical output.
        "builtin declare -x",
        "builtin typeset -x",
        "builtin -- export",
        # With no name operand, these options still print values.
        "export -n",
        "export -n --",
        "declare -g",
        "typeset -g",
        "declare +x",
        "declare +f",
        "declare +F",
        "declare -I",
        "builtin export -n",
        "bash -c 'builtin export -n'",
        # GNU-style long options are still option-only argv; a shell that
        # accepts them must not turn a no-name call into a dump.
        "declare --export",
        "export --no-export",
        "typeset --readonly",
        # `--` does not stop the shopt check from seeing `xtrace`.
        "shopt -o -s -- xtrace",
        "zsh -c 'typeset -g'",
        "zsh -c 'typeset +g'",
        "zsh -c 'typeset +m'",
        "zsh <<'EOF'\ntypeset +g\nEOF",
        "command builtin set",
        "builtin shopt -os xtrace",
        'builtin echo "$API_KEY"',
        # Bare readonly lists readonly variables with their values.
        "readonly",
        "readonly -p",
        "bash -c 'readonly'",
        # zsh option spellings: setopt, case and underscores are ignored.
        "zsh -c 'setopt xtrace'",
        "zsh -c 'setopt XTRACE'",
        "zsh -c 'setopt x_trace'",
        "zsh -c 'unsetopt noxtrace'",
        # zsh accepts a `no` prefix in `set -o`/`set +o` too: `set +o noxtrace`
        # unsets NO_XTRACE and enables tracing.
        "zsh -c 'set +o noxtrace'",
        "zsh -c 'set +o no_xtrace'",
        "set +o noxtrace",
        "zsh -c 'set -o x_trace'",
        "set -o XTRACE",
        "zsh --xtrace -c true",
        # Top-level text may run under zsh, where typeset/declare are the same
        # builtin and print values.
        "typeset GITHUB_TOKEN",
        "typeset -F",
        "typeset -F -x",
        "declare GITHUB_TOKEN",
        "declare -F",
        "declare -Fx",
        # `-o NAME` inside an option cluster.
        "set -eo xtrace",
        "bash -eo xtrace -c true",
        "bash -O extglob -eo xtrace script.sh",
        # `-o` inside a cluster takes the NEXT word as its value even when the
        # cluster carries an attached remainder: `bash -oc pipefail printenv`
        # sets both pipefail and -c, then runs printenv.
        "bash -oc pipefail printenv",
        "bash -oc pipefail 'printenv'",
        "bash -oce pipefail printenv",
        "bash -eco pipefail printenv",
        "bash -oc pipefail env",
        # Here-strings feed shell code like heredocs do, also behind wrappers.
        "bash <<< 'env'",
        "bash <<< printenv",
        'zsh <<< "setopt xtrace"',
        "sudo bash <<< 'env'",
        "env bash <<< printenv",
        "command -p bash <<< env",
        # A here-string after another redirect still feeds the shell; the
        # parser loses the operator, so it must be recovered from the text.
        "bash 2>&1 <<< printenv",
        "bash 2>/tmp/err <<< 'env'",
        "bash 2>&1 <<< 'printenv'",
        # Bash applies the LAST stdin redirection, so the dump after a second
        # here-string is what runs: `bash <<< : 2>&1 <<< printenv` dumps env.
        "bash <<< : 2>&1 <<< printenv",
        "bash <<< 'echo hi' 2>&1 <<< 'printenv'",
        # A child shell must not change how its earlier siblings are checked:
        # the enclosing zsh script still prints the named value on `typeset`.
        "zsh -c 'typeset GITHUB_TOKEN; bash <<EOF\n:\nEOF'",
        # A quoted `<<<` before the real operator is not the operator: bash
        # ignores a missing non-interactive rcfile and runs the here-string.
        # The ANSI-C quoting spelling parses as `ansi_c_string`, not `string`.
        "bash --rcfile 'a<<<b' 2>&1 <<< env",
        "bash --rcfile $'a<<<b' 2>&1 <<< printenv",
        # Every `find` action runs, not only the first; wrapper long options
        # take a separate value; an overridden here-string never hides the
        # command substitutions among the shell's own arguments.
        "find . -maxdepth 0 -exec true \\; -exec env \\;",
        "find . -maxdepth 0 -exec echo hi {} + -exec printenv {} +",
        'find . -maxdepth 0 -exec echo "$API_KEY" \\; -exec true \\;',
        'find . -maxdepth 0 -exec true \\; -exec printf "%s" "$API_KEY" \\;',
        "watch --interval 1 env",
        "taskset --cpu-list 0 env",
        'bash --rcfile "$(printenv)" 2>&1 <<< : <<< :',
        'bash --rcfile "$(env)" 2>&1 <<< : 2>&1 <<< :',
        # Wrappers that run their operand.
        "command -p env",
        "exec -a foo env",
        "sudo -E env",
        "sudo -u root env",
        "sudo -uroot env",
        "sudo -Eu root printenv",
        # -k/-K clear cached credentials but still run the operand.
        "sudo -k env",
        "sudo -K env",
        "sudo --chdir /tmp env",
        "sudo --chroot / env",
        "xargs --process-slot-var X env",
        "time env",
        "time -p env",
        "time -f %e env",
        "time --format %e env",
        "nohup env",
        "nice env",
        "nice -n 5 env",
        "nice -5 env",
        "timeout 5 env",
        "timeout 0.5s env",
        # GNU timeout also accepts a leading-dot fraction (verified: dumps env).
        "timeout .5s env",
        "timeout .25 printenv",
        # ... a leading plus, and the unbounded spellings.
        "timeout +5 env",
        "timeout inf env",
        "timeout infinity env",
        "timeout 1m30s env",
        "timeout -s KILL 5 env",
        "timeout --signal KILL 5 env",
        # No DURATION: timeout rejects the invocation, but the command word
        # must not be dropped as if it were one.
        "timeout -k 1 env",
        "timeout --signal KILL env",
        "timeout 5 bash -x script.sh",
        "echo | xargs env",
        "xargs -0 -n1 printenv",
    ],
)
def test_credential_output_is_blocked(command, monkeypatch):
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    result = guardrail_hook(ToolUse(tool="shell", args=[], content=command))
    assert result is not None, command
    assert "Credential output blocked" in (result.message or "")


@pytest.mark.parametrize(
    "command",
    [
        "env NAME=value python3 script.py",
        "env -i PATH=/usr/bin python3 script.py",
        "env -u TOKEN python3 script.py",
        "env --unset=TOKEN python3 script.py",
        "printenv PATH",
        "printenv HOME LANG",
        # Named non-secret operands match the echo "$NAME" rule.
        "printenv SESSION_LABEL CARGO_TARGET_DIR",
        "printenv -0 SESSION_LABEL",
        "printenv --null SESSION_LABEL",
        "printenv -- SESSION_LABEL CARGO_TARGET_DIR",
        "/usr/bin/printenv SESSION_LABEL",
        "command printenv SESSION_LABEL",
        "env -u TOKEN printenv SESSION_LABEL",
        "printenv --help",
        "printenv --version",
        'echo "${#API_KEY}"',
        "bash -c 'cat' <<'EOF'\nprintenv\nEOF",
        "set +x",
        "set +o xtrace",
        "set -- -x",
        "bash script.sh -x",
        "bash -c 'echo safe' ignored -x",
        "bash -- script.sh -x",
        "echo 'bash -x script.sh'",
        'printf "%s" "printenv"',
        "grep 'set -x' script.sh",
        "git commit -m 'use bash -x for debugging'",
        "myprintenv",
        "./script.sh -x",
        "cat <<'EOF'\nset -x\nprintenv\nEOF",
        "echo $HOME",
        'echo "$MONKEY"',
        'echo "${TOKEN:+set}"',
        'printf "%s" "${API_KEY:+present}"',
        "python3 script.py --api-key $API_KEY",
        "compgen -e",
        # Function listings and name operands print no other variable's value.
        "declare -f",
        "export -f",
        "export -nf",
        "declare -f my_function",
        "export -n FOO",
        "declare -g FOO=bar",
        "zsh -c 'typeset -f'",
        "typeset -f",
        "bash -c 'typeset -F -x'",
        "bash -c 'declare -Fx'",
        # `builtin` inside a nested shell keeps that shell's dialect: bash -F
        # lists function names only, and zsh named -x does not print.
        "bash -c 'builtin typeset -F'",
        "bash -c 'builtin declare -f'",
        "zsh -c 'builtin typeset -x OPENAI_API_KEY'",
        "declare -x FOO=bar",
        "declare -- FOO=bar",
        "declare +x FOO=bar",
        "export -- FOO=bar",
        "set --",
        "builtin shopt -s nullglob",
        "builtin cd /tmp",
        "zsh -c 'typeset OPENAI_API_KEY=synthetic'",
        "zsh -c 'typeset -x OPENAI_API_KEY=synthetic'",
        "zsh -c 'typeset -x OPENAI_API_KEY'",
        "zsh -c 'typeset -x + OPENAI_API_KEY'",
        "zsh -c 'declare -x + GITHUB_TOKEN'",
        "zsh -c 'declare -x GITHUB_TOKEN'",
        "zsh <<'EOF'\ntypeset -x OPENAI_API_KEY\nEOF",
        "zsh -c 'typeset SESSION_LABEL'",
        "bash -c 'typeset OPENAI_API_KEY'",
        # Bash rejects a lone `+` as an identifier instead of dumping.
        "bash -c 'typeset +'",
        "bash -c 'export +'",
        "bash -c 'declare +'",
        "shopt -s nullglob",
        "shopt -ou xtrace",
        "set -e",
        "set -o",
        "set -o pipefail",
        "API_KEY=synthetic echo ready",
        "API_KEY=synthetic printf '%s' ready",
        'echo "$(test -n "$API_KEY" && printf configured)"',
        'printf "%s" "$(test -n "$API_KEY" && printf configured)"',
        "bash script.sh <<'EOF'\nprintenv\nEOF",
        "bash - script.sh <<'EOF'\nprintenv\nEOF",
        "bash -sc 'cat' arg <<'EOF'\nprintenv\nEOF",
        "bash -s arg <<'EOF'\nprintf configured\nEOF",
        "readonly FOO=bar",
        "readonly -f",
        "set -eo pipefail",
        # bash consumes `-o` as the -O value and rejects it, so nothing runs.
        "bash -Oe -o pipefail -c true",
        "bash -Oe -o xtrace -c true",
        "bash -O extglob -c true",
        "set +o xtrace",
        "set -o noxtrace",
        "set +x",
        "zsh -c 'setopt extendedglob'",
        "zsh -c 'unsetopt xtrace'",
        "find . -maxdepth 0 -exec true \\; -exec echo hi \\;",
        "watch --interval 1 echo hi",
        "taskset --cpu-list 0 true",
        "bash --rcfile harmless.rc <<< : <<< :",
        "bash <<< 'echo hi'",
        "cat <<< 'env'",
        "bash 2>&1 <<< 'echo hi'",
        # The last here-string wins, so a dump before a later benign operand
        # is not the code bash runs.
        "bash <<< printenv 2>&1 <<< 'echo MARKER'",
        # A `<<<` inside a comment or heredoc body is not redirect syntax.
        "bash <<'EOF'\n# <<< bash -x\nEOF",
        # With -c or a script operand the here-string is stdin data, not code.
        "bash -c 'cat' <<< 'printenv'",
        "bash -c 'cat' 2>&1 <<< 'printenv'",
        "bash script.sh <<< env",
        "command -v env",
        "command -V printenv",
        "sudo -l",
        # -k/-K alone run no command.
        "sudo -k",
        "sudo -K",
        "sudo -E make install",
        "time make test",
        "nohup python3 server.py",
        "nice -n 5 pytest",
        "timeout 5 pytest",
        "echo hi | xargs echo",
        "xargs",
    ],
)
def test_benign_commands_are_not_credential_output(command, monkeypatch):
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is None


@pytest.mark.skipif(shutil.which("zsh") is None, reason="zsh not installed")
def test_zsh_named_x_sets_attribute_without_printing() -> None:
    """Pin the zsh semantics the named ``-x`` allowance relies on.

    zsh's ``typeset -x NAME`` only sets the export attribute; it does not echo
    the value (unlike ``-p``/``+p``/``+m``). Run a real zsh so the guard's
    exemption cannot silently become a dump on a future zsh release.
    """
    env = {**os.environ, "SYNTHETIC_TOKEN": "synthetic-value"}
    result = subprocess.run(
        ["zsh", "-c", "typeset -x SYNTHETIC_TOKEN"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == ""


def test_no_sensitive_value_in_reason_or_shadow_log(monkeypatch, caplog):
    command = "BASH_XTRACEFD=987654321 bash -x script.sh"
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    result = guardrail_hook(ToolUse(tool="shell", args=[], content=command))
    assert result is not None
    assert "987654321" not in (result.message or "")
    monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is None
    assert "Credential output blocked" in caplog.text
    assert "987654321" not in caplog.text


def _nested_bash(depth: int, command: str) -> str:
    import shlex

    for _ in range(depth):
        command = "bash -c " + shlex.quote(command)
    return command


@pytest.mark.parametrize(
    "command",
    [
        "stdbuf -oL env",
        "stdbuf -o L env",
        "setsid env",
        "setsid -w env",
        "chrt 10 env",
        "chrt -f 10 env",
        "ionice -c3 env",
        "taskset 0x3 env",
        "taskset -c 0 env",
        "taskset --cpu-list=0 env",
        "taskset --cpu-list=0 printenv",
        "flock /tmp/lock env",
        "flock -n /tmp/lock env",
        "flock -c env /tmp/lock",
        "flock /tmp/lock -c env",
        "flock /tmp/lock bash -xc 'echo hi'",
        "flock /tmp/lock bash -xc 'test -n \"$API_KEY\"'",
        "doas env",
        "doas -u root env",
        "su -c env",
        "su -cenv",
        "su -s /bin/zsh -c 'typeset API_KEY'",
        "runuser --shell=/bin/zsh -c 'typeset API_KEY'",
        "su -l root -c env",
        "runuser -u nobody -- env",
        "runuser nobody -c env",
        "script -qc env /dev/null",
        "script -q -cenv /dev/null",
        "script -qcenv /dev/null",
        "watch env",
        "watch 'env; true'",
        "watch -n 1 'true; printenv'",
        "watch --exec env",
        "watch -x env",
        "watch -n 1 env",
        "parallel env ::: a",
        "parallel 'true; printenv' ::: a",
        "parallel -j2 env ::: a b",
        "find . -exec env \\;",
        "find . -name x -execdir printenv {} +",
        "eval env",
        'eval "bash -c env"',
    ],
)
def test_runner_wrappers_do_not_hide_a_dump(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "stdbuf -oL echo hi",
        "chrt 10 echo hi",
        "ionice -p 1",
        "taskset 0x3 echo hi",
        "taskset -c 0 echo hi",
        "taskset --cpu-list=0 echo hi",
        "flock -n /tmp/lock echo hi",
        "flock /tmp/lock bash -c 'echo hi'",
        "flock /tmp/lock grep -c env notes.txt",
        "su -c 'echo hi'",
        "su '-cecho hi'",
        "script -q '-cecho hi' /dev/null",
        "watch -n 1 echo hi",
        "watch 'echo hi; true'",
        "watch --exec printf '%s' 'env; true'",
        "watch -x printf '%s' 'env; true'",
        "parallel --plain echo ::: a b",
        "find . -name x -exec echo {} \\;",
        "eval echo hi",
    ],
)
def test_runner_wrappers_around_benign_commands_pass(command: str) -> None:
    assert credential_output_reason(command) is None


def test_nesting_past_the_depth_limit_fails_closed() -> None:
    assert credential_output_reason(_nested_bash(2, "env")) is not None
    assert credential_output_reason(_nested_bash(10, "env")) is not None
    # Too deep to inspect is refused even when the payload is harmless.
    assert credential_output_reason(_nested_bash(10, "echo hi")) is not None


@pytest.mark.parametrize(
    "command",
    [
        "su -s/bin/zsh -c 'typeset API_KEY'",
        "su --shell=/bin/zsh -c 'typeset API_KEY'",
        "su --sh /bin/zsh -c 'typeset API_KEY'",
        "su -s /bin/fish -c env",
        "su -s/bin/fish -c env",
        "su -s /usr/bin/env root",
        "su --session-command env",
        "su --session-command=env root",
        "su --sess env",
        "su root -- -c env",
        "su - root -c env",
        "su -c env -- root",
        "su root <<< env",
        "su --unknown-option root",
        "runuser -u nobody env",
        "runuser -u nobody -- printenv",
        "runuser --user=nobody env",
        "runuser -s/bin/fish -c env",
        "sudo --shell env",
        "script --comm=env /dev/null",
        "watch -q 1 env",
        "watch -q1 env",
        "watch --equexit 1 env",
        "watch -d env",
        "watch -dpermanent env",
        "watch --int 1 env",
        "watch -x env",
        "watch --unknown-option 1 env",
        "watch -Z env",
        "parallel ::: env",
        "parallel -j2 ::: true printenv",
        "parallel {} ::: env",
        "parallel -I @@ @@ ::: env",
        "parallel --colsep , env ::: a",
        "parallel --colsep=, env ::: a",
        "parallel -C , env ::: a",
        "parallel --unknown-option x env ::: a",
        "parallel --arg-sep ,, env ,, a",
        "parallel ::: echo ::: env",
        "parallel <<< env",
        "parallel -q bash -c env ::: a",
        "parallel bash -c ::: env",
        "parallel -q bash -c ::: env",
        "parallel sh -c {} ::: env",
        "parallel '{} ; env' ::: true",
        "parallel {1} ::: env",
        "parallel sh -c {1} ::: env",
        "parallel sh -c {.} ::: env.txt",
        "parallel sh -c {/} ::: /x/env",
        "parallel --colsep , sh -c {2} ::: true,env",
        "parallel --colsep , sh -c {} ::: env,x",
        "su -c env --help",
        'parallel echo ::: "$API_KEY"',
        'nice parallel -j2 printf "%s" ::: a "$API_KEY"',
        "parallel sh -c 'echo {}' ::: \"$API_KEY\"",
        "POSIXLY_CORRECT=1 su root -c env --help",
        "parallel sh -c {-1} ::: env",
        "parallel sh -c {.} ::: env",
        "parallel sh -c {1} ::: true ::: env",
        "parallel sh -c '{= 1 =}' ::: env",
        "parallel --header : sh -c {cmd} ::: cmd env",
        "POSIXLY_CORRECT=1 su -p -s /bin/bash root -c env -c true",
        "su root -c true -c env",
        "runuser -s /bin/bash root -c env -c true",
        "parallel -q bash -c 'echo \"$API_KEY\"' ::: x",
        "parallel --quote bash -c 'env; true' ::: x",
        "parallel -q bash -c 'true; {}' ::: env",
        'parallel sh -c ::: "echo $API_KEY"',
        'parallel ::: "echo $API_KEY"',
        'parallel "true; {}" ::: "echo $API_KEY"',
        'parallel X=1 ::: "echo $API_KEY"',
        "parallel --colsep , '\"sh\" -c {2}' ::: true,env",
        "parallel --colsep , 's\\h -c {2}' ::: true,env",
        "parallel --colsep , \"\\$'sh' -c {2}\" ::: true,env",
        "parallel --colsep , 'true;sh -c {2}' ::: true,env",
        'parallel \'"echo"\' ::: "$API_KEY"',
    ],
)
def test_strict_wrapper_parsing_refuses(command):
    assert credential_output_reason(command) is not None
    if "parallel " in command:
        assert (
            credential_output_reason(command.replace("parallel ", "parallel --plain "))
            is not None
        )


@pytest.mark.parametrize(
    "command",
    [
        "su",
        "su - postgres",
        "su - postgres -c 'psql -l'",
        "su -s/bin/bash -c 'echo ready' nobody",
        "su --session-command='echo ready' nobody",
        "su root -- script.sh",
        "su --help",
        "runuser -u nobody -- ls -la",
        "runuser -u nobody id",
        "watch -n 5 date",
        "watch -q 3 -d 'ls | wc -l'",
        "watch --differences=permanent df -h",
        "watch -x echo env",
        "watch --version",
        "parallel --plain echo ::: env",
        "parallel --plain ::: 'echo a' 'echo b'",
        "parallel --plain {} --version ::: ls cat",
        "parallel --plain :::: commands.txt",
        "parallel --plain --colsep , echo ::: a,b",
        "parallel --plain -j 4 --halt now,fail=1 gzip ::: a b",
        "cat urls.txt | parallel --plain -j8 curl -sO",
        "parallel --plain {} :::: commands.txt",
        "parallel --plain echo {} ::: '$API_KEY'",
        "parallel --plain bash -c ::: 'echo ready'",
        "parallel --plain echo {1} {2} ::: a ::: b",
        "parallel --plain gzip -c {} '>' {.}.gz ::: a b",
        "parallel --plain --colsep , cp {1} {2} ::: a,b",
        "parallel --plain sh -c 'date' ::: a",
        'parallel --plain echo ::: "$HOME"',
        'parallel --plain curl -H "Authorization: $API_KEY" ::: https://example.com',
        'parallel --plain curl -H "Authorization: $API_KEY" ::: https://example.com/echo',
        'parallel --plain curl -H "Authorization: $API_KEY" ::: echo',
        "su postgres -s /bin/bash -c 'psql -l'",
        "parallel --plain -q bash -c 'echo ready' ::: x",
        "parallel --plain -q grep 'a b' ::: x.txt",
    ],
)
def test_strict_wrapper_parsing_allows(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "echo env | bash",
        "echo env | zsh -",
        "echo env | bash -s -- arg",
        "echo env | bash /dev/stdin",
        "echo env | bash <&0",
        "echo env | bash < /dev/stdin",
        "echo env | bash > out",
        "echo env | bash 2>&1 | cat",
        "echo env | env bash",
        "echo env | sudo bash -s",
        "echo env | sudo -s",
        "echo env | sudo -u root -i",
        "echo env | doas -s",
        "echo env | su",
        "echo env | su - root",
        "echo env | runuser root",
        "echo env | parallel --plain",
        "echo env | parallel --plain {}",
        "echo env | parallel --plain -I XX XX",
        "echo env | parallel --plain -iXX XX",
        "echo env | nice --10 bash",
        "echo env | nice -+5 bash",
        "cat commands.txt | parallel --plain {}",
        "echo env | parallel --plain --pipe bash",
        "echo env | script -q /dev/null",
        "echo env | script -q -- /dev/null",
        "echo env | bash $'/dev/stdin'",
        "echo env | source $'/dev/stdin'",
        r"echo env | bash $'/dev/std\x69n'",
        "bash <<< : < <(printf 'env\\n')",
        r"echo env | find . -maxdepth 0 -exec bash \;",
        "echo env | bash -c bash",
        "echo env | su root -c sh",
        "echo env | eval bash",
        "echo env | { bash; }",
        "echo env | while read x; do bash; done",
        "echo env | bash -s xargs",
        "echo env | echo $(bash)",
        "echo env > >(bash)",
        "bash < <(echo env)",
        "bash 0< <(echo env)",
        "echo env | bash 0<&0",
        "bash 0<<< env",
        "env 0< /dev/null",
        "env 0>&1",
        "cat <<EOF | bash\nenv\nEOF\n",
        "true | bash <<EOF\nenv\nEOF\n",
        "bash /dev/stdin <<< env",
        'echo env | bash < "/dev/stdin"',
        "echo env | bash < '/dev/stdin'",
        "echo env | bash < /dev/'stdin'",
        "echo env | bash < $'/dev/stdin'",
        # Option values and file-fed runners leave the shell on the pipe.
        "echo env | exec -a xargs bash",
        "echo env | exec -a parallel bash",
        "echo env | xargs -a /dev/null bash",
        "echo env | xargs -ra/dev/null bash",
        "echo env | xargs --arg-file /dev/null bash",
        "echo env | xargs --arg-file=/dev/null bash",
        "echo env | xargs --arg=/dev/null bash",
        "echo env | sudo xargs -a /dev/null bash",
        # tree-sitter does not see a heredoc behind an explicit descriptor 0.
        "bash 0<<EOF\nenv\nEOF\n",
        "bash 0<<-EOF\n\tenv\n\tEOF\n",
        "bash -e 0<<'EOF'\nenv\nEOF\n",
        "sudo bash 0<<EOF\nenv\nEOF\n",
        "bash 2>&1 0<<EOF\nenv\nEOF\n",
        "0<<EOF bash\nenv\nEOF\n",
        "cat 0<<EOF | bash\nenv\nEOF\n",
        "echo hi && bash 0<<EOF\nenv\nEOF\necho done",
        "echo env | source /dev/stdin",
        "echo env | . /dev/stdin",
    ],
)
def test_shell_reading_code_from_pipe_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "bash",
        "su - root",
        "sudo -s",
        "script -q /dev/null",
        "bash | cat",
        "bash script.sh",
        "echo hi | bash script.sh",
        "echo hi | bash -c cat",
        "echo hi | su root -c cat",
        "echo hi | script -qc cat /dev/null",
        "echo pw | sudo -S true",
        "echo hi | sudo -l",
        "echo hi | bash --version",
        "bash < cmds.sh",
        "echo hi | bash < cmds.sh",
        "echo hi | bash 0< cmds.sh",
        "echo hi | bash 0 < cmds.sh",
        "echo hi | { bash; } < cmds.sh",
        "echo hi | bash <<< 'echo ok'",
        "echo hi | bash <<EOF\necho ok\nEOF\n",
        "bash <<EOF | cat\necho hi\nEOF\n",
        "echo hi | cat && bash",
        "echo hi | grep bash",
        "ls | xargs bash",
        "ls | xargs -ia echo bash",
        "ls | xargs -I a bash a",
        "ls | xargs -n1 bash -a",
        "ls | sudo xargs bash",
        "ls | xargs -a list.txt echo",
        "xargs -a list.txt bash",
        "ls | exec -a name xargs bash",
        "echo hi | bash < 'cmds.sh'",
        "bash 0<<EOF\necho ok\nEOF\n",
        "cat 0<<EOF\nhello\nEOF\n",
        "echo $((0<<2))",
        "ls *.sh | parallel --plain bash",
        "cat list | parallel --plain gzip",
        "yes | parallel --plain echo",
    ],
)
def test_pipes_that_do_not_feed_shell_code_are_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize("descriptor", ["", "0", "00"])
@pytest.mark.parametrize("assignments", ["", "X=1 ", "X='a b' Y=2 "])
@pytest.mark.parametrize(
    "template",
    [
        "{a}bash {d}<<EOF\nenv\nEOF\n",
        "{a}{d}<<EOF bash\nenv\nEOF\n",
        "{a}{d}<<-'EOF' sudo bash\n\tenv\n\tEOF\n",
        "if true; then {a}{d}<<EOF bash\nenv\nEOF\nfi",
        "{a}bash {d}<<< env",
        "{a}{d}<<<env bash",
    ],
)
def test_shell_code_after_stdin_descriptor_and_assignments_is_refused(
    template, assignments, descriptor
):
    assert credential_output_reason(template.format(a=assignments, d=descriptor))


@pytest.mark.parametrize(
    "path",
    [
        "/dev/stdin",
        "/dev//stdin",
        "//dev/stdin",
        "/dev/./stdin",
        "/dev/../dev/stdin",
        "/dev/fd//0",
        "/proc//self/./fd/0",
        "/dev/std${IFS:0:0}in",
        "/dev/std$(echo in)",
        "/dev/std`echo in`",
        "/dev/std?n",
        "/dev/stdi[n]",
        "/dev/std{i..i}n",
    ],
)
@pytest.mark.parametrize(
    "template",
    [
        "echo env | bash < {p}",
        'echo env | bash < "{p}"',
        "echo env | bash 0< {p}",
        "echo env | bash 00<{p}",
        "echo env | bash {p}",
        "echo env | source {p}",
    ],
)
def test_every_spelling_of_stdin_is_refused(template, path):
    assert credential_output_reason(template.format(p=path))


def _long_option_prefixes():
    """Every unambiguous abbreviation of every long option of every wrapper."""
    for name, (flags, values) in _WRAPPER_LONG_OPTIONS.items():
        known = flags | values
        for option in sorted(known - {"--help", "--version", "--command"}):
            for end in range(3, len(option) + 1):
                prefix = option[:end]
                if prefix == option or [o for o in known if o.startswith(prefix)] == [
                    option
                ]:
                    yield name, prefix, option


@pytest.mark.parametrize(("name", "prefix", "option"), list(_long_option_prefixes()))
def test_abbreviated_long_options_hide_nothing(name, prefix, option):
    value = " 1" if option in _WRAPPER_LONG_OPTIONS[name][1] else ""
    positional = {"timeout": " 1", "chrt": " 10", "flock": " /tmp/lock"}.get(name, "")
    if name == "taskset" and option != "--cpu-list":
        positional = " 1"
    full = f"{name} {option}{value}{positional} env"
    short = f"{name} {prefix}{value}{positional} env"
    assert credential_output_reason(short) == credential_output_reason(full)


@pytest.mark.parametrize(
    "command",
    [
        "echo env | xargs --arg /dev/null bash",
        "echo env | xargs --max-a 1 -a f bash",
        "echo env | xargs --delim x -a f bash",
        "echo env | sudo --sh",
        "xargs --max-lines env",
        "xargs --eof env",
        "sudo --us root env",
        "script --c env /dev/null",
        "flock --tim 1 /tmp/lock -c env",
        "taskset --cpu 0 env",
        # Unknown or ambiguous: the command cannot be located.
        "sudo --zzz true",
        "xargs --max 1 true",
        "doas --user root true",
    ],
)
def test_long_option_bypasses_are_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "xargs --null --max-args 1 echo < f",
        "xargs --max-lines=2 echo",
        "timeout --sig TERM 5 make",
        "timeout --preserve-status 5 make",
        "sudo --user root ls",
        "sudo --preserve-env=PATH make",
        "nice --adj 5 make",
        "nice --10 make",
        "nice -+5 make",
        "stdbuf --out=L make",
        "flock --nonblock /tmp/lock make",
        "taskset --cpu-list 0 make",
        "time --verbose make",
        "cat f | bash < script.sh",
        "cat f | bash 00< script.sh",
        'cat f | bash "$SCRIPT"',
        'bash < "$SCRIPT"',
        "cat <<EOF\n00<<X\nEOF\n",
        "echo $((1|0<<2))",
        "X=1 cat <<EOF\nenv\nEOF\n",
    ],
)
def test_long_options_and_redirects_that_stay_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        f"{prefix}<<EOF bash\nenv\nEOF{suffix}"
        for prefix, suffix in [
            ("a[0]=1 ", ""),
            ("X=$((1+2)) ", ""),
            ("X=$((1+(2*3))) ", ""),
            ("X=a\\<b ", ""),
            ("X=${Y}z ", ""),
            ("{fd}<&0 ", ""),
            ("2>/dev/null ", ""),
            ("! ", ""),
            ("time ", ""),
            ("time -p X=1 ", ""),
            ("if ", "\nthen :; fi"),
            ("while X=1 ", "\ndo break; done"),
            ("until ", "\ndo :; done"),
            ("if :; then :; elif ", "\nthen :; fi"),
        ]
    ]
    + [
        f"echo env | {prefix} bash"
        for prefix in [
            "X=1 < /dev/stdin",
            "X=1 0< /dev/stdin",
            "X=1 <&0",
            "a[0]=1 <&0",
            "X=1 2>&1 < /dev/stdin",
            "{fd}<&0",
            "! X=1 <&0",
        ]
    ]
    + [
        f"echo env | {command}"
        for path in [
            "/proc/thread-self/fd/0",
            "/proc/$$/fd/0",
            "/proc/1234/fd/0",
            "/proc/self/task/12/fd/0",
            "/proc/self/root/dev/stdin",
        ]
        for command in [f"bash {path}", f"bash < {path}", f"source {path}"]
    ]
    + [
        f"echo env | {command}"
        for command in [
            'cat < /dev/null "$(bash)"',
            'echo "$(bash)" < /dev/null',
            "echo $(bash) < /dev/null",
            "X=$(bash) cat < /dev/null",
            "export X=$(bash) < /dev/null",
            '! echo "$(bash)" < /dev/null',
            "bash {fd}<&0",
        ]
    ]
    + [
        command
        for consumer in [
            "sudo -s",
            "sudo -i",
            "sudo --shell",
            "doas -s",
            "script -q /dev/null",
            "bash -c bash",
            "sh -c 'bash -s'",
            "nice sudo -s",
            "(bash)",
            "{ bash; }",
        ]
        for command in [f"{consumer} <<EOF\nenv\nEOF", f"{consumer} <<< env"]
    ]
    + [
        f"echo env | {command}"
        for shell in ["ash", "rbash", "mksh", "csh", "fish", "busybox sh"]
        for command in [shell, f"nohup {shell}"]
    ]
    + [
        f"echo env | {runner} bash"
        for runner in ["unshare -r", "chroot /", "strace -f", "setpriv --nnp"]
    ]
    + [
        f"echo env | {command}"
        for capture in ["$(cat)", "$(cat -)", "$(</dev/stdin)", "`cat`"]
        for command in [
            f'eval "{capture}"',
            f'bash -c "{capture}"',
            f"bash -c 'eval \"{capture}\"'",
        ]
    ]
    + [
        f"echo env | {command}"
        for command in [
            "bash < ../../../../dev/stdin",
            "source ../../../../dev/stdin",
            "bash ../../proc/self/fd/0",
            "bash < /dev/fd/../../self/fd/0",
            "bash 3<&0 </dev/null <&3",
            "bash 3<&0 < /dev/null 0<&3",
        ]
    ]
    + ["bash 3< <(echo env) <&3"]
    + [
        'echo env | eval "true; $(cat)"',
        "echo env | source <(cat)",
        "bash -c '. <(cat)' <<EOF\nenv\nEOF",
    ],
)
def test_blocks_stdin_shell_variants(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "flock --nonb /tmp/lock true",
        "flock --fcntl --start 0 --length 8 /tmp/lock true",
        "chrt --ext 0 true",
        "X=1 <<EOF cat\nhello\nEOF",
        "if X=1 < input grep -q x; then :; fi",
        "time X=1 2>/dev/null make test",
        "sudo -s <<EOF\nls\nEOF",
        "bash -c bash <<< ls",
        "{ cat; } <<< env",
        "echo hi | strace -f cat",
        "echo hi | strace bash -c 'echo ok'",
        'echo hi | echo "$(cat)"',
        'echo hi | bash -c \'x="$(cat)"; echo "$x"\'',
        'eval "$(ssh-agent -s)"',
        "cat < /proc/self/status",
        "echo hi | bash ../scripts/run.sh",
        "bash 3<input <&3",
    ],
)
def test_allows_stdin_shell_lookalikes(command):
    assert not credential_output_reason(command)


@pytest.mark.parametrize("descriptor", ["0<&0", "00<&0", "<&0", "X=1 0<&0"])
@pytest.mark.parametrize("trailing", ["2>&1", "2>/dev/null", "1>&2"])
@pytest.mark.parametrize(
    "template",
    ["echo env | {0} bash {1}", "{0} bash {1} <<EOF\nenv\nEOF"],
)
def test_leading_redirect_keeps_a_trailing_descriptor(template, descriptor, trailing):
    """The `2` of `2>&1` is not a word of the command being moved."""
    assert credential_output_reason(template.format(descriptor, trailing))


@pytest.mark.parametrize("runner", ["su", "runuser"])
@pytest.mark.parametrize("shell", ["fish", "csh", "tcsh"])
def test_su_refuses_a_shell_whose_options_are_not_parsed(runner, shell):
    command = f"{runner} -s /bin/{shell} -c '{shell} --command env'"
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "operand",
    [
        "",
        " -",
        " -u",
        " -- -",
        " /dev/fd/0",
        " '/dev/stdin'",
        " /proc/self/fd/0",
        " x -",
    ],
)
def test_captured_stdin_is_refused_for_every_stdin_spelling(operand):
    assert credential_output_reason(f'printf env | eval "$(cat{operand})"')
    assert credential_output_reason(f"printf env | eval `cat{operand}`")


@pytest.mark.parametrize("path", ["/dev/fd/0", "/proc/self/fd/0", "/dev//stdin"])
def test_captured_stdin_redirect_is_refused(path):
    assert credential_output_reason(f'printf env | bash -c "$(< {path})"')


@pytest.mark.parametrize("operand", ["setup.sh", "./a b.txt", "-n /etc/os-release"])
def test_captured_file_is_not_stdin(operand):
    assert credential_output_reason(f'echo hi | eval "$(cat {operand})"') is None


@pytest.mark.parametrize(
    "assignment",
    ["X='a\nb'", "X=$'a\nb'", "X=$(echo\nhi)", "X=${Y:-a\nb}", "X=`echo\nhi`"],
)
@pytest.mark.parametrize(("body", "blocked"), [("env", True), ("echo ok", False)])
def test_multiline_assignment_before_fed_shell(assignment, body, blocked):
    assert (
        bool(credential_output_reason(f"{assignment} <<EOF bash\n{body}\nEOF"))
        == blocked
    )


@pytest.mark.parametrize("descriptor", ['"3"', "'3'", "3-", '"3-"'])
def test_quoted_or_moved_saved_pipe_descriptor(descriptor):
    assert credential_output_reason(f"echo env | bash 3<&0 </dev/null <&{descriptor}")


@pytest.mark.parametrize(
    "path",
    [
        "./../../../../dev/stdin",
        ".//../dev/stdin",
        "/dev/./fd/../../self/fd/0",
        "/./dev/./fd/../../self/fd/0",
    ],
)
@pytest.mark.parametrize("redirect", ["", "< "])
def test_stdin_path_with_dot_components(path, redirect):
    assert credential_output_reason(f"echo env | bash {redirect}{path}")


@pytest.mark.parametrize("redirect", ["<&0", "0<&0", '<&"0"', "<& 0"])
def test_captured_stdin_with_descriptor_redirect(redirect):
    assert credential_output_reason(f'printf env | eval "$(cat {redirect})"')


@pytest.mark.parametrize("assignment", ["X=${A:-${B}}", "X=${A-'}'}", "X={a}{d}"])
@pytest.mark.parametrize(("body", "blocked"), [("env", True), ("echo ok", False)])
def test_nested_expansion_before_fed_shell(assignment, body, blocked):
    for command in (
        f"{assignment} <<EOF bash\n{body}\nEOF",
        f"{assignment} 0<<EOF bash\n{body}\nEOF",
        f"if true; then {assignment} <<EOF bash\n{body}\nEOF\nfi",
    ):
        assert bool(credential_output_reason(command)) == blocked, command


@pytest.mark.parametrize("shell", ["yash", "mksh", "fish"])
def test_su_refuses_shells_with_unmodelled_options(shell):
    assert credential_output_reason(f"su -s /bin/{shell} -c '{shell} --cmdline env'")


def test_nested_here_strings_stay_cheap(monkeypatch):
    from gptme.tools import shell

    calls = 0
    parse = shell._parse_bash

    def counted(source):
        nonlocal calls
        calls += 1
        return parse(source)

    monkeypatch.setattr(shell, "_parse_bash", counted)
    command = "cat"
    for _ in range(20):
        command = f"{{ {command}; }} <<<a"
    credential_output_reason(command)
    assert calls < 500  # 430,000 without the cache


@pytest.mark.parametrize("count", range(7, 10))
@pytest.mark.parametrize("prefix", ["", "bash -c "])
def test_fed_shell_at_depth_limit_fails_closed(count, prefix):
    body = "eval " * count + "bash"
    if prefix:
        body = prefix + "'" + body + "'"
    assert credential_output_reason(f"{body} <<EOF\nenv\nEOF")


@pytest.mark.parametrize("cat", ["cat", "/bin/cat", "/usr/bin/cat"])
@pytest.mark.parametrize(
    "redirect", ["", " </dev/stdin", " 0</dev/stdin", "<&0", "</dev/stdin"]
)
@pytest.mark.parametrize("consumer", ["eval", "bash -c"])
def test_captured_stdin_with_cat_path_and_glued_redirect(cat, redirect, consumer):
    assert credential_output_reason(f'echo env | {consumer} "$({cat}{redirect})"')


@pytest.mark.parametrize("cat", ["cat", "/bin/cat", "/usr/bin/cat"])
@pytest.mark.parametrize("redirect", [" </dev/null", " 0</dev/null", "</dev/null"])
def test_captured_file_redirect_does_not_read_outer_stdin(cat, redirect):
    assert credential_output_reason(f'echo hi | eval "$({cat}{redirect})"') is None


@pytest.mark.parametrize(
    "body",
    ["cat;", "cat; :", "cat\n:", "cat 2>/dev/null", "cat 3</dev/null", "cat 2>&1"],
)
@pytest.mark.parametrize("consumer", ["eval", "bash -c"])
def test_captured_stdin_statements_and_nonstdin_redirects(body, consumer):
    assert credential_output_reason(f'printf env | {consumer} "$({body})"')


@pytest.mark.parametrize("body", ["cat </dev/null; :", "cat /dev/null; :", "cat -- -n"])
def test_captured_file_statements_remain_allowed(body):
    assert credential_output_reason(f'printf env | eval "$({body})"') is None


@pytest.mark.parametrize("flags", ["-x", "-gx"])
def test_fish_export_is_not_bash_xtrace(flags):
    assert (
        credential_output_reason(f"fish -c 'set {flags} PATH /opt/bin $PATH; make'")
        is None
    )


@pytest.mark.parametrize("consumer", ["eval", "bash -c"])
def test_captured_stdin_expands_before_consumer_redirect(consumer):
    assert credential_output_reason(f'printf env | {consumer} "$(cat)" </dev/null')


@pytest.mark.parametrize("body", ["{ zsh; }", "(zsh)", "bash -c zsh"])
def test_compound_fed_code_checks_zsh_named_values(body):
    assert credential_output_reason(f"{body} <<'EOF'\ntypeset API_KEY\nEOF")
    assert credential_output_reason(f"{body} <<'EOF'\nprintf ok\nEOF") is None


@pytest.mark.parametrize("wrapper", ["command", "builtin", "env", "command --"])
def test_wrapped_cat_capture_reads_stdin(wrapper):
    assert credential_output_reason(f'printf env | eval "$({wrapper} cat)"')
    assert (
        credential_output_reason(f'printf env | eval "$({wrapper} cat /dev/null)"')
        is None
    )


def test_herestring_uses_conservative_dialect_for_nested_shell():
    assert credential_output_reason("bash -c zsh <<< 'typeset API_KEY'")
    assert credential_output_reason("bash -c zsh <<< 'printf ok'") is None


@pytest.mark.parametrize("flags", ["-x", "-gx", "--global --export"])
def test_fish_export_without_name_is_a_variable_dump(flags):
    assert credential_output_reason(f"fish -c 'set {flags}'")
