"""Credential-output policy tests use inert source strings, never real dumps."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from gptme.hooks._credential_output import (
    _WRAPPER_LONG_OPTIONS,
    _xargs_replacement,
    credential_output_reason,
)
from gptme.hooks.guardrails import guardrail_hook
from gptme.tools.base import ToolUse


@pytest.mark.parametrize(
    ("options", "replacement"),
    [
        (["-I", "ITEM", "-L", "2"], None),
        (["-iITEM", "-0l2"], None),
        (["--replace=ITEM", "--max-lines=2"], None),
        (["--replace=ITEM", "--max-lines"], None),
        (["--replace=ITEM", "--max-a=2"], None),
        (["-IITEM", "-0n2"], None),
        (["-IITEM", "-n", "2"], None),
        (["-IITEM", "-n1"], "ITEM"),
        (["--replace=ITEM", "--max-args", "1"], "ITEM"),
        (["--replace=ITEM", "--max-args=+01"], "ITEM"),
        (["-IITEM", "-n2", "-n1"], None),
        (["-L2", "--replace=ITEM"], "ITEM"),
        (["--max-args=2", "-iITEM"], "ITEM"),
        (["-l2", "-I", "ITEM"], "ITEM"),
        (["-IITEM", "-l2", "--replace"], "{}"),
        (["-IITEM", "-d", "-n2"], "ITEM"),
        (["-IITEM", "-e-n2"], "ITEM"),
    ],
)
def test_xargs_replacement_follows_gnu_mode_precedence(
    options: list[str], replacement: str | None
) -> None:
    assert _xargs_replacement(options) == replacement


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
        # `2>&1` and `>&2` are descriptor copies, not an fd prefix of the next
        # `<<<`: glued or not, the last here-string still feeds stdin.
        "bash 2>&1<<< printenv",
        "bash >&2<<< env",
        "bash <<< : 2>&1<<< printenv",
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
        'find . -execdir printf "%s" "+" "$API_KEY" {} +',
        'env A=1 find . -ok echo pre"$API_KEY" \\; -exec true \\;',
        # Primary operands can look like actions; only real actions run.
        'find . -maxdepth 0 -not -name -exec -exec echo "$API_KEY" \\; -exec echo hi \\;',
        'find . -name -exec -o -exec echo "$API_KEY" \\; -exec echo hi \\;',
        "find . -not -path -exec -exec env \\;",
        "find . ! -fstype -name -exec env \\;",
        'find . ! -fstype -name -exec echo "$API_KEY" \\;',
        'find . -ok find . -exec true {} + -exec echo "$API_KEY" {} + \\;',
        'find . -okdir sudo find . -exec true {} + -exec printf "%s" "$API_KEY" {} + \\;',
        'find . -ok find . -printf "$API_KEY" \\;',
        # `-ok`/`-okdir` prompt with their command line, even if it prints nothing.
        'find . -maxdepth 0 -ok "$API_KEY" {} \\; -exec echo ready \\;',
        'find . -maxdepth 0 -okdir "$API_KEY" {} \\; -exec echo ready \\;',
        'find . -maxdepth 0 -ok test -n "$API_KEY" {} \\;',
        'find . -maxdepth 0 -okdir sudo test -n "$API_KEY" {} \\;',
        'find . -exec find . -ok test -n "$API_KEY" {} \\; \\;',
        'find . -ok find . -exec test -n "$API_KEY" {} + -exec echo ready {} + \\;',
        'find . -okdir sudo find . -name "$API_KEY" -exec true {} + -exec echo ready {} + \\;',
        # Find's own output formats also print expanded values.
        'find . -exec echo hi \\; -printf "$API_KEY\\n"',
        'find . -printf "$API_KEY"',
        'find . -fprintf /dev/stdout "%s$API_KEY"',
        'find . -fprint "$API_KEY"',
        'find . -fprint0 "$API_KEY"',
        'find . -fls "$API_KEY"',
        'find . -fprintf "$API_KEY" "%p"',
        # One source word can expand into extra actions.
        'find . -exec echo ready \\; -name {x,-o,-printf,"$API_KEY\\n"}',
        "find . -exec echo ready \\; -name x${IFS}-o${IFS}-printf${IFS}$API_KEY",
        'find . -name {x,-o,-printf,"$API_KEY"}',
        'find . -exec test -n {x,\\;,-printf,"$API_KEY"} \\;',
        'find . -exec test -n x$SEP "$API_KEY" \\;',
        # A glob can expand to the `;` or `+` that ends an action.
        'find . -maxdepth 0 -exec true ? -printf "$API_KEY" -exec true \\;',
        'find . -maxdepth 0 -exec true {} [+] -printf "$API_KEY" -exec true {} +',
        'find . -maxdepth 0 -exec true * -printf "$API_KEY" -exec true \\;',
        # Quoted array expansions are still several words.
        'find . -maxdepth 0 -exec test -n "$@" "$API_KEY" \\; -exec echo ready \\;',
        'find . -exec test -n "${args[@]}" "$API_KEY" \\; -exec echo ready \\;',
        'find . -exec test -n "${!ref}" "$API_KEY" \\; -exec echo ready \\;',
        # Stopping, skipping or removing after output also reveals a name test.
        'find . -exec echo {} \\; -name "$API_KEY" -quit',
        'find . -exec echo {} \\; -name "$API_KEY" -prune',
        'find . -print -name "$API_KEY" -delete',
        # Output that follows a secret name test reveals what it matched.
        'find . -name "$API_KEY" -exec echo {} \\;',
        'find . -path "*$API_KEY*" -exec echo {} \\;',
        'find . -iname "${API_KEY}*" -exec sudo printf "%s" {} +',
        'find . -wholename "*$API_KEY*" -exec echo ready \\;',
        'find . -ipath "*$API_KEY*"',
        'find . -lname "$API_KEY" -maxdepth 1',
        'find . -name "$API_KEY" -print',
        'find . -name "$API_KEY" -print0',
        'find . -name "$API_KEY" -ls',
        'find . -name "$API_KEY" -printf "%p\\n"',
        'find . -name "$API_KEY" -ok true {} \\;',
        'find . -not -name "$API_KEY" -print',
        'find . -name "$API_KEY" -prune -o -print',
        'find . -name "$API_KEY" -exec find {} \\;',
        'find . -exec find . -name "$API_KEY" \\;',
        # An echo/printf action anywhere keeps the whole-command scan.
        'find . -exec test -n "$API_KEY" \\; -exec echo ready \\;',
        'find . -exec cat "$API_KEY" \\; -exec echo ready \\;',
        "find . -maxdepth 0 -exec echo r \\; -name x -exec true $';' -exec echo \"$API_KEY\" \\;",
        'find . -exec echo r \\; -name "$API_KEY" -exec ls -d {} \\;',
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
        'find . -name "$API_KEY" -exec true \\;',
        'find . -name "$API_KEY" -delete',
        'find . -print -name "$API_KEY"',
        'find . -name "$API_KEY" -exec find {} -delete \\;',
        'find . -name "${#API_KEY}" -print',
        'find . -name "{a,b}" -exec test -n "$API_KEY" \\;',
        'find . -name \\{a,b} -exec test -n "$API_KEY" \\;',
        'find "$HOME" -exec test -n "$API_KEY" \\; -print',
        "find . -name {a,b} -exec echo {} \\;",
        'find . -print -exec test -z "$API_KEY" \\;',
        'env A=1 find . -exec test -n "$API_KEY" \\; -print',
        'find . -name -exec -exec test -n "$API_KEY" \\; -print',
        'find . -path -printf -exec test -n "$API_KEY" \\; -print',
        'find . -fprintf /dev/null -exec -exec test -n "$API_KEY" \\; -print',
        'find . -printf "%p\\n" -exec test -n "$API_KEY" \\;',
        'find . -fprintf /dev/null "%p\\n" -exec test -n "$API_KEY" \\;',
        'find . ! -fstype -name -exec test -n "$API_KEY" \\; -print',
        'find . -exec find . -exec test -n "$API_KEY" {} + -print \\;',
        'find . -execdir sudo find . -name "$API_KEY" -exec true {} + -print \\;',
        'find . -maxdepth 0 -exec test -n "$API_KEY" \\;',
        'find . -maxdepth 0 -ok true {} \\; -exec test -n "$API_KEY" \\;',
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


@pytest.mark.parametrize(
    "command",
    [
        'find "$API_KEY" -maxdepth 0 -exec echo {} \\;',
        'find "$API_KEY" -maxdepth 0 -exec true \\;',
        'find "$API_KEY"',
        'env A=1 find "$API_KEY" -exec echo {} \\;',
        'find . -user "x$API_KEY" -exec echo ready \\;',
        'find . -type "$API_KEY" -exec echo ready \\;',
        'find . -perm "$API_KEY" -exec echo ready \\;',
        'find . -mtime "$API_KEY" -exec echo ready \\;',
        'find . -maxdepth "$API_KEY" -exec echo ready \\;',
        'find . -newer "$API_KEY" -exec echo ready \\;',
        'find . -newermt "$API_KEY" -exec echo ready \\;',
        'find . -regex "[$API_KEY" -exec echo ready \\;',
        'find . -exec find "$API_KEY" -exec echo {} + \\;',
    ],
)
def test_find_paths_and_diagnostic_operands_are_credential_output(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.mark.parametrize(
    "wrapper",
    [
        'env -C "$API_KEY"',
        'env -C"$API_KEY"',
        'env --chdir="$API_KEY"',
        'env -u "$API_KEY"',
        'env A="$API_KEY"',
        'nice -n "$API_KEY"',
        'nice --adjustment="$API_KEY"',
        'timeout -s "$API_KEY" 5',
        'timeout -k "$API_KEY" 5',
        'stdbuf -o "$API_KEY"',
        'ionice -c "$API_KEY"',
        'chrt "$API_KEY"',
        'taskset "$API_KEY"',
        'taskset -c "$API_KEY"',
        'flock "$API_KEY"',
        'flock -w "$API_KEY" lock',
        'sudo -u "$API_KEY"',
        'doas -u "$API_KEY"',
        'runuser -u "$API_KEY" --',
        'exec -a "$API_KEY"',
        'time -o "$API_KEY"',
        'xargs -I "$API_KEY"',
        'nohup env -C "$API_KEY"',
    ],
)
@pytest.mark.parametrize(
    "template",
    [
        "{} find . -exec echo ready \\;",
        "find . -exec {} find . -exec echo ready \\; \\;",
        "find . -exec {} true \\; -exec echo ready \\;",
    ],
)
def test_find_wrapper_operands_are_credential_output(
    wrapper: str, template: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrappers repeat their operands in diagnostics: keep the broad find check."""
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    command = template.format(wrapper)
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.mark.parametrize(
    "action",
    [
        '"$API_KEY"',
        'nohup "$API_KEY"',
        'timeout "$API_KEY"',
        'ionice -p "$API_KEY"',
        'flock "$API_KEY" -c true',
        'script -qc true "$API_KEY"',
        'su -s /bin/sh -c "$API_KEY"',
        'nohup su -s /bin/sh -c "$API_KEY"',
    ],
)
def test_find_exec_command_position_secrets_are_credential_output(
    action: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    command = f"find . -exec {action} \\; -exec echo ready \\;"
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is not None


@pytest.mark.parametrize(
    "command",
    [
        'env -C /tmp find . -exec test -n "$API_KEY" \\; -print',
        'nice -n 5 find . -exec test -n "$API_KEY" \\; -print',
        'env A="${#API_KEY}" find . -exec echo ready \\;',
        'find . -exec env A=1 test -n "$API_KEY" \\; -print',
        'find . -exec nice -n 5 test -n "$API_KEY" \\; -print',
    ],
)
def test_find_wrappers_without_secrets_are_allowed(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    assert guardrail_hook(ToolUse(tool="shell", args=[], content=command)) is None


@pytest.mark.parametrize("mode", ["path", "missing", "user", "regex"])
def test_find_discloses_synthetic_operands(mode: str, tmp_path: Path) -> None:
    """Check real find semantics without expanding or executing any live secret."""
    marker = "gptme-synthetic-operand-96114d770b44"
    if mode == "path":
        path = tmp_path / marker
        path.mkdir()
        args = [str(path), "-maxdepth", "0", "-exec", "echo", "{}", ";"]
    elif mode == "missing":
        args = [str(tmp_path / marker), "-exec", "true", ";"]
    elif mode == "user":
        args = [str(tmp_path), "-user", marker, "-exec", "echo", "ready", ";"]
    else:
        args = [str(tmp_path), "-regex", "[" + marker, "-exec", "echo", "ready", ";"]
    result = subprocess.run(
        ["find", *args], capture_output=True, text=True, check=False
    )
    assert marker in result.stdout + result.stderr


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
        "su -s /bin/fish -c 'set -S'",
        "runuser -s /bin/tcsh -c setenv",
        "su -s /usr/bin/fish root --command=env",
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


@pytest.mark.parametrize(
    "command",
    [
        # Piped input that becomes the shell's whole script, or its command word.
        "echo env | xargs -I{} sh -c {}",
        "echo env | xargs -I {} bash -c '{}'",
        "echo env | xargs -I@ sh -c @",
        "echo env | xargs -i sh -c {}",
        "echo env | xargs --replace sh -c {}",
        "echo env | xargs -I{} env sh -c '{} -x'",
        "echo env | xargs -I{} {}",
        "echo env | xargs -tI{} sh -c {}",
        "echo env | xargs -P4 -I {} sh -c {}",
        "echo env | xargs -I{} timeout 5 sh -c {}",
        "echo env | parallel --plain sh -c {}",
        "echo env | parallel --plain bash -c {.}",
        "echo env | parallel --plain -I@ sh -c @",
        # `busybox` runs the applet it is given.
        "echo env | busybox sh",
        "echo env | busybox ash",
        "busybox env",
        # Shells beyond bash/sh/dash/zsh/ksh read their code from a pipe too.
        *(
            f"echo env | {shell}"
            for shell in "ash rbash mksh yash posh csh tcsh fish".split()
        ),
        "fish -c env",
        "tcsh -c printenv",
        # A namespace/root wrapper runs its command, or `$SHELL` without one.
        "echo env | unshare sh",
        "echo env | unshare -r bash",
        "echo env | unshare --map-root-user -R /x sh",
        "echo env | unshare -r",
        "echo env | unshare",
        "echo env | unshare -l /x",
        "unshare -r env",
        "echo env | chroot / sh",
        "echo env | chroot --userspec=u:g / /bin/bash",
        "echo env | chroot /",
        "chroot / env",
    ],
)
def test_unknown_shells_and_wrappers_reading_a_pipe_are_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        'echo env | eval "$(cat)"',
        "echo env | eval `cat`",
        'echo env | eval "$(cat -)"',
        'echo env | eval "$(cat /dev/stdin)"',
        'echo env | eval "$(cat /dev//fd/0)"',
        'echo env | eval "$(cat </dev/stdin)"',
        'echo env | eval "$(</dev/stdin)"',
        'echo env | eval "$(cat | tr a-z A-Z)"',
        'echo env | eval "$(if true; then cat; fi)"',
        'echo env | eval "$(if false; then echo ok; else cat; fi)"',
        'echo env | eval "$(for x in a; do cat; done)"',
        'echo env | eval "$(while true; do cat; break; done)"',
        'echo env | eval "$(case x in x) cat;; esac)"',
        'echo env | eval "$(sh -c cat)"',
        "echo env | eval \"$(bash -c 'if true; then cat; fi')\"",
        "echo env | eval \"$(sh -c 'sh -c cat')\"",
        'echo env | eval "$(tee)"',
        'echo env | eval "$(head -n 1)"',
        'echo env | eval "$(tac -s X)"',
        'echo env | eval "$(tac --separator X)"',
        'echo env | eval "$(tac --sep=X)"',
        'echo env | eval "$(head -qn 1)"',
        'echo env | eval "$(head --line 1)"',
        'echo env | eval "$(head --byte 5)"',
        'echo env | eval "$(tail -vn 1)"',
        'echo env | eval "$(tail -s 1)"',
        'echo env | eval "$(tail --pid 123)"',
        'echo env | eval "$(cat -n)"',
        'echo env | eval "$(tail --lines 1 -)"',
        'echo env | eval "$(echo $(cat))"',
        'echo env | eval "$(cat) x"',
        'echo env | eval "$(cat)" <<< ok',
        'echo env | bash -c "$(cat)"',
        'echo env | sh -c "$(cat /dev/fd/0)"',
        'echo env | sudo bash -c "$(cat)"',
        'echo env | bash -c "echo $(cat)"',
        'echo env | { eval "$(cat)"; }',
        "echo env | source <(cat)",
        "echo env | source -- <(cat)",
        "echo env | . -- <(cat)",
        "echo env | bash -- <(cat)",
        "echo env | bash -o pipefail <(cat)",
        "echo env | . <(cat /dev/stdin)",
        "echo env | bash <(cat)",
        "echo env | $(cat)",
        # GNU's obsolete `tail +N` reads stdin like `cat`.
        'echo env | eval "$(tail +1)"',
        # A called function's body runs, so its capture counts.
        'echo env | eval "$(f() { echo "$(cat)"; }; f)"',
        # Quoting bash accepts but shlex cannot split must not fail open.
        "echo env | eval \"$(cat)\" $'#\\''",
        # A negated copier and a copier reached through eval still read stdin.
        'echo env | eval "$(! cat)"',
        'echo env | eval "$(eval cat)"',
        # A called function inside a nested shell script.
        "echo env | eval \"$(bash -c 'f() { cat; }; f')\"",
        # ANSI-C quoting must not let a wrapper's shell operand slip through.
        "echo env | sudo bash -c \"$(cat)\" $'#\\''",
        # `$'` inside quotes is literal: the substitution there still expands.
        "echo env | bash -c \"$'$(cat)'\"",
        "echo env | eval \"$'$(cat)'\"",
        "echo env | eval 'a$'\"$(cat)\"'b'",
        'echo env | eval "$(cat <(cat))"',
        'echo env | eval "$(< <(cat))"',
        'echo env | eval "$(cat < <(cat))"',
        'echo env | bash -c "$(head -n1 <(cat))"',
        "echo env | source <(cat <(cat))",
        "echo env | eval \"$(f() { cat; }; 'f')\"",
        'echo env | eval "$(f() { cat; }; \\\\f)"',
        'echo env | eval "$(f() { echo \\"$(cat)\\"; }; eval f)"',
        "echo env | eval \"$(bash -c 'f() { cat; }; \\\\f')\"",
    ],
)
def test_captured_stdin_run_as_code_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        # Nothing is piped: the substitution reads whatever stdin already is.
        'eval "$(cat)"',
        "source <(cat)",
        # Another file, or another pipeline, feeds the substitution.
        'echo env | eval "$(cat script.sh)"',
        'echo env | eval "$(cat < script.sh)"',
        'echo env | eval "$(cat script.sh -n)"',
        'echo env | eval "$(echo ok | cat)"',
        'echo env | eval "$(if true; then cat script.sh; fi)"',
        'echo env | eval "$(for x in a; do cat < script.sh; done)"',
        'echo env | eval "$(f() { cat; }; echo ok)"',
        'echo ignored | eval "$(f() { echo "$(cat)"; }; echo :)"',
        "echo env | eval \"$(sh -c 'cat script.sh')\"",
        "echo env | eval \"$(sh -c 'cat < script.sh')\"",
        "echo env | eval \"$(sh -c 'echo ok | cat')\"",
        'echo env | eval "$(head -n 1 script.sh)"',
        'echo env | eval "$(cat -n script.sh)"',
        'echo env | eval "$(tac -s X script.sh)"',
        'echo env | eval "$(head -qn 1 script.sh)"',
        'echo env | eval "$(tail -s 1 script.sh)"',
        'echo env | eval "$(tail +1 script.sh)"',
        "echo env | source <(cat script.sh)",
        'echo env | eval "$(cat <(cat script.sh))"',
        'echo env | eval "$(< <(cat script.sh))"',
        # The captured text is data: a positional argument, not the script.
        'echo env | bash -c \'echo "$1"\' _ "$(cat)"',
        'echo env | echo "$(cat)"',
        "echo env | eval echo '$(cat)'",
        "echo env | eval ls <(cat)",
        "echo env | bash -c 'echo ok' <(cat)",
        "echo hello | bash script.sh <(cat)",
        "echo hello | bash -- script.sh <(cat)",
        "echo hello | bash -o pipefail script.sh <(cat)",
        "echo hello | bash --rcfile <(cat) script.sh",
        "echo hello | source script.sh <(cat)",
        "echo hello | source -- script.sh <(cat)",
        "echo env | cat > out.txt",
        # An uncalled function inside a nested shell script is inert.
        "echo env | eval \"$(bash -c 'f() { cat; }; echo ok')\"",
        # Unsplittable quoting on a data command is not a runner.
        "echo hi | grep \"$(cat)\" $'it\\'s'",
        "echo hi | printf '%s\\n' \"$(cat)\" $'don\\'t'",
        "echo hi | grep \"$(cat $'x')\" $'it\\'s'",
    ],
)
def test_captured_stdin_used_as_data_is_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # A redirect before the code word drops only itself and its operand.
        'echo env | eval <<< x "$(cat)"',
        'echo env | bash <<< x -c "$(cat)"',
        'echo env | sh <<< x -c "$(cat)"',
        # The same without a pipe: the redirect hid the `-c` command.
        "bash <<< x -c env",
        "sh <<< x -c env",
        # A piped, captured here-string or expanding heredoc feeds a shell's stdin.
        'echo env | bash <<< "$(cat)"',
        'echo env | sh <<< "echo $(cat)"',
        'echo env | bash -s <<< "$(cat)"',
        'echo env | sudo bash <<< "$(cat)"',
        "echo env | bash <<EOF\n$(cat)\nEOF",
        "echo env | bash <<-EOF\n\t$(cat)\nEOF",
        # A redirect operand with whitespace inside a group is one operand.
        "bash <<< ${x:-a b} -c env",
        "bash <<< `a b` -c env",
        "echo env | bash <<< $(cat)$(: x)",
        # A literal operand is data, not an unfinished expansion: the words
        # after it still run.
        "eval <<< '${' env",
        "echo env | bash <<< '${' -c env",
        # A group shlex cannot split, or whose contents the old counter could
        # not track, still ends at the parsed redirect operand.
        'echo env | bash <<< "$(cat)"$( (:) )',
        'echo env | bash <<< "$(cat)"$[ 0 ]',
        # `<&0` duplicates stdin from itself, so the here-string still feeds.
        'echo hi | bash <<< "$(cat)" 0<&0',
        # A descriptor redirect feeds another fd, not stdin, so it does not
        # override the captured here-string.
        'echo env | bash <<< "$(cat)" 3<<< x',
        'echo env | bash <<< "$(cat)" 3<<EOF\nx\nEOF',
        # A copy of the here-string back onto stdin still feeds it: fd 3 saves
        # the captured text and `<&3` restores it.
        'echo env | bash <<< "$(cat)" 3<&0 <&3',
        'echo env | bash <<< "$(cat)" 3<&0 0<&3',
        'echo env | bash <<< "$(cat)" 3<&0 <&3-',
        # A quoted or expanded source is still a descriptor copy.
        'echo env | bash <<< "$(cat)" 0>&"0"',
        'echo env | bash <<< "$(cat)" 3<&0 <&"3"',
        'echo env | bash <<< "$(cat)" 3<&0 <&\\3',
        'echo env | bash <<< "$(cat)" 3<&0 <&$fd',
        # fd 3 kept the here-string while stdin was closed or replaced.
        'echo env | bash <<< "$(cat)" 3<&0 <&- <&3',
        'echo env | bash <<< "$(cat)" 3<&0 </dev/null <&3',
        # Reopening stdin by path gets the same feed back, not a new file.
        'echo env | bash <<< "$(cat)" < /dev/stdin',
        'echo env | bash <<< "$(cat)" < /proc/self/fd/0',
        'echo env | bash <<< "$(cat)" < /dev//fd/0',
        'echo env | bash <<< "$(cat)" 3<&0 < /dev/fd/3',
        'echo env | bash <<< "$(cat)" 3<&0 0< /dev/fd/3',
        'echo env | bash <<< "$(cat)" < $f',
        # A computed path may name stdin, so it keeps the captured feed too.
        'echo env | bash <<< "$(cat)" < "$(echo /dev/stdin)"',
        'echo env | bash <<< "$(cat)" < `echo /dev/stdin`',
        'echo env | bash <<< "$(cat)" < /dev/std$(echo in)',
        # A later here-string after another redirect still sees the capture.
        'echo env | bash <<< x 2>&1 <<< "$(cat)"',
        'echo env | bash 2>&1 <<< "$(cat)"',
        # The pipe survives a list in front of the redirected pipeline.
        "true && echo env | bash <<EOF\n$(cat)\nEOF",
        "false || echo env | bash <<EOF\n$(cat)\nEOF",
    ],
)
def test_captured_stdin_behind_a_redirect_or_into_shell_stdin_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        # Quoted heredoc delimiter: nothing is expanded, nothing is captured.
        "echo env | bash <<'EOF'\n$(cat)\nEOF",
        # The reader is not a shell, or the shell runs a script/-c operand.
        'echo env | cat <<< "$(cat)"',
        'echo env | grep x <<< "$(cat)"',
        'echo env | bash script.sh <<< "$(cat)"',
        "echo env | bash -c 'echo $1' _ <<< \"$(cat)\"",
        # The substitution reads a file, not the pipe.
        'echo env | bash <<< "$(cat script.sh)"',
        # Nothing is piped: `$(cat)` reads whatever stdin already was.
        'bash <<< "$(cat)"',
        "bash <<EOF\nhello\nEOF",
        # A later stdin redirect overrides the captured here-string, so the
        # captured text never reaches the shell. Bash applies the last one.
        'echo hi | bash <<< "$(cat)" 2>&1 <<< :',
        'echo hi | bash <<< "$(cat)" < /dev/null',
        'echo env | bash <<< "$(cat)" 0<<< x',
        # A copy of a later, non-captured feed replaces the captured one.
        'echo env | bash <<< "$(cat)" 3< /dev/null <&3',
        # A path that is not an fd holding the feed replaces it.
        'echo env | bash <<< "$(cat)" < file',
        'echo env | bash <<< "$(cat)" 3< /dev/stdin 0< file',
        'echo env | bash <<< "$(cat)" 0< /dev/fd/4',
    ],
)
def test_captured_stdin_into_non_code_reader_is_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "fakeroot sh -c env",
        "fakeroot -u -s /tmp/state -- env",
        "fakeroot --lib /x.so env",
        "echo env | fakeroot",
        "printf sample | xargs -iI fakeroot sh -c env",
        "fakechroot sh -c env",
        "fakechroot -c /etc/fakechroot --use-system-libs env",
        "echo env | fakechroot",
        "printf sample | xargs -iI fakechroot sh -c env",
        "proot sh -c env",
        "proot -r /srv -b /dev -0 --kill-on-exit env",
        "proot --rootfs=/srv env",
        "echo env | proot -r /srv",
        "printf sample | xargs -iI proot sh -c env",
        "firejail sh -c env",
        "firejail --noprofile --net=none -- env",
        "echo env | firejail --quiet",
        "printf sample | xargs -iI firejail sh -c env",
        "bwrap sh -c env",
        "bwrap --ro-bind / / --unshare-all --setenv A b env",
        "bwrap --overlay /a /b /c -- env",
        "bwrap --bind / / sh -c env",
        "echo env | bwrap --bind / / sh",
        "echo env | bwrap --args 0",
        "bwrap --no-such-option ls",
        "printf sample | xargs -iI bwrap sh -c env",
    ],
)
def test_fake_root_and_sandbox_runners_are_transparent(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "fakeroot dpkg-deb --build pkg",
        "fakeroot --version",
        "echo hi | fakeroot cat",
        "fakechroot ls",
        "proot -r /srv ls",
        "firejail --noprofile ls",
        "firejail --version",
        "bwrap --ro-bind / / --dev /dev ls",
        "bwrap --setenv env env ls",
        "echo hi | bwrap --bind / / cat",
    ],
)
def test_fake_root_and_sandbox_runners_allow_other_commands(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # The shell gets fixed code; replacements are separate arguments.
        """printf sample | xargs -I@ dash -c 'printf "%s" "$1"' _ @""",
        "echo hi | xargs -I{} cp {} /tmp/x",
        "echo hi | xargs sh -c 'echo $0'",
        """printf sample | parallel --plain -q dash -c 'printf "%s" "$1"' _ {}""",
        "echo hi | parallel --plain echo {}",
        "echo hi | busybox cat",
        "busybox --list",
        "unshare -r id",
        "unshare --help",
        "chroot --help",
        "chroot / ls",
        "echo hi | chroot / cat",
        "fish -c 'echo hi'",
        "echo hi | fish -c cat",
        "xargs -a files sh -c ls",
    ],
)
def test_other_uses_of_those_shells_and_wrappers_are_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "printf sample | xargs -I@ dash -c 'printf <%s> @'",
        "printf sample | xargs -I@ dash -c 'true; printf %s @'",
        "printf sample | xargs -iarg dash -c 'printf %s arg'",
        "printf sample | xargs -n1 dash -c",
        "printf sample | parallel --plain -q dash -c 'true; printf %s {}'",
        "printf sample | parallel --plain 'true; dash -c {}'",
        "printf sample | xargs -I@ fish --init-command='printf %s @' -c cat",
        "printf sample | xargs -I@ env ./sample-@",
    ],
)
def test_runner_input_in_shell_source_is_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "fish --command 'printf sample | dash'",
        "fish '--command=printf sample | dash'",
        "fish '-cprintf sample | dash'",
        "fish --init-command 'printf sample | dash' -c true",
        "fish '--init-command=printf sample | dash' hello.fish",
        "fish '-NCprintf sample | dash' -c true",
        "fish -C true -c true -C 'printf sample | dash'",
        "fish --init-c 'printf sample | dash' -c true",
        "fish -c true --command 'printf sample | dash'",
        "printf sample | fish --init-command 'printf ready'",
        "printf sample | fish --debug-output=diagnostics.log",
        "printf sample | fish -odiagnostics.log",
        "printf sample | fish --unknown-option hello.fish",
    ],
)
def test_fish_checks_all_commands_and_stdin(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "printf sample | fish --command cat",
        "printf sample | fish --command=cat",
        "printf sample | fish -c cat",
        "printf sample | fish -Nccat",
        "printf sample | fish --init-command='printf ready' --command cat",
        "printf sample | fish --debug-output diagnostics.log hello.fish",
        "printf sample | fish -c cat -- --init-command 'printf ignored'",
        "printf sample | fish --help",
    ],
)
def test_fish_preserves_data_input_and_non_option_operands(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # Without a name, fish `set` lists the selected variables with values.
        "fish -c 'set --export'",
        "fish -c 'set -x'",
        "fish -c 'set -gx'",
        "fish -c 'set -U'",
        "fish -c 'set --exp'",
        "fish -c 'set -L'",
        # `--show` prints the values it names, or every variable.
        "fish -c 'set -S API_KEY'",
        "fish -c 'set --show'",
        "fish -c 'set --show PATH API_TOKEN'",
        # fish_trace echoes each command with its arguments expanded.
        "fish -c 'set fish_trace 1'",
        "fish -c 'set -g fish_trace on'",
        "fish -c 'set {fish_trace,x} 1'",
        "fish -c 'echo 1 | read fish_trace'",
        "fish -c 'read -g fish_trace'",
        "fish -c 'read -S fish_trace'",
        "fish -c 'read --shell fish_trace'",
        "fish -c 'set --bogus FOO'",
        # A computed variable name may resolve to fish_trace.
        "fish -c 'set n fish_trace; set -gx $n 1'",
        "fish -c 'set -gx (echo fish_trace) 1'",
        "fish -c 'set (echo fish_trace) 1'",
        "fish -c 'set -g -- (echo fish_trace) 1'",
        "fish -c 'set -gx \"$n\" 1'",
        "fish -c 'set -gx fish_(echo trace) 1'",
        "fish -c 'set -g (echo fish)_trace 1'",
        "fish -c 'set -g fish_(echo tra)ce 1'",
        "fish -c 'set -g \"fish_\"(echo trace) 1'",
        "fish -c 'command true; and read -g fish_(echo trace)'",
        "fish -c 'builtin set -g fish_(echo trace) 1'",
        "fish -c 'set -g (echo fish_trace)[1] 1'",
        "fish -c 'read -g $n'",
        "fish -c 'echo 1 | read -g (echo fish_trace)'",
        # fish keywords run the command that follows them.
        "fish -c 'true; and env'",
        "fish -c 'false; or env'",
        "fish -c 'not env'",
        "fish -c 'true; and not printenv'",
        "fish -c 'not FOO=1 env'",
        "fish -c 'if not env; end'",
        "fish -c 'while true; and env; end'",
        "fish -c 'if false; else if env; end'",
        "fish -c 'begin env; end'",
        "fish -c 'true; and set fish_trace 1'",
        "fish -c 'true; and echo $API_KEY'",
        "echo env | fish -c 'true; and bash'",
        # fish's bundled `export` and `setenv` functions are `set -gx`.
        "fish -c 'export fish_trace=1; true $API_KEY'",
        "fish -c 'export FOO=1 fish_trace=1'",
        "fish -c 'export {fish_trace,x}=1'",
        "fish -c 'export $n=1'",
        "fish -c 'export (echo fish_trace)=1'",
        "fish -c 'export fish_(echo trace)=1'",
        "fish -c 'export A=1 (echo fish_trace)=1'",
        # An option after a name is passed to `set -gx`, which lists the env.
        "fish -c 'export FOO=1 -x'",
        "fish -c 'export FOO -g'",
        "fish -c 'export A=1 -L'",
        "fish -c 'export A=1 --'",
        # A leading `fish_trace=1` assignment traces the command it prefixes.
        "fish -c 'fish_trace=1 begin; true $API_KEY; end'",
        "fish -c 'fish_trace=1 true $API_KEY'",
        "fish -c 'true; and fish_trace=1 true $API_KEY'",
        "fish -c 'setenv fish_trace 1; true $API_KEY'",
        "fish -c 'setenv {fish_trace,x} 1'",
        "fish -c 'setenv $n 1'",
        "fish -c 'setenv (echo fish_trace) 1'",
        "fish -c 'setenv fish_(echo trace) 1'",
        "fish -c 'true; and setenv fish_trace 1'",
        "fish -c 'builtin set -x; export'",
        # Bare `setenv` runs `env`; bare `export` is `set -x`.
        "fish -c setenv",
        "fish -c export",
        # Loop variables and function arguments bind names like `set`.
        "fish -c 'for fish_trace in 1; true $API_KEY; end'",
        # An earlier word `for` must not consume the real keyword as its name.
        "fish -c 'echo for\nfor fish_trace in 1; true $API_KEY; end'",
        "fish -c 'echo for ;for fish_trace in 1; true $API_KEY; end'",
        "fish -c \"for 'fish_trace' in 1; true \\$API_KEY; end\"",
        "fish -c 'for \"fish_trace\" in 1; true $API_KEY; end'",
        "fish -c \"for fish_tr''ace in 1; true \\$API_KEY; end\"",
        "fish -c 'for fish_\\x74race in 1; true $API_KEY; end'",
        "fish -c 'for {fish_trace,x} in 1; end'",
        "fish -c 'for $n in 1; end'",
        "fish -c 'for fish_(echo trace) in 1; true $API_KEY; end'",
        "fish -c 'for (echo fish_trace) in 1; true $API_KEY; end'",
        "fish -c 'function f -a fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f --argument-names x fish_trace; end'",
        "fish -c 'function f --arg fish_trace; end'",
        "fish -c 'function f --argument-names=fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f --arg=fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f -afish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f -Safish_trace; true $API_KEY; end; f 1'",
        # A stray quote in an earlier string must not swallow the real header.
        'fish -c "echo \\"function\'s\\"; function f -d \\"a;b\\" -a fish_trace; true \\$API_KEY; end; f 1; echo \\"it\'s\\""',
        "fish -c 'function f -Sdafish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f -da x fish_trace; end'",
        "fish -c 'function f -a $n; end'",
        "fish -c 'function f -a fish_(echo trace); end'",
        "fish -c 'function f -a fish_\\x74race; true $API_KEY; end; f 1'",
        "fish -c 'function f -d \"a;b\" -a fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f -d \"a\nb\" -a fish_trace; true $API_KEY; end; f 1'",
        # Continuation lines join, and an unbalanced quote is not a way out.
        "fish -c 'function f -a \\\nfish_trace; true $API_KEY; end; f 1'",
        "fish -c 'for \\\nfish_trace in 1; end'",
        "fish -c 'func\\\ntion f -a fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'fo\\\nr fish_trace in 1; true $API_KEY; end'",
        "fish -c 'function f -a fish_trace \"; end'",
        # fish unquotes keywords; a quote inside a comment is not a quote.
        "fish -c \"'for' fish_trace in 1; true \\$API_KEY; end\"",
        "fish -c 'f\\or fish_trace in 1; true $API_KEY; end'",
        "fish -c '\"for\" fish_trace in 1; true $API_KEY; end'",
        "fish -c \"'function' f -a fish_trace; true \\$API_KEY; end; f 1\"",
        "fish -c '# function \"\nfunction f -a fish_trace; true $API_KEY; end; f 1\n# \"'",
        # fish decodes escapes in a name; shlex does not.
        "fish -c 'setenv fish_\\x74race 1; true $API_KEY'",
        "fish -c 'export fish_\\x74race=1; true $API_KEY'",
        "fish -c 'set fish_\\x74race 1; true $API_KEY'",
        "fish -c 'set -g fish_\\u0074race 1; true $API_KEY'",
        "fish -c 'echo 1 | read f\\164ish_trace'",
        # export and read bind every name argument, and an option value can
        # come first, so the escaped name need not be the first word.
        "fish -c 'export A=1 fish_\\x74race=1; true $API_KEY'",
        "fish -c 'echo 1 2 | read x fish_\\x74race; true $API_KEY'",
        "fish -c 'echo 1 | read -P p fish_\\x74race; true $API_KEY'",
        "fish -c 'echo 1 | read -d , fish_\\x74race; true $API_KEY'",
        # fish decodes escapes in keywords and option words too (the reviewer's
        # exact commands), so any unquoted numeric escape is refused.
        "fish -c 'f\\x6fr fish_trace in 1; true $API_KEY; end'",
        "fish -c 'functi\\x6fn f -a fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'f\\157r fish_trace in 1; true $API_KEY; end'",
        "fish -c 'f\\u006fr fish_trace in 1; true $API_KEY; end'",
        "fish -c 'function f -\\x61 fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f --\\x61rgument-names fish_trace; true $API_KEY; end; f 1'",
        "fish -c 'function f -\\141 fish_trace; true $API_KEY; end; f 1'",
        "fish -c 's\\x65t fish_trace 1; true $API_KEY'",
        "fish -c 'exp\\x6frt fish_trace=1; true $API_KEY'",
        "fish -c 'f\\x6fr fish_trace in 1; true \"$API_KEY\"; end'",
        # A wildcard in a name position expands against cwd files, and the same
        # command can create the file (the reviewer's exact commands).
        "fish -c 'touch fish_trace=1; export fish_tr*; true $API_KEY'",
        "fish -c 'touch fish_trace; setenv fish_tr* 1; true $API_KEY'",
        "fish -c 'touch fish_trace; set fish_tr* 1; true $API_KEY'",
        "fish -c 'touch fish_trace; for fish_tr* in 1; true $API_KEY; end'",
        "fish -c 'touch fish_trace; function f -a fish_tr*; true $API_KEY; end; f 1'",
        "fish -c 'touch fish_trace; set fish_trac? 1; true $API_KEY'",
    ],
)
def test_fish_variable_dumps_and_tracing_are_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "source",
    [
        # An escaped quote outside a string is a literal in fish: it must not
        # open a fake string that hides the escape up to a later real quote.
        "echo \\'; setenv fish_\\x74race 1; true $API_KEY; echo \"'\"",
        "echo \\'; export fish_\\x74race=1; true $API_KEY; echo \"'\"",
        "echo \\'; set fish_\\x74race 1; true $API_KEY; echo \"'\"",
        "echo \\'; echo 1 | read fish_\\x74race; true $API_KEY; echo \"'\"",
        'echo \\"; setenv fish_\\x74race 1; true $API_KEY; echo "\\""; echo "x"',
        # fish 3.4+ runs a command substitution inside double quotes.
        'echo "$(setenv fish_\\x74race 1)"; true $API_KEY',
    ],
)
def test_fish_escaped_quote_and_quoted_substitution_do_not_hide_escapes(
    source: str,
) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is not None


@pytest.mark.parametrize(
    "command",
    [
        # `-x` in fish exports; it is not shell tracing.
        "fish -c 'set -gx SESSION_LABEL ready'",
        "fish -c 'set --export --global SESSION_LABEL ready'",
        "fish -c 'set -x PATH $PATH /opt/bin'",
        "fish -c 'set -a PATH /opt/bin'",
        "fish -c 'set -q API_KEY'",
        # fish decodes no escape inside quotes, so a quoted value is just text.
        "fish -c \"set -l x (printf 'a\\\\x41')\"",
        "fish -c 'printf \"\\\\x41\"'",
        "fish -c 'set -e API_KEY'",
        "fish -c 'set -n'",
        "fish -c 'set -S PATH'",
        "fish -c 'read --prompt-str fish_trace LABEL'",
        "fish -c 'read --prompt-str=fish_trace LABEL'",
        "fish -c 'read -P fish_trace LABEL'",
        "fish -c 'read -Pfish_trace LABEL'",
        "fish -c 'read --prompt-str \"{label}\" LABEL'",
        "fish -c 'set -x PATH[(count $PATH)] /opt/bin'",
        "fish -c 'set -l now (date)'",
        "fish -c 'set -gx STAMP v(date)'",
        "fish -c 'read -P \"$label\" LABEL'",
        "fish -c 'true; and echo ok'",
        "fish -c 'not set -q API_KEY'",
        "fish -c 'false; or set -gx SESSION_LABEL ready'",
        "fish -c 'export SESSION_LABEL=ready'",
        "fish -c 'export PATH=/opt/bin:$PATH'",
        "fish -c 'export FOO=fish_trace'",
        "fish -c 'LABEL=ready true'",
        "fish -c 'export FOO=$API_KEY'",
        "fish -c 'export PATH=(echo /opt/bin)'",
        "fish -c 'setenv SESSION_LABEL ready'",
        "fish -c 'setenv PATH /opt/bin:$PATH'",
        "fish -c 'setenv FOO fish_trace'",
        "fish -c 'setenv FOO (date)'",
        "fish -c 'for name in a b; echo $name; end'",
        "fish -c 'for i in (seq 3); echo $i; end'",
        "fish -c 'for fish_color in 1; end'",
        "fish -c 'for \"SESSION_LABEL\" in 1; true $API_KEY; end'",
        "fish -c \"for SESSION_''LABEL in 1; true \\$API_KEY; end\"",
        "fish -c 'function f; echo hi; end; f'",
        "fish -c 'function f -a first second; echo $first; end; f 1 2'",
        "fish -c 'function fish_trace_hook -d \"hook\"; end'",
        "fish -c 'function f -w git; end'",
        "fish -c 'function f --argument-names=label; true $label; end; f 1'",
        "fish -c 'function f -alabel; true $label; end; f 1'",
        "fish -c 'function f -Salabel; true $label; end; f 1'",
        'fish -c "echo \\"function\'s\\"; function f -d \\"a;b\\" -a label; true \\$label; end; f 1; echo \\"it\'s\\""',
        "fish -c 'git commit -m \"fix for parser\"'",
        "fish -c 'echo \"ready for launch\"'",
        "fish -c 'function f -d \"a;b\" -a label; true $label; end; f 1'",
        "fish -c 'function f -d \"a\nb\" -a label; true $label; end; f 1'",
        # A later substitution on another line or after `&&`/`|` is not a name.
        "fish -c 'export FOO=1\necho (date)'",
        "fish -c 'export FOO=1 && echo (date)'",
        "fish -c 'export FOO=1 | string upper (date)'",
        "fish -c 'set FOO 1; echo done'",
    ],
)
def test_fish_assignments_and_queries_are_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "tcsh -c setenv",
        "csh -c setenv",
        "tcsh -c set",
        "tcsh -c 'set -r'",
        "tcsh -c 'set echo'",
        "tcsh -c 'set echo = 1'",
        "tcsh -c 'set foo= echo'",
        "csh -c 'set foo=1 echo'",
        "tcsh -c 'set {echo,x}'",
        "tcsh -c '@'",
        "tcsh -c '@ echo = 1'",
        "tcsh -c '@ echo++'",
        "tcsh -c '@ echo+=1'",
        # A computed target may name echo (gptme/gptme#5625); confirmed on
        # tcsh 6.24 and bsd-csh: `set x = echo; set $x` enables echo.
        "tcsh -c 'set x = echo; set $x; true $API_KEY'",
        "tcsh -c 'set x = echo; set ${x} = 1'",
        "csh -c 'set y = 1 $x'",
        "tcsh -c '@ $x = 1'",
        # `@` keeps assigning after each expression: later targets count.
        "tcsh -c '@ x = 1 echo = 1'",
        "tcsh -c '@ x = 1 echo=1'",
        "tcsh -c '@ x++ echo++'",
        "tcsh -c '@ x = 2 * 3 echo += 1'",
        "tcsh -c '@ x = ! 0 echo = 1'",
        "tcsh -c '@ x = -e /etc echo = 1'",
        # tcsh's permission inquiry takes a mode: `-P22`, `-P22:`, `-P:`.
        # Confirmed on tcsh 6.24.10 and 6.24.07: echo turns on.
        "tcsh -c '@ x = -P22 /etc echo = 1'",
        "tcsh -c '@ x = -P644: /etc echo = 1'",
        "tcsh -c '@ x = -P: /etc echo = 1'",
        "tcsh -c '@ x = 1 $e = 2'",
        # tree-sitter-bash ends the command at a csh list or a parenthesis.
        "tcsh -c '@ x = ( 1 + 2 ) echo = 1'",
        "tcsh -c '@ a = ( $i < 3 && $j >= 1 ) echo = 1'",
        "tcsh -c 'set x = (a b) echo'",
        "csh -c 'set x=(a b) echo; true'",
        "tcsh -c 'set x = (a ; b) echo'",
        "tcsh -c 'set y = \"a;b\" echo'",
        # A quoted or escaped "(" is a scalar value, not a list delimiter.
        "tcsh -c 'set x = \"(\" echo; true $API_KEY'",
        'tcsh -c \'set x = "(" echo y = ")"\'',
        "tcsh -c 'set x = \\( echo'",
        "tcsh -c 'set x = (a b) \\\necho'",
        "tcsh -c '@ x = { true } echo = 1'",
        "tcsh -c '@ x = 1 + { true } echo = 1'",
        # dolet re-reads a glued value as the first expression word, so a
        # glued prefix operator still owes an operand.
        "tcsh -c '@ x=-e /etc echo=1; true $API_KEY'",
        "tcsh -c '@ x=-P22 /etc echo=1; true $API_KEY'",
        "tcsh -c '@ x=! 0 echo=1'",
        "tcsh -c '@ x=- 1 echo=1'",
        "tcsh -c '@ x =! 0 echo = 1'",
        "tcsh -c '@ x+=! 0 echo=1'",
        "tcsh -c '@ x={ true } echo=1'",
        # A redirect outside parentheses takes only its filename.
        "tcsh -c 'set x = (a b) > /dev/null echo; true $API_KEY'",
        "tcsh -c '@ x = ( 1 ) >/dev/null echo = 1'",
        "tcsh -c '>/dev/null set x = (a b) echo'",
        "tcsh -c 'set x = (a b) >>&! log echo'",
        "tcsh -c 'set x = (a b) < \"in file\" echo'",
        "echo setenv | csh -",
        "echo setenv | tcsh -",
        "csh - <<< setenv",
        "tcsh - <<EOF\nsetenv\nEOF",
        # -x/-X echo each command after substitution.
        # `{ command }` ends at the first `}`, so the next word is a target.
        "tcsh -c '@ x = { true { } echo = 1; true $API_KEY'",
        "tcsh -c '@ x = { true \\{ } echo = 1; true $API_KEY'",
        # `$<` as a value does not hide a later echo target.
        "tcsh -c 'set x = $< echo; true $API_KEY'",
        "tcsh -c 'set x=$< echo; true $API_KEY'",
        "tcsh -c 'set x=$< echo'",
        # A quoted or escaped backquote does not open a command.
        "tcsh -c 'set x = \"`\" echo; true $API_KEY'",
        'tcsh -c \'set x = "`" echo "`"; true $API_KEY\'',
        "tcsh -c 'set x = \\` echo \\`; true $API_KEY'",
        "tcsh -x -c 'echo hi'",
        "csh -X -c 'echo hi'",
        "tcsh -c 'echo hi' -x",
        # -i/-t/-s keep stdin as the command source; the operand is argv.
        "echo env | tcsh -i x",
        "echo env | csh -t x",
        "echo env | tcsh -s x",
        "echo env | tcsh -ix",
        "tcsh -i x <<EOF\nenv\nEOF",
        "tcsh -z -c 'echo hi'",
    ],
)
def test_csh_dumps_tracing_and_stdin_code_are_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "tcsh -c 'setenv SESSION_LABEL ready'",
        "tcsh -c 'set foo = echo'",
        "tcsh -c 'set foo=ready'",
        "tcsh -c 'set echo_style=bsd'",
        "tcsh -c '@ counter = 1'",
        "tcsh -c '@ counter++'",
        # Computed indexes, values and expression operands are not targets.
        "tcsh -c 'set list[$i] = 1'",
        "tcsh -c 'set y = $x'",
        "tcsh -c 'set y = `echo echo`'",
        # A variable inside a backquoted value is part of the command.
        "tcsh -c 'set files = `ls $dir`'",
        "tcsh -c 'set files = `ls $dir $other`'",
        "tcsh -c '@ n = `expr $n + 1`'",
        # `$<` reads stdin; it is a value, not a redirect.
        "tcsh -c 'set name = $<; echo \"Hello $name\"'",
        "tcsh -c 'set name=$<; echo \"Hello $name\"'",
        # A redirect inside a backquoted value belongs to that command.
        "tcsh -c 'set n = `grep $pat < $file`'",
        "tcsh -c 'set n = `grep $pat > $file`'",
        "tcsh -c 'set name = $<\necho hi'",
        "tcsh -c 'set list = (a echo b)'",
        "tcsh -c 'set list=(a echo) y = 1; true'",
        "tcsh -c 'set x = (a b); echo hi'",
        "tcsh -c 'set x = (a b) && echo hi'",
        "tcsh -c '@ i = $i + 1'",
        "tcsh -c '@ i[$j] = $i[$j] * 2 + 1'",
        "tcsh -c '@ a = 1 b = 2'",
        "tcsh -c '@ x+=1 y++'",
        "tcsh -c '@ a = ( $i <= $j ) && echo hi'",
        "tcsh -c '@ a = ( $i < 3 && $j > 1 )'",
        "tcsh -c 'set x = 1 # echo'",
        'tcsh -c \'set x = "(" y = ")"\'',
        "tcsh -c '@ x=-1 y=2'",
        "tcsh -c '@ x=! 0 y=1'",
        "tcsh -c 'set x = (a b) > echo'",
        "tcsh -c 'set x = (a b) > /dev/null; echo hi'",
        "echo env | tcsh - script.csh",
        "tcsh -c cat - <<< setenv",
        "tcsh -fc 'echo hi'",
        "tcsh -cf 'echo hi'",
        "tcsh --help",
        "echo env | tcsh x",
        "echo env | csh -b x",
        "echo env | tcsh -c 'cat'",
    ],
)
def test_csh_assignments_and_script_files_are_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # util-linux takes a namespace file only as `--mount=FILE`: `-m/run/l`
        # is an invalid option, not `-m` followed by a value-taking `-l`.
        "unshare -m/run/l env",
        "unshare -u/x/w env",
        "unshare -i/run/S env",
        "unshare -mz env",
    ],
)
def test_unshare_unknown_short_options_are_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    ["unshare -rm true", "unshare -R/srv/root true", "unshare --mount=/run/l true"],
)
def test_unshare_known_short_options_are_allowed(command: str) -> None:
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
    positional = {
        "timeout": " 1",
        "chrt": " 10",
        "flock": " /tmp/lock",
        "chroot": " /",
    }.get(name, "")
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


class _SliceSpy(bytes):
    """bytes that remembers the longest slice read from it."""

    longest = 0

    def __getitem__(self, key):
        part = super().__getitem__(key)
        if isinstance(key, slice):
            type(self).longest = max(type(self).longest, len(part))
        return part


@pytest.mark.parametrize(
    "template",
    [
        'set x = "{p}" ; echo y',
        "set x = {p}\\ echo y",
        "set x = {p} ; echo y",
        "set x = {p} # echo y",
        "set x = ({p} b) echo y",
        "set x = `{p}` ; echo y",
        "set x = {p}$< echo y",
        "@ a = {p} < 3 && 1 ; echo y",
        "set x = {p} > /dev/null echo y",
    ],
)
@pytest.mark.parametrize("pad", range(4070, 4100))
def test_csh_statement_window_matches_the_whole_tail(template, pad):
    from gptme.hooks._credential_shells import (
        csh_statement_args,
        csh_statement_args_at,
    )

    # The padding is inside the statement, so its quote, escape, separator or
    # comment lands on each byte around the first 4096-byte window edge, with
    # more statements after it: a window that stopped early would see another
    # word.
    statement = template.format(p="a" * pad)
    source = (f"{statement}\n" + "set z = 1\n" * 600).encode()
    offset = 7
    shifted = (" " * offset).encode() + source
    assert csh_statement_args_at(shifted, offset) == csh_statement_args(source.decode())


def test_csh_statement_that_runs_past_the_window_is_read_whole():
    from gptme.hooks._credential_shells import csh_statement_args_at

    value = "a" * 50_000
    assert csh_statement_args_at(f'set x = "{value}"\nset y = 1\n'.encode(), 0) == [
        "set",
        "x",
        "=",
        value,
    ]
    # An unclosed quote reaches the end of the source: still None.
    assert csh_statement_args_at(f'set x = "{value}'.encode(), 0) is None


def test_csh_set_lines_do_not_decode_the_rest_of_the_script():
    from gptme.hooks._credential_shells import csh_statement_args_at

    source = _SliceSpy(("set x = 1\n" * 50_000).encode())
    _SliceSpy.longest = 0
    assert csh_statement_args_at(source, 0) == ["set", "x", "=", "1"]
    assert _SliceSpy.longest <= 4096


# Words tree-sitter folds into a redirect are still the command's arguments.
@pytest.mark.parametrize(
    "command",
    [
        'echo env | eval 2>&1 "$(cat)"',
        'echo env | eval 2>&- "$(cat)"',
        'echo env | eval <&- "$(cat)"',
        "bash 2>&- -c env",
        'echo env | bash <<< "$(cat)"$(: <<< x) 2>/dev/null',
        'echo env | bash <<< "$(cat)"$(: <<< x)',
        'echo env | bash <<< "$(cat)" 2> >(cat <<< x >&2)',
        "bash 2>&1 -c env",
        "bash &>/dev/null -c env",
        "bash <<< x 2>&1 -c env",
        "bash <<< x < f -c env",
        "bash 3<&0 -c env",
        "bash <<EOF -c env\nx\nEOF\n",
    ],
)
def test_words_after_a_redirect_are_still_arguments(command):
    assert credential_output_reason(command) is not None


# Captured stdin handed to any command that runs its stdin as code.
@pytest.mark.parametrize(
    "command",
    [
        'echo env | source /dev/stdin <<< "$(cat)"',
        'echo env | . /dev/stdin <<< "$(cat)"',
        'echo env | sudo -s <<< "$(cat)"',
        'echo env | bash -c bash <<< "$(cat)"',
        'echo env | bash <<< "$(cat)" {fd}>/dev/null',
        "echo env | bash {fd}<&0",
        # A body that will not split must not hide the captured feed.
        "echo env | bash -s $'a\\'b' <<EOF\n$(cat)\nEOF\n",
        "echo env | bash $'\\'' <<EOF\n$(cat)\nEOF\n",
    ],
)
def test_captured_stdin_run_as_code_through_any_runner(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "cat <<EOF > f\nx\nEOF\n",
        'grep x <<< "$y"',
        "python - <<EOF\nprint(1)\nEOF\n",
        "echo hi > f foo",
        "ls 2>&1 -la",
        "echo x | bash <<'EOF'\n$(cat)\nEOF\n",
    ],
)
def test_redirect_words_do_not_add_false_positives(command):
    assert credential_output_reason(command) is None
