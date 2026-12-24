"""Credential-output policy: runners and redirect-first spellings (gptme#5595)."""

import shlex

import pytest

from gptme.guards._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        # strace and setpriv run their command, which reads the pipe as code.
        "echo env | strace bash",
        "echo env | strace -f -o /dev/null bash",
        "echo env | strace -fo/dev/null sh",
        "echo env | strace -e trace=execve --output /dev/null bash",
        "echo env | strace --output=/dev/null -s 64 bash",
        "strace -f env",
        "echo env | setpriv bash",
        # strace runs a `|cmd` / `!cmd` output name through `sh -c` (verified
        # against strace 6.8), so that command is checked too.
        "strace -o '|env' true",
        "strace -o '!printenv' true",
        "strace --output='|env' true",
        "strace -fo'|env' true",
        "strace -o '|sh' true",
        # shlex keeps the `$` of ANSI-C / locale quoting; bash drops it.
        "strace -o $'|env' true",
        "strace --output=$'|env' true",
        "strace -o$'|env' true",
        "strace -o $'!printenv' true",
        "strace -o $'\\x7cenv' true",
        "strace -o $'\\041printenv' true",
        "strace -o '|set -o xtrace; : $GITHUB_TOKEN' true",
        # /proc/thread-self/fd/N copies a descriptor like /proc/self/fd/N.
        'echo env | bash <<< "$(cat)" 3<&0 </proc/thread-self/fd/3',
        # An attached trace assignment (`-E VAR=x` spaced was already caught).
        "strace -Efish_trace=1 fish -c true",
        "strace -fEfish_trace=1 fish -c true",
        "strace --env=BASH_XTRACEFD=2 bash -c true",
        # getopt_long abbreviations: strace accepts `--en=` / `--e=` for `--env=`.
        # (`--out=` is ambiguous with `--output-append-mode`, so it is refused as
        # an unknown option, not read as `--output`.)
        "strace --en=fish_trace=1 fish -c true",
        "strace --e=BASH_XTRACEFD=2 bash -c true",
        "strace --out='|env' true",
        "echo env | setpriv --reuid 1000 --regid 1000 --init-groups bash",
        "echo env | setpriv --nnp --inh-caps=-all sh",
        "setpriv --reset-env env",
        # bash bracket expressions that fnmatch reads differently.
        "echo env | bash ../de[^x]/stdin",
        "echo env | bash ../d[[:alpha:]]v/stdin",
        # A default value is a literal path when the variable is unset.
        "echo env | bash ${S:-/dev/stdin}",
        "echo env | bash ${S-../dev/stdin}",
        "echo env | bash ${S:=${T:-/dev/stdin}}",
        "echo env | bash ${S:-${T:-${U:-/dev/stdin}}}",
        "echo env | bash ${A:-/dev/stdin}${B}",
        # Past the brace limit a group still may hold a `/`.
        "echo env | bash ../{dev/stdin," + ",".join(map(str, range(70))) + "}",
        # A stdin path spelled through the calling thread.
        "echo env | bash /proc/thread-self/fd/0",
        # A relative spelling resolves to stdin when the cwd is `/` or a
        # top-level directory.
        "echo env | bash ../dev/stdin",
        "echo env | bash dev/./stdin",
        "echo env | bash ../../proc/self/fd/0",
        "echo env | bash < ../dev/stdin",
        # A glob in a relative spelling can expand to stdin as well.
        "echo env | bash ../dev/std?n",
        "echo env | bash ../../proc/self/fd/?",
        "echo env | bash ../d?v/stdin",
        "echo env | bash ../de[v]/stdin",
        "echo env | bash ../*/stdin",
        "echo env | bash ../{dev,x}/stdin",
        "echo env | bash ../dev/$S",
        "echo env | bash ../dev/${S}",
        "echo env | bash $D/stdin",
        "echo env | bash ${D}/stdin",
        "echo env | bash ../{,}{,}{,}{,}{,}{,}{,}{dev,{x,y}}/stdin",
    ],
)
def test_runners_feeding_a_shell_or_printing_env_are_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo hi | strace -o /dev/null cat",
        "strace -o '|cat' true",
        "strace -o out.txt -Efoo=1 true",
        "strace -e trace=open ls",
        "echo hi | setpriv --reuid 1000 cat",
        "echo hi | setpriv -d",
        "setpriv --dump",
        # A relative glob that cannot match a stdin path is still a script file.
        "echo y | bash dev/setup-*.sh",
        "echo y | bash dev/run?.sh",
        # Brace choices that cannot name stdin run a script; the pipe is data.
        "echo hi | bash ../{scripts,tools}/stdin",
        "echo hi | bash ../{scripts,tools}/run.sh",
        "echo hi | bash ../scripts/$NAME.sh",
        # A default or an error message that is not stdin.
        "echo hi | bash ${S:-./deploy.sh}",
        "echo hi | bash ${S:?unset}",
        "echo hi | bash ../de[^v]x/run.sh",
        # A glob does not cross `/`, so these cannot expand to stdin.
        "echo hi | bash d*",
        "echo hi | bash dev?stdin",
        "echo hi | bash ../*",
    ],
)
def test_runners_running_non_shells_are_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # Item 2: tree-sitter reads the command as the redirect's operand when
        # an assignment precedes a redirect that precedes the command.
        "echo env | X=1 <&0 bash",
        "echo env | X=1 </dev/stdin bash",
        "echo env | X=1 >/dev/null bash",
        "echo env | X=1 2>&1 bash",
        "echo env | X=1 &>/dev/null bash",
        "echo env | X=1 &>>/dev/null bash",
        "X=1 >/dev/null env",
    ],
)
def test_assignment_before_a_redirect_before_the_command_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo hi | X=1 <&0 cat",
        "X=1 >out.txt echo hi",
        "echo hi | X=1 &>/dev/null cat",
        "echo hi | X=1 </dev/null bash -c true",
    ],
)
def test_assignment_before_a_redirect_running_a_non_shell_is_allowed(command):
    assert credential_output_reason(command) is None


def test_assignment_stripping_does_not_cost_nesting_depth():
    """Greptile P2: `X=1 >/dev/null true` was refused at the nesting limit."""
    command = "X=1 >/dev/null true"
    for _ in range(8):  # eight `sh -c` is the deepest the guard reads
        command = "sh -c " + shlex.quote(command)
    assert credential_output_reason(command) is None


@pytest.mark.parametrize("shell", ["fish", "tcsh"])
def test_strace_output_command_is_read_as_sh_whatever_shell_launched_it(shell):
    command = "strace -o '|set -o xtrace; : $GITHUB_TOKEN' true"
    assert credential_output_reason(command, shell=shell)
