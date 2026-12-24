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


@pytest.mark.parametrize(
    "command",
    [
        # gptme#6811: unabbreviated execve prints the traced command's envp
        # (verified against strace 6.8).
        "strace -v true",
        "strace -fv true",
        "strace --no-abbrev true",
        "strace --no-a true",
        "strace -e abbrev=none true",
        "strace -eabbrev=none true",
        "strace -fe abbrev=none true",
        "strace -e a=none true",
        "strace -e abbrev=open true",
        "strace -e 'abbrev=!execve' true",
        "strace -e 'abbrev=!all' true",
        "strace -e abbrev=execveat true",
        "strace -e abbrev=%creds true",
        # Escapes in an option's value word spell `abbrev=none` too.
        "strace -e $'\\x61bbrev=none' true",
        "strace -e $'\\141=none' true",
        "strace -e$'\\x61=none' true",
        "strace -e a$'\\x3d'none true",
        "strace --abbrev=none true",
        "strace --abbrev none true",
        "strace --abbr=none true",
        "strace -e $'abbrev=none' true",
        "strace $'-v' true",
        "strace $'-\\x76' true",
        # Behind the runners the guard unwraps, and inside nested shells.
        "sudo strace -v true",
        "timeout 5 strace -v -o /tmp/trace.txt true",
        "find . -exec strace -v true \\;",
        "find . -exec true \\; -exec strace -v true \\;",
        "bash -c 'strace -v true'",
    ],
)
def test_strace_printing_the_traced_environment_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "strace true",
        "strace -f -o /tmp/trace.txt true",
        "strace -e abbrev=all true",
        "strace -e abbrev=all,open true",
        # Sets that contain execve keep its envp hidden too (strace 6.8).
        "strace -e abbrev=execve true",
        "strace -e abbrev=%process true",
        "strace -e abbrev=file,open true",
        "strace --abbrev='?execve' true",
        "strace -e verbose=all true",
        "strace -e trace=execve true",
        "strace -o /tmp/v true",
        # `-v` after the command is the command's option, and a word named
        # strace that is data runs nothing.
        "strace ls -v",
        "strace -s 64 ls -v",
        "grep strace -v log.txt",
        "echo strace -v true",
    ],
)
def test_strace_keeping_the_environment_abbreviated_is_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # gptme#6811: the guard cannot see the cwd (a `cd` in this command, or
        # in an earlier call to a persistent shell), so a relative path counts
        # as stdin when some cwd makes it one.
        "echo env | bash stdin",
        "cd /dev; echo env | bash stdin",
        "echo env | bash fd/0",
        "cd /proc/self; echo env | bash fd/0",
        "echo env | bash ./0",
        "echo env | bash self/fd/0",
        "echo env | bash thread-self/fd/0",
        "echo env | bash ../../stdin",
        "echo env | bash std?n",
        "echo env | bash f?/0",
        "echo env | bash < stdin",
        "echo env | sh ~/../../dev/stdin",
        # From `/dev`, `fd/3` is the descriptor holding the captured stdin.
        'echo env | bash <<< "$(cat)" 3<&0 < fd/3',
        # From `/`, `dev/fd/3` reopens fd 3, which holds the here-string
        # (tree-sitter misparses `3<<<` as an `ERROR <<` before a `<`).
        'echo env | bash 3<<< "$(cat)" < dev/fd/3',
        'echo env | bash 3<<< "$(cat)" < /dev/fd/3',
        # Bash glob syntax that fnmatch reads differently: `[^x]` negates,
        # POSIX classes, extglob, and nocaseglob from an earlier `shopt`.
        "echo env | bash ../dev/std[^x]n",
        "echo env | bash /de[^x]/stdin",
        "echo env | bash std[[:alpha:]]n",
        "echo env | bash fd/[[:digit:]]",
        "echo env | bash @(stdin)",
        "echo env | bash ../dev/+(std)in",
        "echo env | bash STD?N",
        # shlex keeps the `$` of ANSI-C quoting; tilde prefixes name any cwd;
        # `.?` expands to `..` without globskipdots.
        "echo env | bash $'../dev/'std?n",
        "echo env | bash $'./'std?n",
        "echo env | bash $'/dev/'std?n",
        "echo env | bash ~+/stdin",
        "echo env | bash ~-/fd/0",
        "echo env | bash < ~+/stdin",
        "echo env | bash .?/dev/stdin",
        # Kernel symlinks: /proc/PID/root is `/`, /proc/PID/cwd the cwd, and
        # /dev/fd is /proc/self/fd.
        "echo env | bash ../../proc/self/root/dev/stdin",
        "echo env | bash ../proc/self/cwd/../dev/stdin",
        "echo env | bash /dev/fd/../../self/fd/0",
        "echo env | bash /proc/1/root/dev/stdin",
        # A copy of the pipe on another descriptor, reopened as stdin.
        "echo env | bash 3<&0 < /dev/fd/3",
        "cd /dev; echo env | bash 3<&0 < fd/3",
    ],
)
def test_relative_stdin_operands_from_any_cwd_are_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo hi | bash script.sh",
        "echo hi | bash scripts/stdin.sh",
        "echo hi | bash ./run.sh",
        # Variables, not ANSI-C quoted paths.
        'echo hi | bash "$0"',
        'echo hi | bash "$stdin"',
        # Without a pipe, stdin carries no code.
        "bash stdin",
        "bash fd/0",
        'echo hi | bash <<< "$(cat)" < fd/x',
        "echo hi | bash std[^i]n",
        "echo hi | bash scripts/[[:alpha:]]*.sh",
    ],
)
def test_relative_operands_that_cannot_name_stdin_are_allowed(command):
    assert credential_output_reason(command) is None
