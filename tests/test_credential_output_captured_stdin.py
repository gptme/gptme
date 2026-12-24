"""Credential-output policy: captured stdin and redirect words (gptme#6535)."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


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
