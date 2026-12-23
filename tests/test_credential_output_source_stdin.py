"""Code fed to ``source`` through stdin or a process substitution (gptme/gptme#6696).

``source`` runs its input in the current shell, so a here-string, heredoc,
piped ``-p PATH`` form or ``<(echo ...)`` body is judged like ``bash <<< ...``.
"""

import tracemalloc

import pytest

from gptme.guards._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        "bash <<< printenv",  # the shell form is the reference
        "source /dev/stdin <<< printenv",
        ". /dev/stdin <<< printenv",
        "source -- /dev/stdin <<< printenv",
        "source -p /tmp /dev/stdin <<< printenv",
        "source -p/tmp /dev/stdin <<< printenv",
        "source /dev/fd/0 <<< printenv",
        "source /proc/self/fd/0 <<< printenv",
        "source /dev/stdin 0<<< printenv",
        "source /dev/stdin 2>&1 <<< printenv",
        "command source /dev/stdin <<< printenv",
        "source /dev/stdin <<< 'set -x'",
        "source /dev/stdin <<EOF\nprintenv\nEOF",
        ". /dev/stdin <<EOF\nprintenv\nEOF",
        "source -p /tmp /dev/stdin <<EOF\nprintenv\nEOF",
        "source /dev/stdin <<EOF\necho ok\nprintenv\nEOF",
        # the piped form, including bash 5.3's `-p PATH`
        "echo printenv | source -p /tmp /dev/stdin",
        "echo printenv | source -p /tmp -- /dev/stdin",
        "echo printenv | source -p/tmp /dev/stdin",
        "echo printenv | . -p /tmp /dev/stdin",
        # a nested shell string still judges the inner source
        "bash -c 'source /dev/stdin <<< printenv'",
        "sudo bash -c 'source /dev/stdin <<< printenv'",
        # process substitution with a literal body
        "source <(echo printenv)",
        ". <(echo printenv)",
        "source <(echo 'FOO=1; printenv')",
        "source <(printf 'printenv')",
        "source <(printf '%s\\n' printenv)",
        "source -- <(echo printenv)",
        "source -p /tmp <(echo printenv)",
        # echo decodes escapes under -e, so the dump can be on a later line
        "source <(echo -e 'export FOO=1\\n' printenv)",
        "source <(echo -e 'export FOO=1\\nprintenv')",
        "source <(echo -e 'printenv\\n')",
        "source <(echo -e '\\x70rintenv')",
        "source <(echo -e '\\u0070rintenv')",
        "source <(echo -e 'env\\n')",
        # printf decodes escapes in its format, and %b decodes its argument
        "source <(printf '\\160rintenv')",
        "source <(printf '\\x70rintenv')",
        "source <(printf '\\u0070rintenv')",
        "source <(printf '%b' '\\160rintenv')",
        "source <(printf '%b' 'env\\n')",
        # \c stops output, so the format's suffix never reaches the shell
        "source <(printf '%b%b PATH' printenv '\\c')",
        "source <(printf '%b' 'export\\cA=1')",
        "source <(printf '%d\\160rintenv' 1)",
        # an octal escape is one byte, so \\560 is \\160
        "source <(printf '\\560rintenv')",
        "source <(echo -e '\\0560rintenv')",
        "source <(printf '%b' '\\0560rintenv')",
        # %b takes \0nnn as well as plain \nnn
        "source <(printf '%b' '\\0160rintenv')",
        # wrappers and quoting do not hide the operand
        "command source <(echo printenv)",
        "builtin source <(echo printenv)",
        "source '--' <(echo printenv)",
        'source "--" <(echo printenv)',
        "source '-p' /tmp <(echo printenv)",
        # producers join into one script
        "source <(printf pri; printf ntenv)",
        "source <(echo -n pri; echo ntenv)",
        # only the last pipeline stage reaches `source`; redirected output does not
        "source <(printf '#' | echo printenv)",
        "source <(printf '#' >/dev/null; echo printenv)",
        # `\\c` drops echo's trailing newline, so the next producer joins on
        "source <(echo -e 'pri\\c'; echo ntenv)",
        # top-level echo is read as bash too: bash prints `\\c` literally and
        # keeps the newline, so the script is `#\\c` then `printenv`
        "source <(echo '#\\c'; echo printenv)",
        "source <(echo 'echo \\c'; echo printenv)",
        # a `$'...'` here-string is the decoded word, not `$printenv`
        "source /dev/stdin <<< $'printenv'",
        "bash <<< $'printenv'",
        "source /dev/stdin <<< $'echo hi\\nprintenv'",
        # sourced text runs in the enclosing shell, which may be zsh at top level
        "source <(echo typeset GITHUB_TOKEN)",
        "source /dev/stdin <<< 'typeset GITHUB_TOKEN'",
        # zsh's echo decodes escapes without -e
        "zsh -c \"source <(echo 'export A=1\\nprintenv')\"",
        # printf's format drops the backslash of \\" \\' \\?, so these still print `printenv`
        "source <(printf '\\\"printenv\\\"')",
        "source <(printf 'pri\\\"\\\"ntenv')",
        # printf's `--` ends its options
        "source <(printf -- printenv)",
        "source <(printf -- '%s' printenv)",
        # printf -v prints nothing: unreadable, judged conservatively
        "source <(printf -v x '%s' printenv)",
        # a substitution glued to other word parts is still the operand
        "source <(echo printenv)''",
        "source ''<(echo printenv)",
        # a wrapped producer prints the same as the bare one
        "source <(command echo printenv)",
        "source <(builtin printf printenv)",
        "source <(exec echo printenv)",
        # an ANSI-C word that `shlex` alone cannot split is still a positional parameter
        "source <(echo printenv) $'a\\'b'",
        "source /dev/stdin $'a\\'b' <<< printenv",
        # the right side of `||` never runs when echo succeeds
        "source <(echo -n printenv || echo -n ' PATH')",
        "source <(false && echo -n ' PATH'; echo printenv)",
        # top-level text may run under zsh, whose echo decodes escapes
        "source <(echo 'export A=1\\nprintenv')",
        # an escaped `%` is literal to printf, so it consumes no argument
        "source <(printf '\\045s;printenv' '#')",
        # bash reads conversions from the raw format, so `\045` prints a
        # literal `%` and the remaining `%s` takes the argument: the output is
        # `%s;printenv`, and the format repeats for the leftover argument
        "source <(printf '\\045s;pri%s' ntenv ntenv)",
        # a word the guard cannot decode may hide the operand, so fail closed
        "source <(echo printenv) $'\\cé'",
        "source /dev/stdin $'\\cé' <<< printenv",
        # a producer the guard cannot render breaks the join with its
        # neighbours, so a literal dump can be split across two producers
        "source <(printf '%c' p; echo rintenv)",
        "source <(printf '%.3s' pri; echo ntenv)",
        "source <(printf '%1s' p; echo rintenv)",
        "source <(printf '%q' printenv)",
        # an ANSI-C quoted producer word prints the decoded text, not `$printenv`
        "source <(echo $'printenv')",
        "source <(printf $'printenv')",
        "source <(echo $'print''env')",
        "source <(echo $'\\x70rintenv')",
        "source <(echo $'printenv' | cat)",
        # hex digits and float words are letters: `%x` of 14 prints `e`
        "source <(printf 'print%xnv' 14)",
        "source <(printf '%xnv' 14)",
        "source <(printf 'print%Xnv' 14)",
        # a producer word the guard cannot decode may be any text
        "source <(echo $'\\cé')",
    ],
)
def test_source_fed_credential_dump_is_refused(command):
    assert credential_output_reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "source ./env.sh",
        "source -p /tmp env.sh",
        "source /dev/stdin <<< 'echo hi'",
        "source /dev/stdin <<EOF\necho hi\nEOF",
        ". /dev/stdin <<< 'FOO=1'",
        # the here-string feeds stdin data when source reads a real file
        "source ./env.sh <<< printenv",
        "source -p /tmp env.sh <<< printenv",
        "source <(echo hi)",
        "source <(direnv hook bash)",
        "source <(kubectl completion bash)",
        "source <(printf '%s\\n' 'export A=1')",
        "source <(printf '%s %s\\n' export A=1 export B=2)",
        "source <(printf 'export A=1')",
        "source <(printf 'export A=100%%')",
        "source <(printf '%s %s\\n' 'export A=1')",
        "source <(printf 'export\\tA=1\\n')",
        "source <(printf '%d' 1)",
        "echo hi | source -p /tmp ./env.sh",
        # -e only changes how the same literal text is printed
        "source <(echo -e 'export A=1\\n')",
        "source <(echo -e 'export\\tA=1\\n')",
        "source <(echo -E 'export A=1\\n')",
        "source <(echo -n 'export A=1')",
        "source <(printf '%b' 'export A=1')",
        "source <(printf 'export A=1\\n')",
        # a literal %%s is not a conversion, so it consumes no argument
        "source <(printf '%%s' x)",
        "source <(printf '%%%s' export)",
        # an escape that is no character is printed literally, not a crash
        "source <(echo -e '\\ud83d\\ude00')",
        "source <(printf '\\ud800')",
        "source <(printf '\\U00110000')",
        # fragments that are harmless only on their own are judged as one script
        "source <(printf 'export '; printf 'FOO=1\\n')",
        "command source <(echo hi)",
        "source <(printf -- 'export A=1')",
        "source <(echo 'export A=1')''",
        "source <(command echo 'export A=1')",
        "source <(echo hi) $'a\\'b'",
        "source /dev/stdin $'a\\'b' <<< 'echo hi'",
    ],
)
def test_source_fed_harmless_code_is_allowed(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        "source /dev/stdin <<EOF\ntypeset GITHUB_TOKEN\nEOF",
        "source /dev/stdin 2>&1 <<< 'typeset GITHUB_TOKEN'",
    ],
)
def test_sourced_text_keeps_the_top_level_zsh_rule(command):
    """Sourced text runs in the enclosing shell, at the enclosing depth.

    `typeset NAME` prints the value under zsh, so text sourced at top level
    must be judged with zsh's rule even when it arrives through a heredoc or a
    here-string whose `<<<` the parser dropped. The shell name does not change
    that: the depth-gated rule assumes top-level text may run under zsh, so
    judging sourced text at `depth + 1` let a heredoc bypass the very
    here-string checks this PR adds.
    """
    assert credential_output_reason(command, shell="zsh")
    assert credential_output_reason(command, shell="bash")


def test_repeated_printf_format_is_refused_without_rendering_it():
    """A repeated format must not make the guard build unbounded output."""
    command = (
        "source <(printf "
        + repr("a" * 32768 + "%s")
        + " "
        + " ".join(["''"] * 16384)
        + ")"
    )
    reason = credential_output_reason(command)
    assert reason
    assert "too large" in reason


@pytest.mark.parametrize(
    "command",
    [
        "source <(printf '%1000000000s' x)",
        "source <(printf '%-1000000000s' x)",
        "source <(printf '%1000000000c' x)",
    ],
)
def test_printf_padding_width_is_rejected_before_it_is_built(command):
    """A literal padding width must not allocate before the size check.

    `_pad_printf` used to `ljust`/`rjust` to the requested width and only then
    compare against `_PRINTF_OUTPUT_LIMIT`, so `%1000000000s` built a ~1 GB
    string inside the guard.
    """
    tracemalloc.start()
    try:
        reason = credential_output_reason(command)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert reason
    assert "too large" in reason
    # Rejecting after building the padded field would allocate ~1 GB here.
    assert peak < 8 * 1024 * 1024


def test_small_printf_padding_width_still_renders():
    """The width bound must not refuse ordinary padding."""
    assert credential_output_reason("source <(printf '%5s' x)") is None
