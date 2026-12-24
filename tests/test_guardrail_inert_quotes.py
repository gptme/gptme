"""Quotes in comments and heredoc bodies must not hide a secret path (#6828)."""

import time

import pytest

from gptme.guards._shell_heredoc import blank_inert_text
from gptme.guards.secret_path import detect

READ = "cat ~/.aws/config"


@pytest.mark.parametrize(
    "cmd",
    [
        f": # don't mind\n{READ}\n: # it's fine",
        f"cat <<A\ndon't\nA\n{READ}\ncat <<B\nit's\nB",
        f"cat <<'A'\ndon't\nA\n{READ}\ncat <<-\"B\"\n\tit's\n\tB",
        f"cat <<A <<B\ndon't\nA\nx\nB\n{READ}\n: # it's",
        f"# don't\ncat <<A\nit's\nA\n{READ}\necho 'done'",
        f'# 5" wide\n{READ}\n# 6" wide',
        f"(# don't\n{READ})\n# it's",
        f"echo $'it\\'s' # don't\n{READ}\n# it's",
        f"echo $((1<<X)) # don't\n{READ}\n# it's",
        f"echo $((1<<X)) # don't\n{READ}\nX\n: # it's",
        # An unquoted delimiter: bash runs the substitution in the body.
        f"cat <<A\ndon't $({READ}) it's\nA",
        f"cat <<A\ndon't `{READ}` it's\nA",
        "cat <<A\ndon't $(cp ~/\".aws/config\" x) it's\nA",
        "cat <<A\ndon't $(cp \"$HOME\"/.aws/config x) it's\nA",
        "cat <<A\ndon't `cp ~/.a\\ws/config x` it's\nA",
        "cat <<A\ndon't $(echo ')'; cp ~/.aws/config x) it's\nA",
        "cat <<A\ndon't $(echo $(pwd); cp ~/.aws/config x) it's\nA",
        # A ``)`` in a comment does not close the substitution.
        "cat <<A\ndon't $(printf ok # )\ncp ~/.aws/config x\n) it's\nA",
        "cat <<A\ndon't $(printf %s \\ #; cp ~/\".aws/config\" x) it's\nA",
        "cat <<A\ndon't $(printf ok \\\\;# )\ncp ~/.aws/config x\n) it's\nA",
        # Bash joins ``A\`` and the empty line into the terminator.
        f"cat <<A\ndon't\nA\\\n\n{READ}\nA\n: it's",
        f"cat <<-A\ndon't\n\tA\\\n\n{READ}\nA\n: it's",
    ],
)
def test_refused(cmd):
    assert detect(cmd)


@pytest.mark.parametrize(
    "cmd",
    [
        "echo 'see ~/.aws/config for this'",
        'git commit -m "docs: don\'t read ~/.aws/config" # plain text',
        "cat <<'A'\nDon't commit ~/.aws/config, it's private\nA",
        "cat <<A\nToday's ~/.aws/config is private; $(printf ok) it's fine\nA",
        "cat <<A\nToday's \\$(cat ~/.aws/config) it's fine\nA",
        "echo 'a # b' 'see ~/.aws/config # c'",
        "ls src # don't look in ~/.aws/config, it's private",
    ],
)
def test_text_stays_allowed(cmd):
    assert detect(cmd) is None


@pytest.mark.parametrize(
    "cmd",
    [
        "echo a#b ' # '",
        "echo \\# 'x'",
        "echo ${#a} $# 'x'",
        "cat <<< '# x'",
        "echo '\n# x\n'",
        'echo "\n# it\'s\n"',
        "echo 1 <<X\nit's",
        "echo \\\n'x'",
    ],
)
def test_code_is_left_alone(cmd):
    assert blank_inert_text(cmd) == cmd


def test_keeps_length_and_lines():
    cmd = "cat <<A # don't\nit's\nA\nls # \"\n"
    blanked = blank_inert_text(cmd)
    assert blanked == "cat <<A        \n    \nA\nls    \n"


@pytest.mark.parametrize(
    "unit",
    [
        "# don't\n",
        "x <<A\n'\nA\n",
        "a <<Z ",
        "\\\n",
        "$(",
        "x <<A\n$(\nA\n",
        "x <<A\nA\\\n\nA\n",
    ],
)
def test_linear_on_large_input(unit):
    cmd = "'' # \n" + unit * (200_000 // len(unit))
    start = time.monotonic()
    blank_inert_text(cmd)
    assert time.monotonic() - start < 5
