"""A redirect on if/while/for/case or a function call feeds the commands inside.

gptme/gptme#7045: bash applies a redirect on any compound command, or on a
function call, to the commands it runs. Each refused command below runs its
heredoc (or here-string) as a script in real bash.
"""

import pytest

from gptme.hooks._credential_output import credential_output_reason

HEREDOC = "<<'EOF'\nenv\nEOF\n"


@pytest.mark.parametrize(
    "command",
    [
        # The five forms from the issue.
        f"if true; then bash; fi {HEREDOC}",
        f"while true; do bash; break; done {HEREDOC}",
        f"for i in 1; do bash; done {HEREDOC}",
        f"case x in x) bash;; esac {HEREDOC}",
        f"f() {{ bash; }}; f {HEREDOC}",
        # The condition reads the feed too.
        f"if bash; then :; fi {HEREDOC}",
        f"while bash; do :; done {HEREDOC}",
        f"if ! bash; then :; fi {HEREDOC}",
        # until parses as while_statement, select as for_statement.
        f"until false; do bash; done {HEREDOC}",
        f"select x in a; do bash; done {HEREDOC}",
        f"for ((i=0; i<1; i++)); do bash; done {HEREDOC}",
        f"if a; then b; elif c; then bash; else d; fi {HEREDOC}",
        f"if a; then b; else bash; fi {HEREDOC}",
        # Nesting, and a nested compound that keeps the inherited stdin.
        f"{{ if true; then bash; fi; }} {HEREDOC}",
        f"{{ while :; do bash; done 2>&1; }} {HEREDOC}",
        # Here-string and pipe feeds.
        "while true; do bash; done <<< env",
        "echo env | if true; then bash; fi",
        # Function calls: other syntaxes, nested calls, a call in a group.
        f"function f {{ bash; }}\nf {HEREDOC}",
        f"f() ( bash ); f {HEREDOC}",
        f"f() {{ bash; }}; {{ f; }} {HEREDOC}",
        f"g() {{ f; }}; f() {{ bash; }}; g {HEREDOC}",
        f'f() {{ bash; }}; "f" {HEREDOC}',
        # Expansions inside a compound inherit its feed.
        f"for i in $(bash); do :; done {HEREDOC}",
        f"case $(bash) in *) :;; esac {HEREDOC}",
        f"case x in $(bash)) :;; esac {HEREDOC}",
        f"{{ echo $(bash); }} {HEREDOC}",
        f"{{ echo $(bash) < /dev/null; }} {HEREDOC}",
        f"{{ cat <(bash); }} {HEREDOC}",
    ],
)
def test_compound_and_function_consumers_are_refused(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # Data heredocs on loops are common and must stay allowed.
        f'while read x; do echo "$x"; done {HEREDOC}',
        f"for i in 1 2; do echo $i; done {HEREDOC}",
        f"if true; then cat; fi {HEREDOC}",
        f"case x in x) echo ok;; esac {HEREDOC}",
        f"f() {{ cat; }}; f {HEREDOC}",
        f"while true; do bash -c true; done {HEREDOC}",
        # A shell that is fed benign code is fine.
        "if true; then bash; fi <<'EOF'\necho hi\nEOF\n",
        "f() { bash; }; f <<'EOF'\nls\nEOF\n",
        # Its own stdin redirect replaces the compound's feed.
        f"if true; then bash < /dev/null; fi {HEREDOC}",
        f"f() {{ bash; }} < /dev/null; f {HEREDOC}",
        f"{{ while :; do echo $(bash); done < /dev/null; }} {HEREDOC}",
        # A simple command expands its words before applying its redirect.
        f"echo $(bash) {HEREDOC}",
        # A definition runs nothing; another name is not the function.
        "f() { bash; }",
        f"f() {{ bash; }}; g {HEREDOC}",
        f"f() {{ f; }}; f {HEREDOC}",
    ],
)
def test_compound_and_function_non_consumers_stay_allowed(command):
    assert credential_output_reason(command) is None


def test_doubling_function_call_chain_is_expanded_once_per_definition():
    """Each level calls the next twice; expanding per call would be 2**40."""
    levels = 40
    defs = "".join(f"f{i}() {{ f{i - 1}; f{i - 1}; }}\n" for i in range(1, levels))
    command = f"f0() {{ bash; }}\n{defs}f{levels - 1} {HEREDOC}"
    assert credential_output_reason(command) is not None
