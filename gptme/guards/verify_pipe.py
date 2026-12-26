"""Rule denying pipelines that mask a failure before a commit, push or PR.

Ported from gptme-contrib's ``verify-pipe-before-commit-guard.py``. A shell
pipeline exits with the status of its last stage, and shells run without
``pipefail`` by default. In ``pytest -q | tail -1 && git commit -m x`` the
``&&`` sees ``tail``'s exit 0, so the commit lands even when pytest is red.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from .shell import Pipeline, Word, split_pipelines

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "verify-pipe"

Stage = tuple[Word, ...]
SetEffect = Literal["on", "off"] | None

# Non-final stages whose failure does not need to gate a later publication.
_BENIGN_PRODUCERS = frozenset(
    {
        "echo", "printf", "cat", "head", "tail", "wc", "sort", "uniq", "cut",
        "tr", "grep", "egrep", "fgrep", "rg", "ls", "column", "nl", "tee",
        "true", "yes", "sed", "find", "date", "ps", "du",
    },
)  # fmt: skip
_GIT_READ_ONLY = frozenset(
    {
        "status", "diff", "log", "show", "rev-parse", "branch", "ls-files",
        "describe", "shortlog", "blame",
    },
)  # fmt: skip

_GIT_GATED = frozenset({"commit", "push"})
_GH_PR_GATED = frozenset({"create", "merge"})

_KEYWORDS = frozenset(
    {
        "if", "then", "elif", "else", "fi", "while", "until", "do", "done",
        "for", "case", "esac", "select", "function", "coproc", "{", "}", "!", "time",
        "[[", "]]",
    },
)  # fmt: skip
_NESTED_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "eval"})
# These can invoke a builtin in the parent shell. Do not retain a proof across
# indirection, even when the wrapped command looks harmless.
_OPTION_STATE_COMMANDS = frozenset(
    {"shopt", "source", ".", "command", "builtin", "eval"}
)
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")

# Conservative text screen for commands that could publish: `git commit`/`push`,
# `gh pr create`/`merge`, a git subcommand held in a variable, or `$GIT push`.
# Quote and escape characters are removed so fragmented spellings (g"it" pu''sh)
# match. `git -C "$DIR" status` is not one: only the subcommand counts.
_GIT_VALUE_OPTIONS = ("-C", "-c", "--git-dir", "--work-tree", "--namespace")
# Each pattern is searched once per command segment, from where the previous one
# matched, so the screen stays linear in the length of the command.
_SEGMENT_RE = re.compile(r"[\n;|&]+")
_GIT_OR_VARIABLE_RE = re.compile(r"(?<![\w.\-])(?:git(?![\w.\-])|\$)")
_GIT_PUBLISH_RE = re.compile(r"(?<![\w.\-])(?:commit|push)(?![\w\-])")
_GH_RE = re.compile(r"(?<![\w.\-])gh(?![\w.\-])")
_PR_RE = re.compile(r"(?<![\w.\-])pr\s")
_PR_PUBLISH_RE = re.compile(r"(?<![\w.\-])(?:create|merge)(?![\w\-])")
_GIT_VARIABLE_SUBCOMMAND_RE = re.compile(
    r"(?<![\w.\-])git"
    r"(?:\s+(?:(?:-[Cc]|--git-dir|--work-tree|--namespace)\s+\S+"
    r"|(?!(?:-[Cc]|--git-dir|--work-tree|--namespace)\s)-\S*))*\s+[$`]"
)

MASKED_REASON = (
    "Blocked: a pipeline can hide a failed verification before a later "
    "commit, push or pr create/merge in this command (a pipeline exits "
    "with its last stage's status). Run the check in its own Bash call and read "
    "the result, redirect it to a file instead of piping it, or start the "
    "command with `set -o pipefail;` AND connect the check to every later "
    "publication with only `&&` (not `;`, newline or `||`)."
)
UNSUPPORTED_REASON = (
    "Blocked: this command combines a pipe with a commit, push or pr create/merge "
    "using shell syntax the guard cannot verify (background &, "
    "grouping, subshells, substitutions, heredocs, keywords such as if/for, or "
    "a nested shell). Split it into separate Bash calls."
)


def _could_be_relevant(command: str) -> bool:
    normalized = command.replace("\\\n", "").translate(str.maketrans("", "", "'\"\\"))
    return any(_may_publish(segment) for segment in _SEGMENT_RE.split(normalized))


def _may_publish(segment: str) -> bool:
    if (git := _GIT_OR_VARIABLE_RE.search(segment)) and _GIT_PUBLISH_RE.search(
        segment, git.end()
    ):
        return True
    if (
        (gh := _GH_RE.search(segment))
        and (pr := _PR_RE.search(segment, gh.end()))
        and _PR_PUBLISH_RE.search(segment, pr.end())
    ):
        return True
    return _GIT_VARIABLE_SUBCOMMAND_RE.search(segment) is not None


# The rest of the header line after `<<'EOF'` is live shell code and is kept;
# only the body lines up to the delimiter are data.
_QUOTED_HEREDOC_RE = re.compile(
    r"(?P<head><<-?[ \t]*(?P<q>['\"])(?P<d>\w+)(?P=q)[^\n]*)\n.*?^[ \t]*(?P=d)[ \t]*$",
    re.DOTALL | re.MULTILINE,
)
# Message text handed to a data-only option: a `|` there is data. Quoted text
# elsewhere (`bash -c '...'`, `eval "..."`) stays visible as a possible pipe.
_DATA_OPTION_TEXT_RE = re.compile(
    r"(?<=[ \t])(?:-m|--message|--body|-b|--title|-t|--notes)(?:=|[ \t]+)"
    r"(?:'[^']*'|\"[^\"$`\\]*\")"
)


def _quote_state_at(text: str) -> list[str]:
    """For each index, the quote ('', "'" or '"') that is open before it."""
    states: list[str] = []
    quote = ""
    escaped = False
    for ch in text:
        states.append(quote)
        if escaped:
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
    return states


# A heredoc body is message text only when the header line hands it to git or
# gh; anywhere else it may be code a shell, ssh, su or sudo -s will run.
_HEREDOC_DATA_CONSUMERS = {"git", "gh"}
# ...and never when the same line also feeds a shell (`git ... | bash`).
_HEREDOC_CODE_CONSUMERS = _NESTED_SHELLS | {
    "source",
    ".",
    "fish",
    "ssh",
    "su",
    "sudo",
    "doas",
}


def _heredoc_data_only(match: re.Match[str]) -> str:
    """Drop a quoted heredoc body only when it is message text for git/gh."""
    head = match.group("head")
    # The header line around `<<` names the consumer (`env bash`, `sudo sh -s`,
    # `source /dev/stdin`, a trailing `| bash`).
    line_start = match.string.rfind("\n", 0, match.start()) + 1
    line = match.string[line_start : match.start()] + head
    words = [
        w.strip("'\"").rsplit("/", 1)[-1]
        for w in re.split(r"[\s;&|()]+", line.replace("<<", " "))
    ]
    if _HEREDOC_DATA_CONSUMERS & set(words) and not _HEREDOC_CODE_CONSUMERS & set(
        words
    ):
        return head
    return match.group(0)


# `-m "$(cat <<'EOF'`: with a quoted delimiter the substitution is literal text.
_MESSAGE_HEREDOC_RE = re.compile(
    r"(?<=[ \t])(?:-[A-Za-z]*m|--message|--body|-b|--title|-t|--notes|-n)(?:=|[ \t]+)"
    r"(?P<open>\"\$\(cat[ \t]+<<(?P<dash>-?)[ \t]*(?P<q>['\"])(?P<d>\w+)(?P=q)[ \t]*\n)"
)
_MESSAGE_CLOSE_RE = re.compile(r"\s*\)\"")


_PIPE_RE = re.compile(r"(?<!\|)\|(?!\|)")

# A backslash at the end of a line joins it to the next one, except in a comment
# (`# note \`), whose next line is a command of its own.
_CONTINUATION_RE = re.compile(r"^([^#\n]*(?<!\\))\\\n", re.MULTILINE)


def _join_continuations(command: str) -> str:
    # In a quoted heredoc body a backslash is literal, so joining `msg \` with
    # the delimiter line would move the end of the body and hide live code.
    # In single quotes bash keeps the backslash and the newline: `'pipe\<nl>fail'`.
    if "<<" in command or "'" in command:
        return command
    # Removed, not replaced by a space: `git com\` + `mit` is `git commit`.
    return _CONTINUATION_RE.sub(r"\1", command)


def _inline_message_heredocs(command: str) -> str:
    """Replace ``"$(cat <<'EOF' ...)"`` given to git/gh as a message by a word.

    The usual way to pass a multi-line message is plain data, but the grammar
    has no substitutions, so any pipe elsewhere in the command was refused.
    Stops at the first one that is not plainly a message; the rest is kept.
    """
    done: list[str] = []
    pos = 0  # always outside quotes: the start, or just after a replaced word
    owner: set[str] = set()  # words so far of the simple command at ``pos``
    while match := _MESSAGE_HEREDOC_RE.search(command, pos):
        before = command[pos : match.start("open")]
        # Only the simple command that owns the option decides: git/gh, no shell.
        parts = re.split(r"[\n;&|()]", before.replace("\\\n", ""))
        words = {w.strip("'\"").rsplit("/", 1)[-1] for w in parts[-1].split()}
        owner = words if len(parts) > 1 else owner | words
        if (
            not _HEREDOC_DATA_CONSUMERS & owner
            or _HEREDOC_CODE_CONSUMERS & owner
            or _UNTRACKED_RE.search(before)
            or _quote_state_at(before + '"')[-1]
        ):
            break
        indent = r"\t*" if match["dash"] else ""
        # The first line that is exactly the delimiter ends the body.
        end = re.compile(rf"^{indent}{match['d']}$", re.MULTILINE).search(
            command, match.end()
        )
        if end is None:
            break
        close = _MESSAGE_CLOSE_RE.match(command, end.end())
        if close is None:
            break
        # Inside `$(...)` bash 5.2 also ends the body at `EOF)`, so a body line
        # that starts with the delimiter but is not exactly it is not data.
        if re.search(
            rf"^{indent}{match['d']}\W",
            command[match.end() : end.start()],
            re.MULTILINE,
        ):
            break
        done += [before, '"message"']
        pos = close.end()
    return "".join(done) + command[pos:]


def _has_pipe(command: str) -> bool:
    """Whether *command* may contain a real pipe.

    Quoted heredoc bodies and message text given to a data option are not a
    pipeline: ``-m 'a | b'`` or a PR body table must not trip the guard.
    """
    text = _QUOTED_HEREDOC_RE.sub(_heredoc_data_only, command)
    # Strip a span only where it starts outside any quote: inside one it could
    # swallow live code (`echo " -m '"; (a | b) && git push; echo "'"`).
    quote_at = _quote_state_at(text)
    text = _DATA_OPTION_TEXT_RE.sub(
        lambda m: m.group(0) if quote_at[m.start()] else "", text
    )
    return _PIPE_RE.search(text) is not None


# Syntax that can run text in another order than it is written, or that pipes a
# whole group: loops, functions, traps, nested shells, `if ...; fi | cmd`, a
# background `&` and an async `<(...)` / `>(...)` (not `&&`, `2>&1` or `&>`).
_REORDERING_RE = re.compile(
    r"(?<![\w.\-/])(?:"
    + "|".join(sorted(_KEYWORDS - {"{", "}", "!", "[[", "]]", "time"}))
    + r"|sh|bash|zsh|dash|ksh|fish|eval|source|trap|alias)(?![\w.\-/])"
    r"|(?<![&<>])&(?![&>])|[<>]\(|\w[ \t]*\([ \t]*\)|(?:^|\s)[{}.](?=\s|$)",
    re.MULTILINE,
)


# A group or substitution of plain words: no quotes, expansions or nesting.
_PLAIN_GROUP_RE = re.compile(r"\$?\([\w\s./:=@%+,;&-]*\)")
# What the simple quote tracker can misread: other groups, backticks, `$'...'`,
# `${...}`, heredocs, and a quote character in a comment.
_UNTRACKED_RE = re.compile(r"[()`]|\$['{]|<<|#[^\n]*['\"]")


def _may_be_nested(before: str) -> bool:
    """Whether text after *before* may be inside quotes, a group or a substitution."""
    rest = _PLAIN_GROUP_RE.sub("_", before)
    return bool(_UNTRACKED_RE.search(rest) or _quote_state_at(rest + " ")[-1])


def _pipes_only_after_publishing(command: str) -> bool:
    """True if nothing after the first pipe can publish.

    ``H=$(git rev-parse HEAD); git push; gh pr checks | head`` uses syntax the
    grammar refuses, but a pipe that runs after the last publication hides
    nothing from it.
    """
    # The full text, message data included: `xargs -t 'git' push` publishes too.
    pipe = _PIPE_RE.search(command)
    if pipe is None or _REORDERING_RE.search(command):
        return False
    # Message heredocs are gone by now; the body of any other may be code.
    if "`" in command or "<<" in command:
        return False
    # `git push | pytest; H=$(date)`: a stage beside a publication must be benign.
    for segment in re.split(r"[;\n]|&&|\|\|", command):
        stages = _PIPE_RE.split(segment)
        if len(stages) > 1 and _could_be_relevant(segment):
            for stage in stages[1:]:
                words = stage.split()
                if not words or words[0].rsplit("/", 1)[-1] not in _BENIGN_PRODUCERS:
                    return False
    # `(git push) | pytest`: a group on the left runs beside the check.
    if re.search(r"\)[ \t]*\|(?!\|)", command) and re.search(r"(?<!\$)\(", command):
        return False
    # Inside `git commit -m "$(pytest | tail)"` the pipe runs first.
    if _may_be_nested(command[: pipe.start()]):
        return False
    return not _could_be_relevant(command[pipe.end() :])


def _basename(word: Word) -> str:
    return word.value.rsplit("/", 1)[-1]


def _is_assignment(word: Word) -> bool:
    first = word.fragments[0] if word.fragments else None
    return (
        first is not None
        and first.kind == "unquoted"
        and bool(_ASSIGNMENT_RE.match(first.text))
    )


def _head_index(stage: Stage) -> int:
    lead = 0
    while lead < len(stage) and _is_assignment(stage[lead]):
        lead += 1
    return lead


def _is_benign(stage: Stage) -> bool:
    """True only for a bare allowlisted producer with no wrapper or assignment."""
    head = stage[0]
    if head.dynamic or "/" in head.value or _is_assignment(head):
        return False
    # Quiet/search and ordering-check modes use exit status as their output.
    if head.value in {"grep", "egrep", "fgrep", "rg", "sort"}:
        short = "cC" if head.value == "sort" else "q"
        long = ("--check",) if head.value == "sort" else ("--quiet", "--silent")
        if any(
            word.dynamic
            or (
                word.value.startswith("--")
                and word.value != "--"
                and any(flag.startswith(word.value.split("=", 1)[0]) for flag in long)
            )
            or (
                word.value.startswith("-")
                and not word.value.startswith("--")
                and any(flag in word.value[1:] for flag in short)
            )
            for word in stage[1:]
        ):
            return False
    # `find -exec CMD {} +` exits non-zero when CMD fails.
    if head.value == "find" and any(
        word.dynamic or word.value.startswith(("-exec", "-ok")) for word in stage[1:]
    ):
        return False
    if head.value in _BENIGN_PRODUCERS:
        return True
    # Recognize display-only global options without accepting config/wrappers.
    if head.value == "git":
        i = 1
        while i < len(stage):
            if stage[i].dynamic:
                return False
            if stage[i].value == "--no-pager":
                i += 1
            elif stage[i].value == "-C" and i + 1 < len(stage):
                if stage[i + 1].dynamic:
                    return False
                i += 2
            else:
                break
        stage = (head, *stage[i:])
    # Diff can be a verification rather than just an output producer.
    if head.value == "git" and any(
        word.dynamic
        or (
            word.value.startswith("--")
            and word.value != "--"
            and any(
                flag.startswith(word.value.split("=", 1)[0])
                for flag in (
                    "--check",
                    "--exit-code",
                    "--quiet",
                    "--no-index",
                    "--verify",
                    "--error-unmatch",
                )
            )
        )
        for word in stage[2:]
    ):
        return False
    # Only a known read-only subcommand, after the display options above.
    return (
        head.value == "git"
        and len(stage) > 1
        and not stage[1].dynamic
        and stage[1].value in _GIT_READ_ONLY
    )


def _git_subcommand(stage: Stage) -> Word | None:
    """The word git runs as its subcommand, past git's own options."""
    names = [_basename(word) for word in stage]
    if "git" not in names:
        return None
    i = names.index("git") + 1
    while i < len(stage) and stage[i].value.startswith("-") and not stage[i].dynamic:
        i += 2 if stage[i].value in _GIT_VALUE_OPTIONS else 1
    return stage[i] if i < len(stage) else None


def _is_gated(stage: Stage) -> bool:
    values = {word.value for word in stage}
    bases = {_basename(word) for word in stage}
    if ("git" in bases or any(word.dynamic for word in stage)) and values & _GIT_GATED:
        return True
    subcommand = _git_subcommand(stage)
    if subcommand is not None and subcommand.dynamic:
        return True
    return "gh" in bases and "pr" in values and bool(values & _GH_PR_GATED)


def _outside_grammar(stage: Stage, heredoc: bool = False) -> bool:
    """Refuse keywords and possible shell/trap invocations, including data words."""
    lead = _head_index(stage)
    if lead < len(stage) and stage[lead].value in _KEYWORDS | {"source", "."}:
        return True  # `source`/`.` run a file or heredoc as code in this shell
    # Nested publication text and persistent traps are not modelled.
    if any(_basename(word) in _NESTED_SHELLS | {"trap"} for word in stage):
        return True
    # With a heredoc present, ssh/su/sudo/fish may run its body as code.
    return heredoc and any(_basename(word) in _HEREDOC_CODE_CONSUMERS for word in stage)


def _set_effect(pipeline: Pipeline) -> SetEffect | Literal["unknown"]:
    """How a pipeline changes the parent shell's ``pipefail`` option."""
    if len(pipeline.stages) != 1:
        # lastpipe can run the final stage in the parent. Never grant a proof
        # from a pipeline, and invalidate it if that stage could change options.
        last = Pipeline((pipeline.stages[-1],), "", pipeline.has_redirections)
        return "unknown" if _set_effect(last) is not None else None
    stage = pipeline.stages[0]
    lead = _head_index(stage)
    if lead == len(stage):
        return None
    head = stage[lead]
    if head.dynamic or _basename(head) in _OPTION_STATE_COMMANDS:
        return "unknown"
    if head.value != "set":
        return None
    # Opening/duplicating a redirection can fail before the builtin runs.
    if pipeline.has_redirections or lead or any(word.dynamic for word in stage):
        return "unknown"
    effect: SetEffect = None
    args = [word.value for word in stage[1:]]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--", "-"):
            break
        if len(arg) > 1 and arg[0] in "-+" and arg[1:].isalpha():
            # Bash rejects an unknown flag before processing later options.
            if not set(arg[1:]) <= set("abefhkmnoptuvxBCEHPT"):
                return "unknown"
            if "o" in arg[1:]:
                if not arg.endswith("o") or i + 1 >= len(args):
                    return "unknown"
                i += 1
                if args[i] != "pipefail":
                    return "unknown"  # do not guess whether another option is valid
                effect = "on" if arg[0] == "-" else "off"
        else:
            if arg.startswith(("-", "+")):
                return "unknown"  # invalid option, not a positional parameter
            break  # the first non-option word starts the positional parameters
        i += 1
    return effect


def _pipefail_before(pipelines: Sequence[Pipeline]) -> list[bool]:
    """Whether ``pipefail`` is proven on when each pipeline runs."""
    proven_after_list = False  # state carried across ``;``/newline boundaries
    result: list[bool] = []
    i = 0
    while i < len(pipelines):
        # One and-or list: pipelines joined by && / ||.
        j = i
        while pipelines[j].separator in ("&&", "||") and j + 1 < len(pipelines):
            j += 1
        base = proven_after_list  # set before this list, or by its first member
        conditional = False  # a later set reached only through &&
        pure_and = True  # every operator before the current member is &&
        cleared = False  # pipefail may have been turned off in this list
        for k in range(i, j + 1):
            result.append((not cleared and base) or (conditional and pure_and))
            effect = _set_effect(pipelines[k])
            if effect in ("off", "unknown"):
                conditional = False
                cleared = True
                proven_after_list = False
            elif effect == "on":
                if k == i:
                    base = proven_after_list = True
                elif pure_and:
                    conditional = True
            if pipelines[k].separator != "&&":
                pure_and = False
        i = j + 1
    return result


def evaluate(command: str) -> str | None:
    """Return a generic deny reason for *command*, or None to allow it."""
    command = _join_continuations(_inline_message_heredocs(command))
    if not _could_be_relevant(command):
        return None
    try:
        pipelines = split_pipelines(command, redirects=True, heredocs=True)
    except Exception:
        # Unsupported syntax or a tokenizer fault: without a pipe nothing can be
        # masked; with one, refuse rather than recover order from flat text.
        if _has_pipe(command) and not _pipes_only_after_publishing(command):
            return UNSUPPORTED_REASON
        return None

    stages = [stage for pipeline in pipelines for stage in pipeline.stages]
    if _has_pipe(command) and any(
        _outside_grammar(stage, "<<" in command) for stage in stages
    ):
        return UNSUPPORTED_REASON

    pipefail = _pipefail_before(pipelines)
    for idx, pipeline in enumerate(pipelines):
        if len(pipeline.stages) < 2:
            continue
        gated = [_is_gated(stage) for stage in pipeline.stages]
        if sum(gated) > 1 or (
            any(gated)
            and any(
                not g and not _is_benign(stage)
                for g, stage in zip(gated, pipeline.stages, strict=True)
            )
        ):
            return MASKED_REASON
        producers = pipeline.stages[:-1]
        # Pipefail propagates failure, but only a pure && path makes the later
        # action depend on that status. Once a list boundary/|| is crossed,
        # conservatively treat all later stages as independent of this check.
        success_chain = pipefail[idx]
        later: list[Stage] = []
        for following in range(idx + 1, len(pipelines)):
            success_chain = success_chain and pipelines[following - 1].separator == "&&"
            if not success_chain:
                later.extend(pipelines[following].stages)
        if any(not _is_benign(stage) for stage in producers) and any(
            _is_gated(stage) for stage in later
        ):
            return MASKED_REASON
    return None
