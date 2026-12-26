"""Rule denying pipelines that mask a failure before a commit, push or PR.

Ported from gptme-contrib's ``verify-pipe-before-commit-guard.py``. A shell
pipeline exits with the status of its last stage, and shells run without
``pipefail`` by default. In ``pytest -q | tail -1 && git commit -m x`` the
``&&`` sees ``tail``'s exit 0, so the commit lands even when pytest is red.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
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
_GIT_WORD_END_RE = re.compile(r"(?<![\w.\-])git\Z")

MASKED_REASON = (
    "Blocked: a pipeline can hide a failed verification before a later "
    "commit, push or pr create/merge in this command (a pipeline exits "
    "with its last stage's status). Run the check in its own Bash call and read "
    "the result, redirect it to a file instead of piping it, or start the "
    "command with `set -o pipefail;` AND connect the check to every later "
    "publication with only `&&` (not `;`, newline or `||`)."
)
REWRITE_NOTE = (
    "A pipe could hide a failed check from a later commit, push or pr create/merge, "
    "so that pipeline was wrapped in a pipefail subshell with an explicit status check. If "
    "any stage fails, the call ends there with its status and nothing after it runs. "
    "That includes `grep` finding nothing and a command cut off by `head` (141): "
    "run the check in its own call if that happens."
)
UNSUPPORTED_REASON = (
    "Blocked: a check such as a test run or linter is piped before a commit, push or "
    "pr create/merge, so its failure can stay hidden (a pipeline exits with its last "
    "stage's status). The command also uses shell syntax the guard cannot verify "
    "(background &, grouping, subshells, substitutions, heredocs, keywords such as "
    "if/for, or a nested shell). Run the check in its own Bash call and read the result."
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
    return _has_variable_subcommand(segment)


def _has_variable_subcommand(segment: str) -> bool:
    """Whether git's subcommand, past its own options, is held in a variable.

    One walk over the words: a regex restarted at every ``git`` is quadratic.
    """
    after_git = takes_value = False
    for word in segment.split():
        if takes_value:
            takes_value = False
            continue
        if after_git:
            if word.startswith(("$", "`")):
                return True
            takes_value = word in _GIT_VALUE_OPTIONS
            if word.startswith("-"):
                continue
        after_git = _GIT_WORD_END_RE.search(word, max(0, len(word) - 4)) is not None
    return False


_QUOTED_HEREDOC_RE = re.compile(r"<<-?[ \t]*(?P<q>['\"])(?P<d>\w+)(?P=q)")
# Message text handed to a data-only option: a `|` there is data. Quoted text
# elsewhere (`bash -c '...'`, `eval "..."`) stays visible as a possible pipe.
_DATA_OPTION_TEXT_RE = re.compile(
    r"(?<=[ \t])(?:-m|--message|--body|-b|--title|-t|--notes)(?:=|[ \t]+)"
    r"(?:'[^']*'|\"[^\"$`\\]*\")"
)
_COMMAND_SEPARATORS = frozenset("\n;|&")
_CASE_RE = re.compile(r"\bcase\s")
# The commands whose options those are. Another command, above all a shell, may
# run the same text as code.
_MESSAGE_COMMAND_RE = re.compile(
    r"\s*(?:(?:[{!]|then|do|else|if|while|until|time|command|nice"
    r"|timeout[ \t]+[\d.]+[smhd]?|env|\w+=[\w./:,@%+\-]*)[ \t]+)*"
    r"(?:[\w.\-~]*/)*(?:git|gh)[ \t]"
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


def _is_message_heredoc(header: str) -> bool:
    """Whether a quoted heredoc on this header line is message text for git/gh."""
    # The line around `<<` names the consumer (`env bash`, `sudo sh -s`,
    # `source /dev/stdin`, a trailing `| bash`).
    words = {
        w.strip("'\"").rsplit("/", 1)[-1]
        for w in re.split(r"[\s;&|()]+", header.replace("<<", " "))
    }
    return bool(_HEREDOC_DATA_CONSUMERS & words) and not (
        _HEREDOC_CODE_CONSUMERS & words
    )


def _drop_message_heredocs(text: str) -> str:
    """Remove quoted heredoc bodies that are message text for git/gh.

    The rest of the header line after ``<<'EOF'`` is live shell code and is
    kept; only the body lines up to the delimiter are data. Walks the lines with
    an index of the delimiters, so unterminated headers do not each rescan the
    rest of the command.
    """
    lines = text.split("\n")
    ends: dict[str, list[int]] = {}
    for number, line in enumerate(lines):
        ends.setdefault(line.strip(" \t"), []).append(number)
    kept: list[str] = []
    i = 0
    while i < len(lines):
        header = lines[i]
        kept.append(header)
        i += 1
        for match in _QUOTED_HEREDOC_RE.finditer(header):
            numbers = ends.get(match["d"], [])
            at = bisect_left(numbers, i)
            if at == len(numbers):
                continue  # unterminated: keep what follows
            if not _is_message_heredoc(header):
                kept.extend(lines[i : numbers[at] + 1])
            i = numbers[at] + 1
            break
    return "\n".join(kept)


def _drop_message_options(text: str) -> str:
    """Remove the message text of git's and gh's own data options."""
    # Strip a span only where it starts outside any quote: inside one it could
    # swallow live code (`echo " -m '"; (a | b) && git push; echo "'"`).
    quote_at = _quote_state_at(text)
    if any(not quote_at[m.start()] for m in _CASE_RE.finditer(text)):
        return text  # the `)` of a case pattern closes nothing
    # Where the command around each position starts. After `$(...)` the text
    # belongs to the outer command again: `eval $(x) git -m '...'` is eval's.
    changes, starts = [0], [0]
    outer: list[tuple[str, int]] = []
    escaped = False
    for i, ch in enumerate(text):
        if escaped:
            escaped = False  # `\;` is an argument, not the end of a command
        elif ch == "\\" and quote_at[i] != "'":
            escaped = True
        elif quote_at[i]:
            continue
        elif ch == ")" or (ch == "`" and outer and outer[-1][0] == "`"):
            changes.append(i + 1)
            starts.append(outer.pop()[1] if outer else i)
        elif ch in _COMMAND_SEPARATORS or ch in "(`":
            if ch in "(`":
                outer.append((ch, starts[-1]))
            changes.append(i + 1)
            starts.append(i + 1)
    is_message_command: dict[int, bool] = {}

    def strip(match: re.Match[str]) -> str:
        if quote_at[match.start()]:
            return match.group(0)
        start = starts[bisect_right(changes, match.start()) - 1]
        if start not in is_message_command:
            is_message_command[start] = (
                _MESSAGE_COMMAND_RE.match(text, start, match.start()) is not None
            )
        return "" if is_message_command[start] else match.group(0)

    return _DATA_OPTION_TEXT_RE.sub(strip, text)


def _has_pipe(command: str) -> bool:
    """Whether *command* may contain a real pipe.

    Quoted heredoc bodies and message text given to a data option are not a
    pipeline: ``-m 'a | b'`` or a PR body table must not trip the guard.
    """
    text = _drop_message_options(_drop_message_heredocs(command))
    return re.search(r"(?<!\|)\|(?!\|)", text) is not None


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
    if not _could_be_relevant(command):
        return None
    try:
        pipelines = split_pipelines(command, redirects=True, heredocs=True)
    except Exception:
        # Unsupported syntax or a tokenizer fault: without a pipe nothing can be
        # masked; with one, refuse rather than recover order from flat text.
        return UNSUPPORTED_REASON if _has_pipe(command) else None

    stages = [stage for pipeline in pipelines for stage in pipeline.stages]
    if _has_pipe(command) and any(
        _outside_grammar(stage, "<<" in command) for stage in stages
    ):
        return UNSUPPORTED_REASON

    return MASKED_REASON if _masked(pipelines, _pipefail_before(pipelines)) else None


def _masked(pipelines: Sequence[Pipeline], pipefail: Sequence[bool]) -> dict[int, bool]:
    """Pipelines that hide a failure from a publication.

    Maps the index to whether stopping at that failure is enough: not when the
    publication runs in the same pipeline, next to the check.
    """
    found: dict[int, bool] = {}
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
            found[idx] = False
            continue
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
            found[idx] = True
    return found


def _has_fallback(pipelines: Sequence[Pipeline], idx: int) -> bool:
    """Whether the command itself handles a failure of pipeline *idx* with ``||``."""
    while pipelines[idx].separator == "&&" and idx + 1 < len(pipelines):
        idx += 1
    return pipelines[idx].separator == "||"


def rewrite(command: str) -> str | None:
    """*command* with every masked check stopping the call when it fails.

    Each such pipeline ``P`` becomes
    ``{ ( set -o pipefail; P ); case $? in 0) ;; *) exit $? ;; esac; }``.
    Unlike an ``||`` handler, this preserves errexit inside pipeline functions.
    The braces run in the current shell,
    so ``exit`` ends the whole call. The stages of ``P`` run in subshells anyway, so
    the parentheses change nothing but keep ``pipefail`` from the rest, which runs as
    written if every stage succeeds with ordinary Bash pipeline subshell behavior.
    This opt-in API requires Bash without inherited lastpipe; the adapter cannot
    infer a caller's shell from its input. It is not safe for zsh's parent-shell
    final pipeline stage.
    Calls mentioning ``lastpipe`` are not rewritten: its final stage can run in
    the current shell, which the wrapper cannot preserve. A consumer can fail
    after a check that passed
    (``grep`` without a match, a check cut off by ``head``). The call then ends there,
    with the check's output already shown: cheaper than a denial, after which the
    check has to run again. None when more than that would change.
    """
    if evaluate(command) != MASKED_REASON:
        return None
    pipelines = split_pipelines(command, redirects=True, heredocs=True)
    masked = _masked(pipelines, _pipefail_before(pipelines))
    if (
        not all(masked.values())
        # The wrapper resets both statuses.
        or "pipestatus" in command.lower()
        or "lastpipe" in command.lower()
        or any("$?" in command[slice(*pipelines[idx].span)] for idx in masked)
        or any(_has_fallback(pipelines, idx) for idx in masked)
        or any(any(pipelines[idx].heredoc_bodies) for idx in masked)
    ):
        return None
    for idx in reversed(masked):
        start, end = pipelines[idx].span
        command = (
            f"{command[:start]}{{ ( set -o pipefail; {command[start:end]} );"
            f" case $? in 0) ;; *) exit $? ;; esac; }}{command[end:]}"
        )
    return command
