"""Find(1) argv grammar: which words are primary operands and which run commands."""

import re

# Consume primary operands before recognizing another action. A pattern such
# as `-name -exec` is data, not the beginning of an execution action.
_FIND_VALUE_PRIMARIES = set(
    "-D -files0-from -maxdepth -mindepth -regextype -name -iname -path -ipath "
    "-wholename -iwholename -regex -iregex -lname -ilname -type -xtype -fstype "
    "-uid -gid -user -group -perm -size -links -inum -samefile "
    "-amin -atime -anewer -cmin -ctime -cnewer -mmin -mtime -newer -used "
    "-printf -fprintf -fprint -fprint0 -fls -context -Bmin -Btime -Bnewer -flags".split()
)
_FIND_EXEC_ACTIONS = {"-exec", "-execdir", "-ok", "-okdir"}
# Actions that disclose their own operands. `-ok`/`-okdir` prompt before asking:
# GNU names the command, BSD and bfs show its whole argv.
_FIND_PRINTING_ACTIONS = set(
    "-ok -okdir -printf -fprintf -fprint -fprint0 -fls".split()
)
# Name tests: find does not repeat these operands, but what it prints afterwards
# depends on what they matched.
_FIND_PATTERN_PRIMARIES = set(
    "-name -iname -path -ipath -wholename -iwholename -lname -ilname".split()
)


def _find_action_ranges(args: list[str]) -> list[tuple[str, int, int]]:
    """Return primary operands and execution argv without mistaking data for actions."""
    spans: list[tuple[str, int, int]] = []
    index = 0
    while index < len(args):
        action = args[index]
        if action in _FIND_EXEC_ACTIONS:
            start = index = index + 1
            while index < len(args):
                if args[index] == ";" or (
                    args[index] == "+"
                    and index > start
                    and args[index - 1] == "{}"
                    and action in {"-exec", "-execdir"}
                ):
                    break
                index += 1
            if start < index:
                spans.append((action, start, index))
        elif action in _FIND_VALUE_PRIMARIES or re.fullmatch(
            r"-newer[aBcm][aBcmt]", action
        ):
            start = index + 1
            index = min(index + (2 if action == "-fprintf" else 1), len(args))
            spans.append((action, start, min(index + 1, len(args))))
        index += 1
    return spans


def _find_exec_commands(args: list[str]) -> list[list[str]]:
    """Return the command of every `find -exec ... ;` (or `+`) action."""
    commands: list[list[str]] = []
    index = 0
    while index < len(args):
        if args[index] in {"-exec", "-execdir", "-ok", "-okdir"}:
            command: list[str] = []
            index += 1
            while index < len(args) and args[index] not in {";", "+"}:
                command.append(args[index])
                index += 1
            if command:
                commands.append(command)
        index += 1
    return commands
