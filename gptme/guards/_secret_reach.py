"""Bounded glob and shallow recursive-grep reach; not a shell sandbox.

No command evaluation, cwd tracking, deep walk or directory-symlink traversal.
Complex grep patterns are conservative rather than evaluated with unbounded
backtracking. File contents never enter refusal messages.
"""

import fnmatch
import glob
import os
import re
import shlex
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._brace_expansion import expand_braces
from ._credential_captured_stdin import hoisted_operands
from ._credential_output import _SHELLS, _command_string, _last_command, _unwrap
from ._credential_words import _hoisted_words, _split_words, argument_word
from ._glob_reading import (
    bash_glob_pattern,
    glob_matches,
    glob_with_quotes,
    is_unclear_in_grep,
)

if TYPE_CHECKING:
    from tree_sitter import Node

_LIMIT = 256
# Names a command's globs may list after the entry budget runs out. Every
# match is then checked (about 70us each), so this bounds the guard's latency.
_NAME_LIMIT = 16384
_READERS = {
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "sed",
    "awk",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "ag",
    # Programs that print a file's bytes or lines in another form.
    "base64",
    "basenc",
    "xxd",
    "od",
    "hexdump",
    "strings",
    "nl",
    "tac",
    "rev",
    "cut",
    "paste",
    "sort",
    "uniq",
    "fold",
}


@dataclass
class _Budget:
    remaining: int = field(default_factory=lambda: _LIMIT)
    # Set only when a glob listing ran out of its listing budget and then the
    # name budget. It is only an approximation of "cut short" (the directory
    # could have ended exactly at the cap), but the caller fails closed on it,
    # which is the safe direction. Exhausting the entry budget in a shallow
    # recursive scan does not set this flag: that is pre-existing behaviour and
    # must stay distinguishable from an unresolved operand.
    expansion_truncated: bool = False
    names_remaining: int = field(default_factory=lambda: _NAME_LIMIT)
    # Glob listings get their own entry budget, separate from the entries a
    # shallow scan may spend. Together with the name budget it bounds listing
    # work as before, without letting a listing starve a scan.
    listing_remaining: int = field(default_factory=lambda: _LIMIT)
    # Directories fully listed through the name budget, so later globs over
    # the same directory reuse the names instead of scanning it again.
    name_cache: dict[str, list[str]] = field(default_factory=dict)
    # `.*` gives `.` and `..` in every folder, and nothing is listed for them. So
    # `.*/.*/.*` doubles the paths at each step unless they are counted too.
    dot_folders_remaining: int = field(default_factory=lambda: _LIMIT)

    @property
    def listing_exhausted(self) -> bool:
        return self.listing_remaining <= 0

    def _exhausted(self, listing: bool) -> bool:
        return self.listing_exhausted if listing else self.remaining <= 0

    def entries(
        self, directory: str, *, listing: bool = False
    ) -> Iterator[os.DirEntry[str]]:
        try:
            with os.scandir(directory) as entries:
                while not self._exhausted(listing):
                    entry = next(entries, None)
                    if entry is None:
                        break
                    if listing:
                        self.listing_remaining -= 1
                    else:
                        self.remaining -= 1
                    yield entry
        except OSError:
            return

    def listings(self, directory: str) -> Iterator[os.DirEntry[str]]:
        yield from self.entries(directory, listing=True)


@dataclass
class _Grep:
    flags: str = ""
    patterns: list[str] = field(default_factory=list)
    raw_patterns: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    filters: list[tuple[bool, str]] = field(default_factory=list)
    exclude_dirs: list[str] = field(default_factory=list)
    pattern_file: bool = False
    pattern_files: list[str] = field(default_factory=list)
    crlf: bool = False
    passthru: bool = False
    dereference: bool = False
    ripgrep: bool = False
    silver_searcher: bool = False
    # ag prints the ignore files it loads, whatever the pattern is.
    debug: bool = False
    # A number too big for ag changes which word is the pattern.
    unclear: bool = False
    # ag searches the folder even in a pipe with --vimgrep and three others.
    ignores_pipe: bool = False
    # `ag -g NAME` lists the names in a folder, but prints a file it is given.
    lists_folders: bool = False

    @property
    def searches_hidden(self) -> bool:
        """rg descends into hidden files with --hidden/-. or -uu, ag with --hidden/-u.

        ``--no-hidden`` only cancels an explicit ``--hidden``/``-.``; the
        unrestricted count stays because ripgrep 13 still searches hidden
        files under ``-uu --no-hidden`` (verified with 13.0.0).
        """
        return "." in self.flags or (self.ripgrep and self.flags.count("u") >= 2)


def _raw_arguments(
    args: list[str], node: object | None, extra_args: list[object] | None
) -> list[tuple[str, str]]:
    """Pair each decoded argument with its spelling in the command."""
    raw_by_word: dict[str, list[str]] = {}
    arg_nodes = (
        list(node.children_by_field_name("argument"))  # type: ignore[attr-defined]
        if node is not None
        else []
    )
    if extra_args:
        arg_nodes.extend(extra_args)
    for child in arg_nodes:
        raw = (child.text or b"").decode()
        try:
            raw_by_word.setdefault(argument_word(child), []).append(raw)
        except (ValueError, IndexError):
            continue
    # Keep each occurrence's quoting, including identical decoded arguments.
    return [
        (arg, raw_by_word[arg].pop(0) if raw_by_word.get(arg) else arg) for arg in args
    ]


# ag's options in the letters that _Grep uses. The others change neither which
# files are searched nor whether their lines are printed. --ignore, -G and
# --depth narrow the search; like rg's -g and -t they are not evaluated.
_AG_FLAGS = {
    "-c": "c",
    "--count": "c",
    "--stats-only": "c",
    "-l": "l",
    "--files-with-matches": "l",
    "-L": "l",
    "--files-without-matches": "l",
    "-u": ".",
    "--unrestricted": ".",
    "--hidden": ".",
    "-F": "F",
    "--fixed-strings": "F",
    "-Q": "F",
    "--literal": "F",
    "-v": "v",
    "--invert-match": "v",
    "-w": "w",
    "--word-regexp": "w",
    "-i": "i",
    "--ignore-case": "i",
    "-s": "s",
    "--case-sensitive": "s",
    "-S": "S",
    "--smart-case": "S",
}
_AG_CONTEXT = {"-A", "-B", "-C", "--after", "--before", "--context"}
# The next word that `ag -A`, `-B` and `-C` take as their value. Any other word they
# give back: it is an option of its own, or the pattern.
AG_NUMBER = re.compile(r"\s*[+-]?\d+", re.ASCII)


# The other options whose number ag reads the same way. (It refuses a --width that
# is too big.)
_AG_COUNT = {"-m", "--max-count", "--depth", "--workers"}


def ag_number_too_big(value: str) -> bool:
    """Whether the number that ``value`` starts with does not fit in a C long.

    ag gives such a word back too, and after it every later value of ``-A``, ``-B``
    and ``-C``, also when the number belongs to an option in ``_AG_COUNT``. Which
    word is the pattern is then not worth working out: ask.
    """
    match = AG_NUMBER.match(value)
    if match is None:
        return False
    number = match[0].strip()
    digits = number.lstrip("+-").lstrip("0")
    # The length comes first: int() refuses a very long text.
    return len(digits) > 19 or int(digits or "0") >= 2**63 + number.startswith("-")


_AG_VALUE = {
    "-g",
    "-G",
    "-m",
    "-p",
    "-W",
    "--ackmate-dir-filter",
    "--color-line-number",
    "--color-match",
    "--color-path",
    "--depth",
    "--file-search-regex",
    "--filename-pattern",
    "--ignore",
    "--ignore-dir",
    "--max-count",
    "--pager",
    "--path-to-ignore",
    "--width",
    "--workers",
}
# All long options of ag 2.2.0: which short forms are unique depends on it. Its
# file types (--python) are left out. Next to them more forms are ambiguous, and
# those ag refuses.
_AG_LONG_OPTIONS = frozenset(
    f"--{name}"
    for name in (
        "ackmate ackmate-dir-filter affinity after all-text all-types before break "
        "case-sensitive color color-line-number color-match color-path "
        "color-win-ansi column context count debug depth filename filename-pattern "
        "file-search-regex files-with-matches files-without-matches fixed-strings "
        "follow group heading help hidden ignore ignore-case ignore-dir "
        "invert-match line-numbers list-file-types literal match max-count mmap "
        "multiline no-affinity noaffinity no-break nobreak no-color nocolor "
        "no-filename nofilename no-follow nofollow no-group nogroup no-heading "
        "noheading no-mmap nommap no-multiline nomultiline no-numbers nonumbers "
        "no-pager nopager no-recurse norecurse null numbers only-matching "
        "one-device pager parallel passthrough passthru path-to-ignore print0 "
        "print-all-files print-long-lines recurse search-binary search-files "
        "search-zip silent skip-vcs-ignores smart-case stats stats-only "
        "unrestricted version vimgrep width word-regexp workers"
    ).split()
)
_AG_SAME_OPTION = {"--passthru": "--passthrough"}


def _parse_ag(
    args: list[str],
    *,
    node: object | None = None,
    extra_args: list[object] | None = None,
) -> _Grep:
    """Parse the silver searcher's arguments (checked against ag 2.2.0)."""
    result = _Grep(silver_searcher=True)
    operands: list[tuple[str, str]] = []
    case = "S"
    pending = _raw_arguments(args, node, extra_args)[::-1]

    def option(name: str, value: str | None) -> None:
        """Apply one option; ``value`` is the text attached to it, if any."""
        nonlocal case
        if name in _AG_CONTEXT:
            word = value
            if value is None and not name.startswith("--") and pending:
                word = pending[-1][0]
            result.unclear |= word is not None and ag_number_too_big(word)
            # A separate word counts only after the short form, and only if it is
            # a number: `ag -C TOKEN` and `ag --context 2` search for that word.
            if (
                value is None
                and not name.startswith("--")
                and pending
                and AG_NUMBER.fullmatch(pending[-1][0])
            ):
                value = pending.pop()[0]
            if value is None or value.strip(" +-0"):
                result.flags += "C"
        elif name in _AG_VALUE:
            if value is None and pending:
                value = pending.pop()[0]
            if name in _AG_COUNT and value is not None:
                result.unclear |= ag_number_too_big(value)
            result.lists_folders |= name in {"-g", "--filename-pattern"}
        elif name in {"-f", "--follow", "--nofollow", "--no-follow"}:
            result.dereference = name in {"-f", "--follow"}
        elif name in {"-D", "--debug"}:
            result.debug = True
        elif name == "--passthrough":
            result.passthru = True
        elif name in {"--vimgrep", "--ackmate", "--parallel", "--search-files"}:
            result.ignores_pipe = True
        elif flag := _AG_FLAGS.get(name):
            if flag in "isS":
                case = flag  # the last one wins
            else:
                result.flags += flag

    while pending:
        arg, raw = pending.pop()
        if arg == "--":
            operands.extend(reversed(pending))
            break
        if arg.startswith("--"):
            name, eq, value = arg.partition("=")
            name = _full_long_option(name, _AG_LONG_OPTIONS, _AG_SAME_OPTION)
            option(name, value if eq else None)
        elif arg.startswith("-") and len(arg) > 1:
            for index, letter in enumerate(arg[1:], 1):
                name = f"-{letter}"
                takes_value = name in _AG_CONTEXT or name in _AG_VALUE
                if takes_value:
                    option(name, arg[index + 1 :] or None)
                    break
                option(name, None)
        else:
            operands.append((arg, raw))
    result.flags += case
    if operands and not result.lists_folders:
        pattern, raw_pattern = operands.pop(0)
        result.patterns.append(pattern)
        result.raw_patterns.append(raw_pattern)
    result.files.extend(word for word, _ in operands)
    return result


def _parse_grep(
    args: list[str],
    *,
    ripgrep: bool = False,
    node: object | None = None,
    extra_args: list[object] | None = None,
    workspace: Path | None = None,
) -> _Grep:
    result = _Grep(ripgrep=ripgrep)
    operands: list[tuple[str, str]] = []
    args_iter = iter(_raw_arguments(args, node, extra_args))
    long_flags = {
        "--recursive": "r",
        "--dereference-recursive": "R",
        "--ignore-case": "i",
        "--fixed-strings": "F",
        "--invert-match": "v",
        "--word-regexp": "w",
        "--line-regexp": "x",
        "--quiet": "q",
        "--silent": "q",
        "--files-with-matches": "l",
        "--files-without-match": "l",
        "--count": "c",
        "--null-data": "z",
    }
    value_flags = {
        "--regexp": "e",
        "--file": "f",
        "--include": "include",
        "--exclude": "exclude",
        "--exclude-dir": "exclude_dir",
        "--max-count": "m",
        "--context": "C",
        "--after-context": "A",
        "--before-context": "B",
    }

    if ripgrep:
        # Consume selection operands without treating them as search patterns.
        # Selection is conservative: rg globs have different semantics to grep.
        # --replace/-r takes a value; GNU grep -r is recursive and is not here.
        value_flags["--glob"] = "g"
        value_flags["--iglob"] = "g"
        value_flags["--encoding"] = "encoding"
        value_flags["--replace"] = "replace"
        # These operands must not displace the positional search pattern.
        # Consumption does not simulate preprocessing, filters or output layout.
        value_flags.update(
            dict.fromkeys(
                (
                    "--color",
                    "--colors",
                    "--threads",
                    "--context-separator",
                    "--field-context-separator",
                    "--field-match-separator",
                    "--path-separator",
                    "--sort",
                    "--sortr",
                    "--engine",
                    "--dfa-size-limit",
                    "--regex-size-limit",
                    "--max-depth",
                    "--max-filesize",
                    "--max-columns",
                    "--type",
                    "--type-not",
                    "--type-add",
                    "--type-clear",
                    "--ignore-file",
                    "--pre",
                    "--pre-glob",
                    "--hostname-bin",
                    "--hyperlink-format",
                    "--generate",
                ),
                "operand",
            )
        )
        long_flags.update(
            {
                "--smart-case": "S",
                "--case-sensitive": "s",
                "--hidden": ".",
                "--unrestricted": "u",
                # Filename-only listing: no contents are printed, so it cannot
                # expose a value the way a content search can.
                "--files": "l",
            }
        )
    else:
        value_flags.update(
            {
                "--binary-files": "binary_files",
                "--directories": "d",
                "--devices": "D",
                "--label": "label",
                "--group-separator": "group_separator",
                "--exclude-from": "exclude_from",
            }
        )

    def add_flag(flag: str) -> None:
        # Ripgrep's last case-mode option wins (GNU grep -s is unrelated).
        if ripgrep and flag in {"i", "s", "S"}:
            result.flags = result.flags.translate(str.maketrans("", "", "isS"))
        # GNU grep's last directory mode wins: -r/--directories=recurse vs skip/read.
        if flag in {"r", "R"}:
            result.flags = result.flags.translate(str.maketrans("", "", "rR"))
        if flag == "R":
            # GNU grep retains dereferencing even after a later -r/-d option.
            result.dereference = True
        result.flags += flag

    def value_option(flag: str, value: str, raw_value: str = "") -> None:
        if flag == "e":
            result.patterns.append(value)
            result.raw_patterns.append(raw_value)
        elif flag == "f":
            result.pattern_file = True
            result.pattern_files.append(value)
        elif flag in {"include", "exclude"}:
            result.filters.append((flag == "include", value))
        elif flag == "exclude_dir":
            # grep drops a slash at the end of the pattern, but not of the folder.
            result.exclude_dirs.append(value.rstrip("/") or value)
        elif flag == "exclude_from":
            try:
                path = (
                    os.path.join(workspace, value) if workspace is not None else value
                )
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    data = stream.read(65537)
            except OSError:
                return
            if len(data) > 65536:
                # A partial record must not become an exclusion of its own.
                data = data[:65536].rpartition(b"\n")[0]
            # GNU grep splits only at LF and strips trailing ASCII whitespace.
            for record in data.split(b"\n"):
                record = record.rstrip(b" \t\r\v\f")
                if record:
                    result.filters.append((False, os.fsdecode(record)))
        elif flag == "d":
            # The value may be shortened too: `-d rec`.
            value = _full_long_option(value, _GREP_DIRECTORY_ACTIONS)
            if value == "recurse":
                add_flag("r")
            elif value in {"skip", "read"}:
                result.flags = result.flags.translate(str.maketrans("", "", "rR"))
        elif flag in {"A", "B", "C"} and value.strip("0"):
            result.flags += "C"

    for arg, raw in args_iter:
        if arg == "--":
            operands.extend(args_iter)
            break
        if arg.startswith("--"):
            name, eq, value = arg.partition("=")
            name_length = len(name)
            if not ripgrep:  # rg accepts full names only
                name = _full_long_option(name, _GREP_LONG_OPTIONS, _GREP_SAME_OPTION)
            # --crlf has no short option; -N is ripgrep --no-line-number.
            if ripgrep and name == "--crlf":
                result.crlf = True
                continue
            if ripgrep and name == "--no-crlf":
                result.crlf = False
                continue
            # ripgrep's last of -L/--follow and --no-follow wins.
            if ripgrep and name in {"--follow", "--no-follow"}:
                result.dereference = name == "--follow"
                continue
            # Last-wins against -F/--fixed-strings; GNU grep has no equivalent.
            if ripgrep and name == "--no-fixed-strings":
                result.flags = result.flags.translate(str.maketrans("", "", "F"))
                continue
            # Prints matching and non-matching lines; --passthrough is an alias.
            if ripgrep and name in {"--passthru", "--passthrough"}:
                result.passthru = True
                continue
            if ripgrep and name == "--no-hidden":
                # Clear the explicit --hidden/-. request, but keep the
                # unrestricted count: ripgrep 13 (Ubuntu 22.04) still searches
                # hidden files under `rg -uu --no-hidden` and `rg -u -u
                # --no-hidden`, and only ripgrep 14 makes --no-hidden last-win.
                # The guard runs against whatever rg the user has, so the union
                # (block) is the safe reading.
                result.flags = result.flags.replace(".", "")
                continue
            if name in value_flags:
                if eq:
                    raw_value = _raw_option_value(raw, name_length + 1)
                else:
                    value, raw_value = next(args_iter, ("", ""))
                if value_flags[name] in {
                    "include",
                    "exclude",
                    "exclude_dir",
                    "exclude_from",
                }:
                    value = _expand_parameters(raw_value)
                value_option(value_flags[name], value, raw_value)
            else:
                add_flag(long_flags.get(name, ""))
            continue
        if arg.startswith("-") and len(arg) > 1:
            for index, flag in enumerate(arg[1:], 1):
                if ripgrep and flag == "L":
                    result.dereference = True
                # rg -L follows symlinks and -z searches compressed files;
                # neither has GNU grep's filename-only/NUL-record meaning.
                # rg -r/--replace consumes a replacement operand.
                if flag not in "ABC" and not (ripgrep and flag in "LzErjtTM"):
                    add_flag(flag)
                if flag in "123456789":
                    result.flags += "C"
                if flag in "efmABCdD" or (ripgrep and flag in "gErjtTM"):
                    if arg[index + 1 :]:
                        value = arg[index + 1 :]
                        raw_value = _raw_option_value(raw, index + 1)
                    else:
                        value, raw_value = next(args_iter, ("", ""))
                    value_option(flag, value, raw_value)
                    break
            continue
        operands.append((arg, raw))
    if not result.patterns and not result.pattern_file and operands:
        pattern, raw_pattern = operands.pop(0)
        result.patterns.append(pattern)
        result.raw_patterns.append(raw_pattern)
    result.files.extend(word for word, _ in operands)
    return result


# GNU grep's long options, all of them: which short forms are unique depends on it.
_GREP_LONG_OPTIONS = frozenset(
    f"--{name}"
    for name in (
        "after-context basic-regexp before-context binary binary-files byte-offset "
        "color colour context count dereference-recursive devices directories "
        "exclude exclude-dir exclude-from extended-regexp file files-with-matches "
        "files-without-match fixed-regexp fixed-strings group-separator help "
        "ignore-case include initial-tab invert-match label line-buffered "
        "line-number line-regexp max-count no-filename no-group-separator "
        "no-ignore-case no-messages null null-data only-matching perl-regexp quiet "
        "recursive regexp silent text unix-byte-offsets version with-filename "
        "word-regexp"
    ).split()
)
_GREP_DIRECTORY_ACTIONS = frozenset({"read", "recurse", "skip"})
_GREP_SAME_OPTION = {"--fixed-regexp": "--fixed-strings", "--colour": "--color"}


def _full_long_option(
    name: str, options: frozenset[str], same: dict[str, str] | None = None
) -> str:
    """Complete a long option the way getopt_long does: any unique start counts.

    An ambiguous or unknown name is returned as it is; the program refuses it.
    ``same`` maps second names of an option to the first one.
    """
    same = same or {}
    if name in options:
        return same.get(name, name)
    found = {same.get(option, option) for option in options if option.startswith(name)}
    return found.pop() if len(found) == 1 else name


def _raw_option_value(raw: str, prefix_length: int) -> str:
    """Remove a decoded option prefix while retaining the value's shell quoting."""
    quote = ""
    index = 0
    consumed = 0
    while index < len(raw) and consumed < prefix_length:
        char = raw[index]
        if char == quote:
            quote = ""
        elif char in "\"'" and not quote:
            quote = char
        else:
            if char == "\\" and quote != "'":
                following = raw[index + 1 : index + 2]
                if following == "\n":
                    index += 2
                    continue
                if not quote or following in {"$", "`", '"', "\\"}:
                    index += 1
            consumed += 1
        index += 1
    # If the option prefix ended inside quotes, reopen them for the suffix.
    return quote + raw[index:]


def _dollar_expand(raw: str, index: int) -> tuple[str, int]:
    """Expand $VAR/${VAR}; unset names become empty, matching Bash."""
    if index + 1 < len(raw) and raw[index + 1] == "{":
        end = raw.find("}", index + 2)
        if end < 0:
            return "$", index + 1
        name = raw[index + 2 : end]
        return os.environ.get(name, ""), end + 1
    start = index + 1
    if start < len(raw) and (raw[start].isalpha() or raw[start] == "_"):
        end = start + 1
        while end < len(raw) and (raw[end].isalnum() or raw[end] == "_"):
            end += 1
        name = raw[start:end]
        return os.environ.get(name, ""), end
    return "$", index + 1


def _expand_parameters(raw: str) -> str:
    """Quote-aware $VAR expansion without globbing or field splitting."""
    quote = ""
    escaped = False
    out: list[str] = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if escaped:
            out.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            # Bash double quotes only remove backslashes before these characters.
            if quote == '"' and raw[index + 1 : index + 2] not in {
                "$",
                "`",
                '"',
                "\\",
                "\n",
            }:
                out.append(char)
            elif raw[index + 1 : index + 2] == "\n":
                index += 2
                continue
            else:
                escaped = True
            index += 1
            continue
        if quote:
            if char == quote:
                quote = ""
                index += 1
                continue
            if quote == '"' and char == "$":
                replacement, index = _dollar_expand(raw, index)
                out.append(replacement)
                continue
            out.append(char)
            index += 1
            continue
        if char in "\"'":
            quote = char
            index += 1
            continue
        if char == "$":
            replacement, index = _dollar_expand(raw, index)
            out.append(replacement)
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _expand_fields(raw: str) -> list[str]:
    """Expand $VAR and split unquoted expansions on default IFS whitespace.

    Quote state can change inside a word: ``""$NEEDLE`` still field-splits the
    unquoted expansion. Empty unquoted expansions contribute no field; empty
    quoted strings remain as an empty field.
    """
    quote = ""
    escaped = False
    field: list[str] = []
    quoted = False
    fields: list[str] = []

    def finish_field() -> None:
        nonlocal quoted
        if quoted or "".join(field):
            fields.append("".join(field))
        field.clear()
        quoted = False

    index = 0
    while index < len(raw):
        char = raw[index]
        if escaped:
            field.append(char)
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            if quote == '"' and raw[index + 1 : index + 2] not in {
                "$",
                "`",
                '"',
                "\\",
                "\n",
            }:
                field.append(char)
            elif raw[index + 1 : index + 2] == "\n":
                index += 2
                continue
            else:
                escaped = True
            index += 1
            continue
        if quote:
            if char == quote:
                quote = ""
                index += 1
                continue
            if quote == '"' and char == "$":
                replacement, index = _dollar_expand(raw, index)
                field.append(replacement)
                continue
            field.append(char)
            index += 1
            continue
        if char in "\"'":
            quote = char
            quoted = True
            index += 1
            continue
        if char == "$":
            replacement, index = _dollar_expand(raw, index)
            for part in re.split(r"([ \t\n]+)", replacement):
                if part and part[0] in " \t\n":
                    finish_field()
                else:
                    field.append(part)
            continue
        field.append(char)
        index += 1
    finish_field()
    return fields


def _expand_grep_patterns(grep: _Grep) -> list[str]:
    """Expand $VAR in grep patterns unless the operand was single-quoted.

    Unquoted expansions field-split on default IFS whitespace; extra fields
    become file operands, matching the shell's argv rewrite before grep.
    Mixed quotes are tracked inside the word rather than by the first character.
    """
    patterns: list[str] = []
    extra_files: list[str] = []
    dropped_empty_unquoted = False
    # Raw values are captured when parsing each option, not recovered by the
    # decoded pattern: attached options and repeated values can differ in quoting.
    for raw in grep.raw_patterns:
        fields = _expand_fields(raw)
        if not fields:
            dropped_empty_unquoted = True
            continue
        patterns.append(fields[0])
        extra_files.extend(fields[1:])
    grep.patterns = patterns
    grep.files.extend(extra_files)
    # Unquoted empty expansions are removed as words. A leftover file operand
    # then becomes the pattern, matching grep's argv rewrite.
    if dropped_empty_unquoted and not grep.patterns and grep.files:
        grep.patterns.append(grep.files.pop(0))
    return extra_files


def _stdin_redirect_raws(redirects: list[object]) -> list[str]:
    """Return raw stdin file-redirect destinations for a command's redirects."""
    raws: list[str] = []
    for child in redirects:
        if getattr(child, "type", None) != "file_redirect":
            continue
        descriptor = None
        operator = ""
        dest = child.child_by_field_name("destination")  # type: ignore[attr-defined]
        for part in child.children:  # type: ignore[attr-defined]
            text = (part.text or b"").decode()
            if part.type == "file_descriptor":
                descriptor = text
            elif not operator and text in {"<", ">", ">>", "<&", ">&", "<<", "<<<"}:
                operator = text
        if operator != "<" or descriptor not in {None, "0"}:
            continue
        if dest is None or dest.type == "number" or dest.text is None:
            continue
        raws.append(dest.text.decode())
    return raws


def _tilde_expand(raw: str, index: int) -> tuple[str, int]:
    end = index + 1
    while end < len(raw) and (raw[end].isalnum() or raw[end] in "_-"):
        end += 1
    return os.path.expanduser(raw[index:end]), end


def _glob_patterns(raw: str, *, include_literal: bool = False) -> list[str]:
    """Preserve quoting and split unquoted expansions on default IFS whitespace."""
    quote = ""
    escaped = False
    active = False
    # Each character, and whether it was quoted
    pattern: list[tuple[str, bool]] = []
    fields: list[str] = []

    def finish_field() -> None:
        if pattern:
            fields.append(glob_with_quotes(pattern))
        pattern.clear()

    index = 0
    while index < len(raw):
        char = raw[index]
        if escaped:
            pattern.append((char, True))
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            # Inside double quotes Bash preserves backslashes before ordinary
            # characters, including pathname components such as config\\keys.
            if quote == '"' and raw[index + 1 : index + 2] not in {
                "$",
                "`",
                '"',
                "\\",
                "\n",
            }:
                pattern.append((char, True))
            elif raw[index + 1 : index + 2] == "\n":
                index += 2
                continue
            else:
                escaped = True
            index += 1
            continue
        if quote:
            if char == quote:
                quote = ""
                index += 1
                continue
            if quote == '"' and char == "$":
                replacement, index = _dollar_expand(raw, index)
                pattern.extend((c, True) for c in replacement)
                continue
            pattern.append((char, True))
            index += 1
            continue
        if char in "\"'":
            quote = char
            index += 1
            continue
        if char == "$":
            replacement, index = _dollar_expand(raw, index)
            # Only expansion results undergo field splitting, not literal or
            # quoted whitespace. Prefix/suffix text joins the first/last field.
            for part in re.split(r"([ \t\n]+)", replacement):
                if part and part[0] in " \t\n":
                    finish_field()
                else:
                    active |= any(marker in part for marker in "*?[")
                    pattern.extend((c, False) for c in part)
            continue
        if char == "~" and not pattern:
            replacement, index = _tilde_expand(raw, index)
            pattern.extend((c, False) for c in replacement)
            continue
        active |= char in "*?["
        pattern.append((char, False))
        index += 1
    finish_field()
    # Discovery needs every field once an operand splits or contains a glob;
    # literal roots must not disappear beside a wildcard field. Leave ordinary
    # single literal operands to the existing normalized-path policy, except
    # recursive roots: their quote-aware expansion must not run a second time.
    return fields if include_literal or active or len(fields) > 1 else []


def _touching(arguments: Iterable["Node"]) -> list[list["Node"]]:
    """The arguments of a command, those without a space between them as one.

    The parser makes two of a word such as `[[\\:lower:]]x`; for bash it is one.
    """
    words: list[list[Node]] = []
    for argument in arguments:
        if words and words[-1][-1].end_byte == argument.start_byte:
            words[-1].append(argument)
        else:
            words.append([argument])
    return words


def _dot_folders(component: str) -> list[str]:
    """The folders a glob such as `.*` or `.?` stands for in bash before 5.2.

    `..` holds the current folder, but is only looked at a few levels down. So
    `.` is given with it.
    """
    if not component.startswith(".") or not glob.has_magic(component):
        return []
    component = bash_glob_pattern(component)
    return [".", ".."] if fnmatch.fnmatchcase("..", component) else []


def _via_dot_folder(path: str) -> bool:
    """Whether a match is, or is below, the `.` or `..` that `.*` stands for.

    The first part is the folder that `_expand` starts in, which can be `.` too.
    """
    return not {".", ".."}.isdisjoint(path.split(os.sep)[1:])


def _expand(
    pattern: str,
    budget: _Budget,
    *,
    workspace: Path | None = None,
    widest: bool = False,
) -> Iterator[str]:
    """Expand pattern components, keeping the starting directory literal.

    Before bash 5.2, also on macOS, `.*` matches `.` and `..` too, so these are
    always given. With ``widest``, so are names that need a setting of the shell.

    Listings spend a dedicated listing budget and then the name budget, not the
    entry budget: resolving an operand's matches up front must not take the
    entries its matched directories need to be scanned.
    """
    paths = [os.sep if os.path.isabs(pattern) else str(workspace or ".")]
    for component in Path(pattern).parts:
        if component == os.sep:
            continue
        component = bash_glob_pattern(component)
        next_paths: list[str] = []
        for parent in paths:
            if glob.has_magic(component):
                # Only a folder has them.
                dot_folders = _dot_folders(component) if os.path.isdir(parent) else []
                if len(dot_folders) > budget.dot_folders_remaining:
                    budget.expansion_truncated = True
                    dot_folders = []
                budget.dot_folders_remaining -= len(dot_folders)
                next_paths.extend(os.path.join(parent, name) for name in dot_folders)
                first = len(next_paths)
                next_paths.extend(
                    entry.path
                    for entry in budget.listings(parent)
                    if glob_matches(entry.name, component, widest=widest)
                )
                if budget.listing_exhausted:
                    # The listing may have stopped mid-directory, or an earlier
                    # glob spent the command's listing budget. Finish it by
                    # name: every match must still be checked, because a
                    # harmless-looking match (logs/x.log) can be a symlink to
                    # a secret. Only fail closed if the names cap runs out too.
                    matches = _matching_names(parent, component, budget, widest=widest)
                    if matches is None:
                        budget.expansion_truncated = True
                    else:
                        next_paths[first:] = matches
            else:
                candidate = os.path.join(parent, component)
                if os.path.lexists(candidate):
                    next_paths.append(candidate)
        paths = next_paths
    if pattern.endswith(("/", "/.")):
        # `*/` names folders only, and links to them.
        paths = [path for path in paths if os.path.isdir(path)]
    yield from paths


def _surely_matches(pattern: str, matches: set[str], workspace: Path | None) -> bool:
    """Whether bash finds these matches of ``pattern`` too, in any locale.

    `_expand` finds more where brackets can't be written for fnmatch. And for `?` and
    brackets, a letter beyond ASCII is one character or several, depending on the locale.
    """
    if any(is_unclear_in_grep(part) for part in Path(pattern).parts):
        return False
    if "?" not in pattern and "[" not in pattern:
        return True
    root = str(workspace or ".")
    return all(match.removeprefix(root).isascii() for match in matches)


def _matching_names(
    parent: str, component: str, budget: _Budget, *, widest: bool = False
) -> list[str] | None:
    """Every entry of ``parent`` matching ``component``, listed by name only.

    Spends the command's name budget; returns None once it runs out, so the
    caller cannot conclude that an unlisted entry does not match. A fully
    listed directory is cached so later globs do not scan it again.
    """
    names = budget.name_cache.get(parent)
    if names is None:
        names = []
        try:
            listing = os.scandir(parent)
        except OSError:
            # The shell finds no matches under a parent it cannot open (a
            # plain file, a dangling link, an unreadable directory).
            return []
        try:
            with listing as entries:
                while budget.names_remaining > 0:
                    entry = next(entries, None)
                    if entry is None:
                        budget.name_cache[parent] = names
                        break
                    budget.names_remaining -= 1
                    names.append(entry.name)
                else:
                    # Cap reached: like the entry budget, this may also fire
                    # when the directory ended exactly here, which fails
                    # closed (the safe direction).
                    return None
        except OSError:
            # A read error mid-listing leaves an unknown tail: fail closed
            # instead of treating the partially collected names as complete.
            return None
    return [
        os.path.join(parent, name)
        for name in names
        if glob_matches(name, component, widest=widest)
    ]


def _may_give_option(patterns: Iterable[str], workspace: Path | None) -> bool:
    """Whether one of the shell's globs matches a name such as `-m` in the folder."""
    # Not by Path: it drops the `./` of `./*`, which keeps a name from being an option.
    parts = {pattern.split("/", 1)[0] for pattern in patterns}
    first_parts = {bash_glob_pattern(part) for part in parts if glob.has_magic(part)}
    if not first_parts:
        return False
    names = _matching_names(str(workspace or "."), "-?*", _Budget())
    if names is None:
        return True  # too many to list, so one of them may be
    return any(
        glob_matches(os.path.basename(name), part, widest=True)
        for name in names
        for part in first_parts
    )


def _shallow_files(
    directory: str,
    budget: _Budget,
    *,
    follow_file_symlinks: bool = False,
    include_hidden: bool = True,
) -> Iterator[str]:
    # Prioritize the root before spending the shared budget on child entries.
    children = [
        entry
        for entry in budget.entries(directory)
        if include_hidden or not entry.name.startswith(".")
    ]
    for entry in children:
        if entry.is_file(follow_symlinks=follow_file_symlinks):
            yield entry.path
    for entry in children:
        if entry.is_dir(follow_symlinks=False):
            for child in budget.entries(entry.path):
                if (include_hidden or not child.name.startswith(".")) and child.is_file(
                    follow_symlinks=follow_file_symlinks
                ):
                    yield child.path


def _check_with_share(
    check: Callable[..., str | None],
    path: str,
    *,
    scanned: bool,
    operand: str,
    budget: _Budget,
    operands_left: int,
    cut_short: list[tuple[str, bool, str, int]] | None = None,
) -> str | None:
    """Check one path against a fair share of the shared directory budget.

    A single shallow scan used to be able to spend the whole budget, leaving
    later operands or glob matches unchecked: a glob-matched directory scanned
    first drained it before a literal operand (or a later match, which may
    hold a secret) was looked at. ``operands_left`` counts the remaining share
    holders, so giving each one a share keeps none silently unchecked. The
    floor of one entry can overspend the nominal cap by at most the number of
    remaining shares, which is bounded by the command length and match budget.
    If ``cut_short`` is given, a scan that used its whole share is recorded so
    leftover entries can be handed back to it once every share is known.
    """
    share = max(1, budget.remaining // max(1, operands_left))
    # A shallow scan never lists a glob, so the scan budget has no listing or
    # name budget of its own: those command-level counters stay on the parent.
    operand_budget = _Budget(remaining=share, listing_remaining=0, names_remaining=0)
    found = check(path, scanned=scanned, operand=operand, budget=operand_budget)
    budget.remaining -= share - operand_budget.remaining
    if cut_short is not None and found is None and operand_budget.remaining <= 0:
        cut_short.append((path, scanned, operand, share))
    return found


def _grep_may_print_values(grep: _Grep | None) -> bool:
    """Whether the reader can print file contents, so an unresolved operand matters.

    ``-l``/``-L`` list filenames, ``-q`` is quiet and ``-c`` prints counts; none
    can leak a value, so an unresolvable glob there is not worth refusing. A
    plain file reader (``grep is None``) always can.
    """
    if grep is None:
        return True
    return not (set(grep.flags) & set("qlLc"))


def _env_value_lines(lines: list[str]) -> list[str]:
    """Lines of an env file that carry a value, incl. those of a quoted multiline one."""
    kept: list[str] = []
    quote = ""  # the quote a value opened on an earlier line
    for line in lines:
        if quote:
            kept.append(line)
            rest = line
        elif "=" in line and not line.lstrip().startswith("#"):
            kept.append(line)
            value = line.partition("=")[2].lstrip()
            if value[:1] not in ("'", '"'):
                continue
            quote, rest = value[0], value[1:]
        else:
            continue
        if quote == '"':
            rest = re.sub(r"\\.", "", rest)
        if quote in rest:
            quote = ""
    return kept


_READ_LIMIT = 65536


def _read_start(path: str) -> str:
    # O_NONBLOCK avoids blocking if a file is replaced with a FIFO.
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, errors="replace", newline="") as stream:
        return stream.read(_READ_LIMIT)


# What an ``.npmrc`` may hold without being a login: known settings with a value that
# cannot be one. Anything not listed counts as a possible login, comments included.
_NPM_SWITCHES = """
    allow-same-version always-auth audit auto-install-peers bin-links color
    commit-hooks dedupe-peer-dependents depth disallow-workspace-cycles
    enable-pre-post-scripts engine-strict fetch-retries fetch-retry-factor
    fetch-retry-maxtimeout fetch-retry-mintimeout fetch-timeout force
    foreground-scripts format-package-lock frozen-lockfile fund git-tag-version
    global hoist ignore-scripts ignore-workspace-root-check include-workspace-root
    install-links json legacy-peer-deps link-workspace-packages lockfile
    lockfile-version long manage-package-manager-versions maxsockets
    min-release-age network-concurrency offline omit-lockfile-registry-resolved optional
    package-lock package-lock-only package-manager-strict prefer-dedupe
    prefer-frozen-lockfile prefer-offline prefer-online prefer-workspace-packages
    production progress provenance recursive-install
    resolve-peers-from-workspace-root save save-bundle save-dev save-exact
    save-optional save-peer save-prod save-workspace-protocol shamefully-hoist
    shared-workspace-lockfile shrinkwrap side-effects-cache sign-git-commit
    sign-git-tag strict-peer-dependencies strict-peer-deps strict-ssl symlink
    timeout unicode update-notifier verify-store-integrity workspace-concurrency
    workspaces workspaces-update
""".split()
_NPM_WORDS = {
    "access": "public restricted",
    "allow-git": "all none root",
    "audit-level": "info low moderate high critical none",
    "auth-type": "legacy web",
    "include": "prod dev optional peer",
    "install-strategy": "hoisted nested shallow linked",
    "loglevel": "silent error warn notice http timing info verbose silly",
    "node-linker": "hoisted isolated pnp",
    "omit": "dev optional peer",
    "replace-registry-host": "never always npmjs",
    "resolution-mode": "highest time-based lowest-direct",
    "save-prefix": "^ ~",
    "save-workspace-protocol": "rolling",
}
_NPM_VARIABLE = r"\$\{\w+\??\}"
# Host, port and folders. A longer folder name could be a token,
# ``https://npm.example/<token>/account/``.
_NPM_ADDRESS = r"[A-Za-z0-9.-]+(?::\d{1,5})?(?:/[\w.~-]{0,11})*"


def _npm_setting(key: str, value: str) -> str:
    value = rf"(?:{value}|{_NPM_VARIABLE})?"
    return rf"(?:{key})[ \t]*=[ \t]*(?:{value}|\"{value}\"|'{value}')"


_NPM_SWITCH = rf"(?:{'|'.join(_NPM_SWITCHES)})"
_NPM_LOGIN = r"_auth|_authToken|_password|username|email|certfile|keyfile"
_NPM_HARMLESS_LINE = re.compile(
    "|".join(
        [
            _NPM_SWITCH,  # without a value: true
            rf"(?://{_NPM_ADDRESS}/:)?"
            + _npm_setting(_NPM_SWITCH, r"(?:true|false|null|\d{1,9})"),
            *(
                _npm_setting(key, f"(?:{'|'.join(map(re.escape, words.split()))})")
                for key, words in _NPM_WORDS.items()
            ),
            _npm_setting(
                r"(?:@[\w.~-]+:)?registry",
                rf"https?://(?:{_NPM_VARIABLE}(?::{_NPM_VARIABLE})?@)?{_NPM_ADDRESS}",
            ),
            # A login that is only named: ``_authToken=${NPM_TOKEN}``, or empty.
            rf"(?://{_NPM_ADDRESS}/:)?" + _npm_setting(_NPM_LOGIN, _NPM_VARIABLE),
        ]
    ),
    re.ASCII,
)


def _npmrc_other_lines(lines: list[str]) -> list[str]:
    """Lines of an ``.npmrc`` that are not known to be harmless.

    Many projects check in an ``.npmrc`` with settings only, and a search of the
    project should not ask because of it.
    """
    return [
        line
        for line in lines
        if (setting := line.removesuffix("\r").strip(" \t"))
        and not _NPM_HARMLESS_LINE.fullmatch(setting)
    ]


def _matches_values(grep: _Grep, path: str) -> bool:
    if set(grep.flags) & set("qlLc"):
        return False
    npmrc = Path(path).name == ".npmrc"
    if npmrc:
        try:
            text = _read_start(path)
        except OSError:
            return False
        # What a longer file holds after the part that was read is unknown.
        npmrc = len(text) < _READ_LIMIT
        if npmrc and not _npmrc_other_lines(text.split("\n")):
            return False
    # --passthru prints every searched line, including non-matches.
    if grep.passthru:
        return True
    if grep.pattern_file or "v" in grep.flags or not grep.patterns:
        return True
    try:
        text = _read_start(path)
    except OSError:
        return False
    lines = text.split("\0") if "z" in grep.flags else text.split("\n")
    if grep.crlf and "z" not in grep.flags:
        lines = [line.removesuffix("\r") for line in lines]
    if Path(path).name.startswith(".env") and not set(grep.flags) & {"C", "z"}:
        lines = _env_value_lines(lines)
    # With -C a harmless line can bring its neighbours along.
    if npmrc and not set(grep.flags) & {"C", "z"}:
        lines = _npmrc_other_lines(lines)
    # Smart case is selected for the entire pattern set, not each alternative.
    ignore_case = "i" in grep.flags or (
        "S" in grep.flags
        and not any(char.isupper() for pattern in grep.patterns for char in pattern)
    )
    for pattern in (part for operand in grep.patterns for part in operand.split("\n")):
        if "F" in grep.flags:
            source = re.escape(pattern)
        else:
            # Only non-repeating regex syntax is evaluated. This intentionally
            # over-approximates complex BRE/ERE/PCRE rather than risk ReDoS.
            # BRE treats internal ^/$ as literals, unlike Python re. Keep
            # edge anchors precise; conservatively handle ambiguous positions.
            if (
                any(char in pattern for char in "*+?{(|\\")
                or any(marker in pattern for marker in ("[:", "[.", "[="))
                or "^" in pattern[1:]
                or "$" in pattern[:-1]
            ):
                return True
            source = pattern
        if "w" in grep.flags and grep.silver_searcher:
            # ag wants a word boundary: `ag -w =` finds KEY=value, `grep -w =` not.
            # Its letters are ASCII only, so é next to a word is a boundary.
            source = rf"(?:^|(?a:\b))(?:{source})(?:$|(?a:\b))"
        elif "w" in grep.flags:
            source = rf"(?<!\w)(?:{source})(?!\w)"
        if "x" in grep.flags:
            source = rf"^(?:{source})$"
        flags = re.IGNORECASE if ignore_case else 0
        # GNU grep -z lets `.` match an embedded LF inside the NUL record.
        # Ripgrep --null-data does not; its -z is --search-zip, not this flag.
        if "z" in grep.flags and not grep.ripgrep:
            flags |= re.DOTALL
        try:
            regex = re.compile(source, flags)
        except re.error:
            return True
        if any(regex.search(line) for line in lines):
            return True
        # ag searches the whole text, so a range like [\t-~] can match a line break,
        # and it prints every line of the match. The lookahead finds matches that
        # overlap, too.
        if grep.silver_searcher and any(
            "\n" in match[1]
            for match in re.finditer(rf"(?=({source}))", text, flags | re.MULTILINE)
        ):
            return True
    return False


def _filter_matches(name: str, pattern: str, *, include: bool) -> bool:
    """Whether a file name filter of grep counts for *name*.

    `[^a]` is "not a", but with POSIXLY_CORRECT set, which can't be seen here, it is
    "^ or a". An include counts in either reading, an exclude only in both. So it is
    with what is not read here, such as a backslash: `\\p*` is `p*` for grep. The locale
    says whether `é` is a letter, and whether it is one character or two.
    """
    if is_unclear_in_grep(pattern) or (
        not name.isascii() and any(char in pattern for char in "[?")
    ):
        return include
    readings = {bash_glob_pattern(pattern, caret_negates=c) for c in (True, False)}
    matches = [fnmatch.fnmatchcase(name, reading) for reading in readings]
    return any(matches) if include else all(matches)


def _selected(grep: _Grep, path: str, root: str) -> bool:
    basename = Path(path).name
    # GNU grep uses the last matching rule; an initial include changes the
    # default to exclusion, while an initial exclude leaves it inclusion.
    selected = not grep.filters or not grep.filters[0][0]
    for include, pattern in grep.filters:
        if _filter_matches(basename, pattern, include=include):
            selected = include
    if not selected:
        return False
    dirs = Path(os.path.relpath(path, root)).parts[:-1]
    return not any(
        _filter_matches(d, p, include=False) for d in dirs for p in grep.exclude_dirs
    )


def _operand_spellings(path: str, operand: str) -> list[str]:
    """How grep may see the operand that led to *path*.

    That is as typed, with the names a glob matched. *path* alone won't do: it has
    lost a leading `./` and has the folders of the workspace, which grep never sees.
    """
    parts = operand.split("/")
    # The shell puts something else there, so grep may see the whole path.
    unclear = operand.startswith("~") or bool(set("$`") & set(operand))
    if glob.has_magic(operand):
        unclear |= ".." in parts
        names = path.split("/")
        for i in reversed(range(len(parts))):
            if parts[i] not in ("", ".") and names:
                parts[i] = names.pop()
    return ["/".join(parts), *([operand, path] if unclear else [])]


def _named_file_selected(grep: _Grep, path: str, operand: str) -> bool:
    """`_selected` for a file named on the command line.

    An include is compared with the path as given there, from any `/` on:
    `--include='[!p]*' x ./prod.env` reads the file, because of the dot.
    """
    tails = [
        "/".join(parts[i:])
        for parts in (s.split("/") for s in _operand_spellings(path, operand))
        for i in range(len(parts))
    ]
    names = [*tails, *(f"./{tail}" for tail in tails)]
    selected = not grep.filters or not grep.filters[0][0]
    for include, pattern in grep.filters:
        if any(
            _filter_matches(n, pattern, include=include)
            for n in (names if include else [os.path.basename(path)])
        ):
            selected = include
    return selected


def _stdin_from_pipeline(node: object) -> bool:
    """True when the command's stdin is the pipe from a preceding command.

    ripgrep reads standard input when it gets no path operand and stdin is not
    a terminal, so `printf TOKEN | rg TOKEN` never scans the cwd.
    """
    parent = getattr(node, "parent", None)
    if parent is None or parent.type != "pipeline":
        return False
    return getattr(node, "prev_named_sibling", None) is not None


def _reader_operands(args: list[str]) -> list[str]:
    """Non-flag words, plus every word after a literal ``--`` separator.

    After ``--`` the shell passes words verbatim, so a dash-prefixed name is a
    filename the reader will open. Keep it as an operand (globs included)
    instead of dropping it as a flag.
    """
    operands: list[str] = []
    separated = False
    for word in args:
        if not separated and word == "--":
            separated = True
            continue
        if separated or not word.startswith("-"):
            operands.append(word)
    return operands


def _excludes_operand(grep: _Grep, path: str, operand: str) -> bool:
    """Whether ``--exclude-dir`` skips a folder named on the command line.

    grep compares the name as typed, and never skips `.`: neither `*` nor the name
    of the current folder keeps it from searching there. A slash at the end belongs
    to the name, so `--exclude-dir=sub` doesn't skip `sub/`.
    """
    if os.path.basename(operand.rstrip("/")) == ".":
        return False
    name = Path(path).name
    names = {f"{name}/" if operand.endswith("/") else name}
    if set("$`") & set(operand):  # the slash can come out of a variable
        names = {name, f"{name}/"}
    return any(
        all(_filter_matches(n, p, include=False) for n in names)
        for p in grep.exclude_dirs
    )


def _check_reader_path(
    path: str,
    scanned: bool,
    operand: str,
    *,
    grep: _Grep | None,
    recursive: bool,
    reader_name: str,
    stdin_operands: set[str],
    budget: _Budget,
    is_secret: Callable[[str], bool],
    links_to_secret: Callable[[str], bool],
) -> str | None:
    """Return ``path`` (or a shallow secret below it) if a reader would leak it."""
    # Set for glob matches and literal reader arguments alike. These are
    # concrete names, so their link targets count too.
    if (
        scanned
        and (is_secret(os.path.abspath(path)) or links_to_secret(path))
        and os.path.isfile(path)
    ):
        # GNU grep reads stdin when recursion is off and no FILE operand is
        # given; --include/--exclude then do not apply.
        skip_name_filters = operand in stdin_operands and not recursive
        if grep is None or (
            (skip_name_filters or _named_file_selected(grep, path, operand))
            and _matches_values(grep, path)
        ):
            return path
    if recursive and grep:
        if _excludes_operand(grep, path, operand):
            return None
        for reached in _shallow_files(
            path,
            budget,
            follow_file_symlinks=grep.dereference,
            include_hidden=reader_name not in {"rg", "ag"} or grep.searches_hidden,
        ):
            # Recursion results are concrete names grep will read, so their
            # link targets count whatever spelling produced the search root
            # (including the implicit "." root of a recursive grep with no
            # FILE operand).
            if (
                (is_secret(os.path.abspath(reached)) or links_to_secret(reached))
                and _selected(grep, reached, path)
                and _matches_values(grep, reached)
            ):
                return reached
    return None


def _is_whole_command(node: Any, roots: list[Any]) -> bool:
    """Whether nothing but a pipeline is around a command: no `cd`, no other script."""
    root = node
    while root.parent is not None:
        root = root.parent
        if root.type not in {"pipeline", "redirected_statement", "program"}:
            return False
    return root in roots and root.named_child_count == 1


def find_secret_reach(
    command: str,
    is_secret: Callable[[str], bool],
    normalize: Callable[[str], str],
    *,
    links_to_secret: Callable[[str], bool] = lambda _path: False,
    workspace: Path | None = None,
) -> str | None:
    """Find a literal reader's direct, glob or shallow recursive secret operand."""
    from ._bash_parse import parse_readings

    def anchor(path: str) -> str:
        # Shell sessions can have a cwd distinct from the server process. Anchor
        # before filesystem discovery, without changing cwd or resolving symlinks.
        return os.path.join(workspace, path) if workspace is not None else path

    # Each script brings its own redirect table: byte offsets start at 0 in every
    # parsed tree, so a shared one would hand a command another script's redirects.
    pending: list[tuple[Any, dict[tuple[int, int, str], list[Any]]]] = []
    unjudged: set[bytes] = set()  # commands with too many words in their braces
    # Braces copy a substitution: `{1..1000}$(bash -c ...)` has 1,000 equal commands,
    # and a script in each of them can do the same again. One of them is enough.
    judged: set[tuple[bytes | None, tuple[bytes | None, ...], bool, bool]] = set()

    def add_script(script: str) -> None:
        # As written too: `sh` may be a shell that expands no braces.
        source = script.encode()
        expanded, left = expand_braces(source)
        unjudged.update(left)
        for reading in dict.fromkeys([source, expanded]):
            pending.extend((root, {}) for root in parse_readings(reading))

    add_script(command)
    outer_roots = [root for root, _ in pending]
    while pending:
        node, redirected = pending.pop()
        pending.extend((child, redirected) for child in node.named_children)
        if node.type == "redirected_statement":
            body = node.child_by_field_name("body")
            redirect_nodes = [
                c for c in node.named_children if c.type.endswith("_redirect")
            ]
            if body is not None and redirect_nodes:
                target = _last_command(body)
                redirected.setdefault(
                    (target.start_byte, target.end_byte, target.type), []
                ).extend(redirect_nodes)
            continue
        if node.type == "command_name" and node.text in unjudged:
            return (node.text or b"").decode(errors="replace")
        if node.type != "command":
            continue
        hoisted = redirected.get((node.start_byte, node.end_byte, node.type), [])
        whole_command = _is_whole_command(node, outer_roots)
        key = (
            node.text,
            tuple(n.text for n in hoisted),
            _stdin_from_pipeline(node),
            whole_command,
        )
        if key in judged:
            continue
        judged.add(key)
        # One budget per command. A shallow recursive scan in an unrelated
        # command (e.g. a plain `rg TODO`) must not drain the entries a later
        # command's glob needs to resolve, which would refuse a harmless
        # `cat docs/*.md` as an unresolved operand. Within a command the budget
        # stays shared so no operand can starve another.
        budget = _Budget()
        extra_arg_nodes = hoisted_operands(hoisted)
        node_words = _split_words(node)
        hoisted_words = _hoisted_words(hoisted)
        if node_words is None or hoisted_words is None:
            # Not `[]`: an unsplittable command would pass unchecked, and so
            # would any secret operand beside the word that defeated the split.
            return (node.text or b"").decode(errors="replace")
        raw_words = [*node_words, *hoisted_words]
        words = _unwrap(raw_words)
        name = Path(words[0]).name if words else ""
        if any(n.text in unjudged for n in [node, *hoisted]):
            # Braces can also hold the command's name: `{cat,.env}`, `env {-i,cat}`.
            head = raw_words[: len(raw_words) - len(words) + 1]
            if (
                name in _READERS
                or name in _SHELLS
                or any(set("{}") & set(w) for w in head)
            ):
                return (node.text or b"").decode(errors="replace")
        if not words:
            continue
        if name in _SHELLS:
            # `bash -c 'cat .env'`: the script is judged like the outer command.
            # Each nested script is shorter than its parent, so this ends.
            if script := _command_string(words[1:], wrapper=name):
                add_script(script)
            continue
        if name not in _READERS:
            continue
        grep: _Grep | None = None
        if name == "ag":
            grep = _parse_ag(
                words[1:],
                node=node,
                extra_args=extra_arg_nodes,  # type: ignore[arg-type]
            )
            if grep.debug or grep.unclear:
                # With debug, which ignore files it loads depends on the folder and on git's
                # settings: any of them can be a link to a secret file, and
                # core.excludesfile can name one.
                return (node.text or b"").decode(errors="replace")
        elif name in {"grep", "egrep", "fgrep", "rg"}:
            grep = _parse_grep(
                words[1:],
                ripgrep=name == "rg",
                node=node,
                extra_args=extra_arg_nodes,  # type: ignore[arg-type]
                workspace=workspace,
            )
        if grep and name == "fgrep":
            grep.flags += "F"
        extra_files = _expand_grep_patterns(grep) if grep else []
        files = list(grep.files) if grep else _reader_operands(words[1:])
        # rg and ag always descend into directory operands (and the cwd with none).
        # They skip hidden entries unless --hidden/-. / -uu is given (-u for ag),
        # so visible secret files such as `prod.env` are reached by an ordinary
        # search.
        recursive = bool(
            grep
            and not grep.lists_folders
            and (name in {"rg", "ag"} or set(grep.flags) & {"r", "R"})
        )
        # Only rg and ag fall back to the cwd with no path operand: with piped stdin
        # it searches the pipe instead. GNU grep -r still walks the cwd. Most
        # wrappers preserve stdin (`printf TOKEN | env rg TOKEN` still reads the
        # pipe), but xargs gives its child /dev/null, so `printf '' | xargs rg
        # TOKEN` searches the cwd and must still be checked.
        prefix = raw_words[: len(raw_words) - len(words)]
        inherits_pipe = (
            name in {"rg", "ag"}
            and not (grep and grep.ignores_pipe)
            and _stdin_from_pipeline(node)
            and bool(raw_words)
            and not any(Path(word).name == "xargs" for word in prefix)
        )
        implicit_root = recursive and not files and not inherits_pipe
        if implicit_root:
            files = ["."]
        if grep:
            # Pattern files are read too, but do not replace an implicit search root.
            files = [*files, *grep.pattern_files]
        # Split-off file fields have already undergone quote removal and parameter
        # expansion. Glob them directly: reparsing would expand literal $/quotes
        # from variable values a second time, unlike the shell.
        patterns: dict[str, list[str]] = {word: [word] for word in extra_files}
        argument_globs: dict[str, list[list[str]]] = {}
        for touching in [
            *_touching(node.children_by_field_name("argument")),
            *([child] for child in extra_arg_nodes),
        ]:
            raw = b"".join(child.text or b"" for child in touching).decode()
            # Quoted metacharacters are literal filenames too. Include them so
            # the lexical scanner's glob/substitution skip cannot hide a read.
            expanded_patterns = _glob_patterns(raw, include_literal=True)
            if expanded_patterns:
                try:
                    word = "".join(map(argument_word, touching))
                except (ValueError, IndexError):
                    continue
                patterns.setdefault(word, []).extend(expanded_patterns)
                argument_globs.setdefault(word, []).append(
                    [p for p in expanded_patterns if glob.has_magic(p)]
                )
        if grep:
            if _may_give_option(
                (p for g in argument_globs.values() for place in g for p in place),
                workspace,
            ):
                if grep.silver_searcher:
                    # The name can be `-D`: see grep.debug above.
                    return (node.text or b"").decode(errors="replace")
                # The program takes that name for an option. `-r` searches folders, `-v`
                # prints the other lines, and `-m` or `-e` takes the next word away: a
                # file, a filter or `-l`. `-R` also follows links to files. So take the
                # search that prints the most.
                recursive = True
                grep.dereference = True
                files.append(".")
                grep.pattern_file = True
                grep.filters, grep.exclude_dirs = [], []
                grep.flags = grep.flags.translate(str.maketrans("", "", "qlLc")) + "."
                implicit_root = False
            # The shell expands an unquoted glob before the program sees which word
            # is the pattern or an option's value. Of `ag -g p*` only the first match
            # takes that place, the others are files. The same word can also be a file
            # (`grep --exclude p* TODO p*`), so compare how often it stands in each.
            moved_to_files = False  # at least one word became a file
            # A word such as `$X` is none if X is empty, and several if it has spaces.
            roles_unclear = any(
                child.type != "raw_string" and set(b"$`{") & set(child.text or b"")
                for child in [
                    *node.children_by_field_name("argument"),
                    *extra_arg_nodes,
                ]
            )
            # The shell expands a glob in the folder the command runs in. After `cd sub`
            # that is not the one looked at here, so the matches there are unknown.
            folder_known = not prefix and whole_command
            roles_unclear |= not folder_known
            # Has its own budget: what it lists must not leave less for the files.
            widest_budget = _Budget()
            argument_counts = Counter({w: len(g) for w, g in argument_globs.items()})
            for word in argument_counts - Counter(files):
                # Count each place by itself: one match in two places moves nothing.
                # A repeated spelling is expanded once: `-e 'a*'` 4,000 times over.
                globs = list(map(list, dict.fromkeys(map(tuple, argument_globs[word]))))
                matches_by_place = [
                    [m for p in place for m in _expand(p, budget, workspace=workspace)]
                    for place in globs
                ]
                names = {m for place in matches_by_place for m in place}
                cut_short_glob = any(globs) and budget.expansion_truncated
                # Another version or setting of bash can find other names, and then
                # other words move. `**` can go down any number of folders.
                same_everywhere = names == {
                    m
                    for place in globs
                    for p in place
                    for m in _expand(p, widest_budget, workspace=workspace, widest=True)
                } and not any(
                    "**" in part or _dot_folders(part)
                    for place in globs
                    for p in place
                    for part in Path(p).parts
                )
                same_everywhere &= not widest_budget.expansion_truncated
                same_everywhere &= all(
                    _surely_matches(p, names, workspace) for g in globs for p in g
                )
                roles_unclear |= not same_everywhere
                # A match that is an option can take the next word as its value. A
                # glob without a match is dropped if the shell has nullglob set.
                roles_unclear |= cut_short_glob or any(
                    part.startswith("-") for m in names for part in Path(m).parts
                )
                roles_unclear |= any(
                    place and not found
                    for place, found in zip(globs, matches_by_place, strict=True)
                )
                if cut_short_glob or max(map(len, matches_by_place)) > 1:
                    # After an option's value the words move up: a match is the
                    # pattern, and what looked like the pattern is a file.
                    moved_to_files |= bool(grep.patterns)
                    files.extend([word, *grep.patterns])
                    grep.pattern_file = True
                if names and (word in grep.patterns or word.startswith("-")):
                    # The program searches for the name of the match, not for the
                    # glob: `grep -F API_K* .env` next to a file named API_KEY.
                    grep.pattern_file = True
                if cut_short_glob or names:
                    # `--exclude p*` excludes one name, not every name in p*: the
                    # only match, or one of several (none is relied on then). An
                    # include only gets narrower, and other filters don't change.
                    one_match = (
                        len(names) == 1 and same_everywhere and not cut_short_glob
                    )
                    only = names.pop() if one_match and folder_known else ""
                    value = only if "/" in word else os.path.basename(only)
                    grep.filters = [
                        (include, value if name == word and not include else name)
                        for include, name in grep.filters
                    ]
                    # An unknown name is left out: "" would match the name of ".".
                    # These names are kept without a slash at the end (`s*/`).
                    folder = word.rstrip("/")
                    value = only if "/" in folder else os.path.basename(only)
                    grep.exclude_dirs = [
                        value if name == folder else name
                        for name in grep.exclude_dirs
                        if name != folder or value
                    ]
            if implicit_root and moved_to_files and not roles_unclear:
                # The program searches the word that moved up, not the current
                # folder. Any other word can change that, so all were read first.
                files.remove(".")
        stdin_operands: set[str] = set()
        own_redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
        for raw in _stdin_redirect_raws([*own_redirects, *hoisted]):
            try:
                word = shlex.split(raw)[0]
            except (ValueError, IndexError):
                continue
            files.append(word)
            stdin_operands.add(word)
            expanded_patterns = _glob_patterns(raw, include_literal=True)
            if expanded_patterns:
                patterns.setdefault(word, []).extend(expanded_patterns)
        if grep and grep.silver_searcher:
            # --passthrough prints all of a file on stdin, also with -l or -c, but
            # only the matches of files that ag opens itself. -g prints all of a
            # file it is given; with -l or -c it doesn't, which is not evaluated.
            grep.passthru = grep.lists_folders or (
                grep.passthru and bool(stdin_operands) and not grep.files
            )
            if grep.passthru:
                grep.flags = grep.flags.translate(str.maketrans("", "", "lc"))
        # Deduplicate once, before the loops below: a repeated argv word adds its
        # patterns each time, and rescanning that list per occurrence is quadratic.
        # One raw word can also be both the grep pattern and a file operand, and
        # expanding it twice would burn the shared budget without adding candidates.
        patterns = {word: list(dict.fromkeys(raws)) for word, raws in patterns.items()}
        check_path = partial(
            _check_reader_path,
            grep=grep,
            recursive=recursive,
            reader_name=name,
            stdin_operands=stdin_operands,
            is_secret=is_secret,
            links_to_secret=links_to_secret,
        )
        # Resolve glob operands before literal ones. A literal directory operand
        # spends the shared budget in its shallow scan, and a glob that then had
        # nothing left to scan would look like an unresolved operand and refuse
        # an ordinary search (`rg TODO src docs/*.md`). Expanding the globs first
        # spends the budget where it is needed to decide reach.
        glob_operands: list[tuple[str, bool]] = []
        literal_operands: list[tuple[str, bool]] = []
        for operand in files:
            candidates = patterns.get(operand, [normalize(operand)])
            if operand in patterns and any(glob.has_magic(p) for p in candidates):
                glob_operands.append((operand, True))
            else:
                literal_operands.append(
                    (
                        operand,
                        any(
                            glob.has_magic(p) or os.path.isdir(anchor(p))
                            for p in candidates
                        ),
                    )
                )
        operands = glob_operands + literal_operands
        # Only globs and directories take a share. Count each occurrence once
        # (even repeated argv words) and reserve its share until it is processed.
        operands_left = sum(needs_share for _, needs_share in operands)
        # `.*` also stands for `.` and `..`, which hold the same tree as the names
        # it matched. In one budget, either side can leave the other unscanned, so
        # what is reached through them (key True) has a budget of its own.
        budgets = {False: budget, True: _Budget()}
        cut_short: dict[bool, list[tuple[str, bool, str, int]]] = {False: [], True: []}
        for operand, needs_share in operands:
            if operand in patterns:
                # Listings no longer spend the entry budget, so an operand's
                # matches can all be resolved before the entry budget is shared
                # between them.
                patterns_for_operand = patterns[operand]
                # Only a glob that cannot be resolved is evidence of reach.
                # Literal words land in `patterns` too (so quoting cannot hide
                # a read), but they need no expansion and must not inherit an
                # unrelated truncation flag from an earlier command.
                needs_expansion = any(
                    glob.has_magic(pattern) for pattern in patterns_for_operand
                )
                seen: set[str] = set()
                matches: list[str] = []
                for pattern in patterns_for_operand:
                    for path in _expand(pattern, budget, workspace=workspace):
                        if path not in seen:
                            seen.add(path)
                            matches.append(path)
                # Every directory match is its own share holder: the first
                # large match must not spend the whole entry budget and leave
                # later matches with only the one-entry floor. Plain files are
                # still checked directly, but do not reserve a scan share.
                # `operands_left` includes this operand's single share only
                # when it takes one; its matches replace that share, so the
                # other operands keep one each.
                scan_flags = [
                    recursive
                    and os.path.isdir(path)
                    and not (grep and _excludes_operand(grep, path, operand))
                    for path in matches
                ]
                matches_left = Counter(
                    _via_dot_folder(path)
                    for path, scans_path in zip(matches, scan_flags, strict=True)
                    if scans_path
                )
                for path, scans_path in zip(matches, scan_flags, strict=True):
                    via_dot = _via_dot_folder(path)
                    shares_left = (
                        operands_left
                        - (1 if needs_share else 0)
                        + matches_left[via_dot]
                    )
                    found = _check_with_share(
                        check_path,
                        path,
                        scanned=True,
                        operand=operand,
                        budget=budgets[via_dot],
                        operands_left=shares_left,
                        cut_short=cut_short[via_dot],
                    )
                    if scans_path:
                        matches_left[via_dot] -= 1
                    if found is not None:
                        return found
                # A glob cut short by the listing/name budget is not evidence
                # that the operand is harmless. The flag is monotonic and
                # checked after every glob operand, so a later glob that also
                # cannot be resolved is refused here too. Refuse rather than
                # conclude "no reach", but only when the search could print a
                # value: -l/-L/-q/-c cannot leak one, so a harmless search is
                # never refused.
                if (
                    needs_expansion
                    and _grep_may_print_values(grep)
                    and budget.expansion_truncated
                ):
                    return anchor(normalize(operand))
            else:
                found = _check_with_share(
                    check_path,
                    anchor(normalize(operand)),
                    scanned=False,
                    operand=operand,
                    budget=budget,
                    operands_left=operands_left,
                    cut_short=cut_short[False],
                )
                if found is not None:
                    return found
            operands_left -= needs_share
        # Shares later paths did not use go back to the scans they cut short.
        # A retry can free more budget for another cut-short scan, so keep
        # redistributing until every unfinished scan completes or no entries
        # are left to give.
        for via_dot, pool in budgets.items():
            scans = cut_short[via_dot]
            while scans and pool.remaining > 0:
                unfinished: list[tuple[str, bool, str, int]] = []
                for index, (path, scanned, operand, used) in enumerate(scans):
                    left = len(scans) - index
                    extra = max(1, pool.remaining // left)
                    retry = _Budget(
                        remaining=used + extra, listing_remaining=0, names_remaining=0
                    )
                    found = check_path(
                        path, scanned=scanned, operand=operand, budget=retry
                    )
                    if found is not None:
                        return found
                    pool.remaining -= max(0, extra - retry.remaining)
                    if retry.remaining <= 0:
                        unfinished.append((path, scanned, operand, used + extra))
                    if pool.remaining <= 0:
                        break
                scans = unfinished
    return None
