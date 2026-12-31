"""Shell command validation and safety checks.

Provides allowlist/denylist checking, shellcheck integration, and
quote/heredoc parsing helpers for safe command execution.
"""

import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from ..guards._secret_reach import AG_NUMBER
from ..guards._shell_heredoc import _BASH_BLANKS
from ..guards.denylist import (
    _HINT_EXPANDED_PATH as _HINT_EXPANDED_PATH,
)
from ..guards.denylist import (
    _HINT_NO_PROGRAM as _HINT_NO_PROGRAM,
)
from ..guards.denylist import (
    _HINT_SAVE_TO_FILE as _HINT_SAVE_TO_FILE,
)
from ..guards.denylist import (
    _HINT_UNKNOWN_OPTION as _HINT_UNKNOWN_OPTION,
)
from ..guards.denylist import (
    _HINT_UNPARSED as _HINT_UNPARSED,
)
from ..guards.denylist import (
    _INTERPRETER_ARGS as _INTERPRETER_ARGS,
)
from ..guards.denylist import (
    _INTERPRETER_PIPE_RE as _INTERPRETER_PIPE_RE,
)
from ..guards.denylist import (
    _OPERATOR_CHARS as _OPERATOR_CHARS,
)
from ..guards.denylist import (
    _PIPE_REASON as _PIPE_REASON,
)
from ..guards.denylist import (
    _interpreter_args as _interpreter_args,
)
from ..guards.denylist import (
    _interpreter_pipe_problem as _interpreter_pipe_problem,
)
from ..guards.denylist import (
    _InterpreterArgs as _InterpreterArgs,
)
from ..guards.denylist import (
    _is_plain_path as _is_plain_path,
)
from ..guards.denylist import (
    _script_path_problem as _script_path_problem,
)
from ..guards.denylist import (
    deny_groups as deny_groups,
)
from ..guards.denylist import (
    is_denylisted as is_denylisted,
)
from ..guards.secret_path import (
    _SECRET_HOME_DIRS,
    GPTME_LOGIN_DIRS,
    GPTME_LOGIN_FILES,
    _agent_credential_files,
)
from ..util.context import md_codeblock
from .shell_flags import (
    PERMITTED_FLAGS,
    _check_flag_token,
    _split_lines,
    flags_permitted,
)
from .shell_heredoc import (
    _ANSI_C,
    _COMMENT,
    _DOUBLE,
    _SINGLE,
    _UNQUOTED,
    _blank_heredoc_bodies,
    _blank_heredoc_headers,
    _find_heredoc_regions,
    _find_quotes,
    _has_multiple_heredoc_openers,
    _is_in_quoted_region,
    _shell_context,
    _skip_line_continuations,
)

if TYPE_CHECKING:
    from .base import ToolUse

logger = logging.getLogger(__name__)

# Sensitive path prefixes — commands reading these should require confirmation
# even when the command itself is in the allowlist (e.g. `cat /etc/shadow`).
# Note: home-relative paths (~/.ssh etc.) are covered by _credential_locations() below.
_SENSITIVE_PATH_PREFIXES = (
    "/etc/",
    "/root/",
    "/proc/",
    "/sys/",
    "/boot/",
)


def _credential_locations() -> list[str]:
    """Credential files and directories, from the secret-path guard.

    Listing gptme's config folder itself is fine here: only the logins in it are
    secret.
    """
    known = (*_SECRET_HOME_DIRS, *_agent_credential_files())
    folders = {location for location in known if location.endswith("/gptme")}
    # The folder may link to one with another name.
    folders |= {os.path.realpath(os.path.expanduser(folder)) for folder in folders}
    locations: list[str] = []
    for location in known:
        if location in folders:
            names = (*GPTME_LOGIN_FILES, *GPTME_LOGIN_DIRS)
            locations.extend(f"{location}/{name}" for name in names)
        else:
            locations.append(location)
    return locations


# Without the folder name: ``~/.config/gptme`` may link to a folder called something else.
_LOGIN_FILE_ENDINGS = tuple(f"/{name}" for name in GPTME_LOGIN_FILES)


# Commands that are safe to auto-approve without user confirmation
allowlist_commands = [
    "ls",
    "stat",
    "cd",
    "cat",
    "pwd",
    "echo",
    "head",
    "find",
    "rg",
    "ag",
    "tail",
    "grep",
    "wc",
    "sort",
    "uniq",
    "cut",
    "file",
    "which",
    "type",
    "tree",
    "du",
    "df",
]

# Regex to extract command names from pipeline components
cmd_regex = re.compile(r"(?:^|[|&;]|\|\||&&|\n)\s*([^\s|&;]+)")

# Transparent command wrappers: prefixes that run the command that follows
# without changing what it can read or write. They are stripped from each
# pipeline segment before the allowlist looks at the command name, so
# ``timeout 60 grep foo`` is judged as ``grep foo``. Only the listed option
# shapes are recognised; any other option makes the prefix opaque and the
# command falls through to confirmation. Deliberately absent: ``sudo``
# (privilege), ``exec`` (replaces the persistent shell), ``xargs``/``watch``
# (own execution semantics), and every ``NAME=value`` form, bare or via
# ``env``: variables change what the command *is* (``PATH=. ls`` runs
# ``./ls``) or what it does (``RIPGREP_CONFIG_PATH`` can inject ``--pre``,
# ``LD_PRELOAD``), and the set of such names is open-ended.
_DURATION = r"\d+(?:\.\d+)?[smhd]?"
_SIGNAL = r"(?:SIG)?[A-Z]+\d*|\d+"
_BUFFER_MODE = r"(?:L|0|\d+[KMG]?)"
_WRAPPER = rf"""
    time(?:[ \t]+-p)?
  | timeout
      (?:[ \t]+(?:
          -s[ \t]+(?:{_SIGNAL}) | --signal(?:=|[ \t]+)(?:{_SIGNAL})
        | -k[ \t]+{_DURATION} | --kill-after(?:=|[ \t]+){_DURATION}
        | --foreground | --preserve-status | -v | --verbose
      ))*
      [ \t]+{_DURATION}
  | nohup
  | nice(?:[ \t]+(?:-n[ \t]*-?\d+|--adjustment=-?\d+|-\d+))?
  | stdbuf(?:[ \t]+(?:-[ioe][ \t]*{_BUFFER_MODE}|--(?:input|output|error)={_BUFFER_MODE}))+
  | env(?:[ \t]+(?:-i|--ignore-environment|-u[ \t]+\w+|--unset=\w+))*(?![ \t]+\w+=)
  | command(?:[ \t]+-p)?
  | builtin
"""
_WRAPPER_PREFIX_RE = re.compile(
    rf"(?P<lead>(?:^|[|&;\n])[ \t]*)(?:(?:{_WRAPPER})[ \t]+)+(?=\S)",
    re.VERBOSE | re.MULTILINE,
)


def strip_transparent_wrappers(cmd: str) -> str:
    """Remove transparent wrapper prefixes from every pipeline segment.

    ``time ls | timeout 5 grep x`` becomes ``ls | grep x``. A wrapper with
    nothing after it (``env``, ``time``) is left in place: it is a command in
    its own right and must be judged as one.
    """
    return _WRAPPER_PREFIX_RE.sub(lambda m: m.group("lead"), cmd)


def _has_file_redirection(cmd: str) -> bool:
    """Check if command contains file output redirection (> or >>).

    Returns True if the command contains > or >> outside of quoted strings.
    Ignores heredoc operators (<< and <<-).
    """
    quoted_regions = _find_quotes(cmd)
    heredoc_regions = _find_heredoc_regions(cmd)

    # Look for > or >> that are not in quotes or heredoc data.
    i = 0
    while i < len(cmd):
        # Skip if we're in a quoted or heredoc region.
        if _is_in_quoted_region(i, quoted_regions) or _is_in_quoted_region(
            i, heredoc_regions
        ):
            i += 1
            continue

        # Check for >>
        if i < len(cmd) - 1 and cmd[i : i + 2] == ">>":
            return True

        # Any remaining unquoted ``>`` writes to a file, including the ``<>``
        # read-write operator.
        if cmd[i] == ">":
            return True

        i += 1

    return False


def _attached_option_value(name: str, token: str) -> str | None:
    """Return the value an option carries in the same word, if any.

    ``grep --file=/etc/shadow`` and ``grep -f/etc/shadow`` make the program
    read the path exactly as ``grep -f /etc/shadow`` does, but the path is not
    a token of its own, so a whole-token scan never sees it.
    """
    if not token.startswith("-"):
        return None
    if token.startswith("--"):
        _name, sep, value = token.partition("=")
        return value if sep and value else None
    spec = PERMITTED_FLAGS.get(name)
    if spec is None or not spec.bundling or spec.any_flag:
        return None
    for index, char in enumerate(token[1:], 1):
        if char in spec.short:
            continue
        if char in spec.short_value:
            value = token[index + 1 :]
            # A slash used as a delimiter is not a root-directory read.
            if value == "/" and (name, char) in (("cut", "d"), ("sort", "t")):
                return None
            return value or None
        break
    return None


def _split_search_args(
    name: str, args: list[str]
) -> tuple[list[str], set[int], set[int]]:
    """Split a command's arguments into path operands and search-pattern slots.

    Reuse the permitted-flag grammar rather than guessing that every non-dash
    token is a path. Unknown flags are rejected by flags_permitted() later.
    The second result holds the *indices into* ``args`` of the words grep/rg/ag
    match as a regex: the first operand, or the separate value of
    ``-e``/``--regexp``. They are positions, not spellings, so a file operand
    that repeats the pattern's text is not mistaken for it.
    The third result marks grep's filename-filter arguments, which select
    basenames rather than reading a file themselves.
    """
    spec = PERMITTED_FLAGS[name]
    operands: list[str] = []
    operand_indices: list[int] = []
    patterns: set[int] = set()
    filename_filters: set[int] = set()
    pattern_option = False
    end_options = False
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if token == "--" and not end_options:
            end_options = True
            continue
        if not end_options and token.startswith("-") and token != "-":
            if name == "find" and token not in (
                "-H",
                "-L",
                "-P",
                "-O0",
                "-O1",
                "-O2",
                "-O3",
                "-D",
            ):
                break  # Everything after the starting paths is an expression.
            option = token.partition("=")[0]
            is_regexp = False
            if name in ("grep", "rg", "ag"):
                if option in (
                    "--regexp",
                    "--file",
                    "--files",
                ):
                    pattern_option = True
                    is_regexp = option == "--regexp"
                elif not token.startswith("--"):
                    for char in token[1:]:
                        if char in spec.short_value:
                            # ag -g replaces the search pattern: all operands are paths.
                            pattern_option |= char in ("g" if name == "ag" else "ef")
                            is_regexp = char == "e"
                            break
            _permitted, consumes_next = _check_flag_token(token, spec)
            if name == "grep" and option in (
                "--include",
                "--exclude",
                "--exclude-dir",
            ):
                if "=" in token:
                    filename_filters.add(index - 1)
                elif consumes_next and index < len(args):
                    filename_filters.add(index)
            if name == "ag" and consumes_next:
                # -A/-B/-C give a nonnumeric next word back as the regex.
                if not token.startswith("--"):
                    value_flag = next(
                        (char for char in token[1:] if char in spec.short_value), ""
                    )
                    if value_flag in ("A", "B", "C"):
                        consumes_next = index < len(args) and bool(
                            AG_NUMBER.fullmatch(args[index])
                        )
            if is_regexp and consumes_next and index < len(args):
                patterns.add(index)
            if consumes_next:
                index += 1
            continue
        if name == "find" and token in ("(", "!", ")"):
            break
        operands.append(token)
        operand_indices.append(index - 1)
    if name in ("grep", "rg", "ag") and not pattern_option and operands:
        operands.pop(0)
        patterns.add(operand_indices[0])
    return operands, patterns, filename_filters


def _recursive_roots(name: str, args: list[str]) -> list[str]:
    """Directory operands, excluding option values and the search pattern."""
    return _split_search_args(name, args)[0] or ["."]


# Allowlisted readers that walk a directory tree. Pointing one at a directory
# that *contains* a credential location reads (or lists) that location without
# the argument ever naming it, e.g. ``grep -r AWS_SECRET ~``.
_ALWAYS_RECURSIVE = frozenset({"find", "rg", "ag", "du", "tree"})


def _is_recursive_reader(name: str, args: list[str]) -> bool:
    """Whether this allowlisted command recurses into its directory operands.

    GNU tools accept unambiguous abbreviations of long options and of the
    ``grep --directories`` action, so prefixes count as the full spelling.
    """
    if name in _ALWAYS_RECURSIVE:
        return True
    if name not in ("grep", "ls"):
        return False
    # (full spelling, shortest prefix that selects it)
    long_flags = [("--recursive", "--rec")]
    if name == "grep":
        long_flags.append(("--dereference-recursive", "--der"))
    letters = "rR" if name == "grep" else "R"
    for i, arg in enumerate(args):
        if arg == "--":
            break
        following = args[i + 1] if i + 1 < len(args) else ""
        action = ""
        if arg.startswith("--"):
            option, sep, value = arg.partition("=")
            if any(
                full.startswith(option) and option.startswith(short)
                for full, short in long_flags
            ):
                return True
            if (
                name == "grep"
                and option.startswith("--di")
                and "--directories".startswith(option)
            ):
                action = value if sep else following
        elif arg.startswith("-"):
            for offset, char in enumerate(arg[1:], 1):
                if char in letters:
                    return True
                if char in PERMITTED_FLAGS[name].short_value:
                    # Everything after a value-taking option is its value,
                    # not more flags (``-dread``, ``-eR``).
                    if name == "grep" and char == "d":
                        action = arg[offset + 1 :] or following
                    break
        if action and "recurse".startswith(action):
            return True
    return False


def _sensitive_locations() -> list[str]:
    """Absolute spellings of every sensitive location, for containment checks."""
    home = os.path.expanduser("~")
    return [
        *(
            home + entry[1:] if entry.startswith("~") else entry
            for entry in _credential_locations()
        ),
        *(prefix.rstrip("/") for prefix in _SENSITIVE_PATH_PREFIXES),
    ]


def _contains_sensitive_location(token: str, cwd: Path | None) -> bool:
    """Whether a directory operand is, or is an ancestor of, a sensitive location.

    Used for recursive readers only: ``grep -r x ~`` reads ``~/.ssh`` although
    no argument names it. Spellings whose target cannot be known statically
    (``~user``, ``$VAR``) count as containing one.
    """
    home = os.path.expanduser("~")
    path: str | None = None
    if token == "~" or token.startswith("~/"):
        path = home + token[1:]
    elif token.startswith("~"):
        return True
    else:
        for var in ("${HOME}", "$HOME"):
            if token == var or token.startswith(var + "/"):
                path = home + token[len(var) :]
                break
        else:
            if re.match(r"^\$\{?[A-Za-z_]", token):
                return True
            if token.startswith("/"):
                path = token
            elif cwd is not None:
                # Lexical and resolved spellings, as in _token_is_sensitive().
                bases = {Path(os.path.normpath(cwd.absolute())), cwd.resolve()}
                return any(
                    _contains_sensitive_location(str(base / token), None)
                    for base in bases
                )
    if path is None:
        return False
    path = os.path.normpath(re.sub(r"^/+", "/", path))
    if path == "/":
        return True
    # Resolve the operand itself, not just its cwd: home-link may point at ~.
    paths = {path, os.path.realpath(path)}
    locations = {
        spelling
        for location in _sensitive_locations()
        for spelling in (location, os.path.realpath(location))
    }
    return any(
        location == root or location.startswith(root.rstrip("/") + "/")
        for root in paths
        for location in locations
    )


def _cd_destinations(
    args: list[str], cwds: list[Path | None]
) -> list[Path | None] | None:
    """Directories a ``cd`` with these arguments can move the shell to.

    Returns None when the destination cannot be determined statically
    (``cd -``, ``cd $VAR``, ``cd ~user``, globs, or a plain folder name when
    ``CDPATH`` may send it elsewhere).
    """
    operands = list(args)
    while operands and re.fullmatch(r"-[LPe@]+", operands[0]):
        operands.pop(0)
    if operands and operands[0] == "--":
        operands.pop(0)
    home = os.path.expanduser("~")
    if not operands:
        return [Path(home)]
    target = operands[0]
    if target == "-" or any(char in target for char in "*?[{`" + _UNKNOWN_VALUE):
        return None
    if target == "~" or target.startswith("~/"):
        target = home + target[1:]
    elif target.startswith("~"):
        return None
    else:
        for var in ("${HOME}", "$HOME"):
            if target == var or target.startswith(var + "/"):
                target = home + target[len(var) :]
                break
    if "$" in target:
        return None
    if target.startswith("/"):
        return [Path(os.path.normpath(re.sub(r"^/+", "/", target)))]
    # Only ./ and ../ spellings bypass CDPATH. ShellSession clears one that an earlier
    # command set, but leaves alone the one gptme was started with.
    if "CDPATH" in os.environ and not target.startswith(("./", "../")):
        return None
    destinations: list[Path | None] = []
    for cwd in cwds:
        if cwd is None:
            destinations.append(None)
        else:
            destinations.extend(
                Path(os.path.normpath(base / target))
                for base in (cwd.absolute(), cwd.resolve())
            )
    return destinations


def _input_redirections(cmd: str) -> tuple[str, list[str]]:
    """Separate input-redirection targets from the program's argument words.

    Work on the quoted source so a literal ``'<'`` remains an argument. Keep
    targets separately for sensitive-path checks, including redirects before
    the command name or between an option and its value.
    """
    regions = _find_quotes(cmd)
    targets: list[str] = []
    chars = list(cmd)
    # Shell words can concatenate quoted, escaped and unquoted fragments.
    word = re.compile(r"""(?:[^\s<>;&|()'"\\]|\\.|'[^']*'|"(?:\\.|[^"\\])*")+""")
    index = 0
    while index < len(cmd):
        if cmd[index] == "\\" and not _is_in_quoted_region(index, regions):
            index += 2
            continue
        if cmd[index] != "<" or _is_in_quoted_region(index, regions):
            index += 1
            continue
        start = index
        # An immediately adjacent, unquoted number is a file descriptor, not
        # an operand (``0<file``); a spaced number remains a real argument.
        while start > 0 and cmd[start - 1].isdigit():
            start -= 1
        if start > 0 and not cmd[start - 1].isspace():
            start = index
        index += 1
        while index < len(cmd) and cmd[index] == "<":
            index += 1
        while index < len(cmd) and cmd[index].isspace():
            index += 1
        match = word.match(cmd, index)
        if match is None:
            # Invalid/unsupported syntax must not hide an implicit cwd read.
            chars[start:index] = " " * (index - start)
            continue
        index = match.end()
        targets.extend(shlex.split(match.group()))
        chars[start:index] = " " * (index - start)
    return "".join(chars), targets


def _quoted_words(piece: str, count: int) -> list[bool]:
    """Per word of ``piece``: whether it is a single fully quoted string.

    Lex again without unquoting so the quote characters stay visible. A word
    like ``'TODO.*'`` is passed to the program verbatim; ``.e*`` or ``.e'*'v``
    are expanded or only partly protected, so they count as unquoted. If the
    two lexings disagree on the word count, nothing counts as quoted.
    """
    lexer = shlex.shlex(piece, posix=False, punctuation_chars="><")
    lexer.whitespace_split = True
    lexer.commenters = ""
    raw = list(lexer)
    if len(raw) != count:
        return [False] * count
    return [
        len(word) >= 2
        and word[0] in "'\""
        and word[-1] == word[0]
        and word.count(word[0]) == 2
        for word in raw
    ]


def _tilde_expanded_words(piece: str, tokens: list[str]) -> list[bool]:
    """Per word of ``piece``: whether the shell reads its leading ``~`` as a home.

    Only in a piece with no quote or escape at all, where splitting on blanks is
    all the lexing there is, so no word can be shifted against its token. A second
    lexing is no proof: two lexings can agree on count and on words while the
    quotes pair differently. Anything else stays a possible name, so a ``~`` there
    is looked up in the folder. The prefix up to the first ``/`` must also be
    free of ``$`` and backticks.
    """
    if any(char in piece for char in "'\"\\"):
        return [False] * len(tokens)
    return [re.match(r"~[^/$`]*(?:/|$)", token) is not None for token in tokens]


def _command_segments(
    cmd: str,
) -> list[tuple[list[str], list[str], list[bool], list[bool]]]:
    """Split a command into simple-command token lists.

    Lines are split first (``shlex`` treats a newline as plain whitespace, so
    ``cd ~`` and ``cat .ssh/id_rsa`` on two lines would otherwise merge), then
    each line on list and pipeline operators. Input redirection targets are
    returned separately: they are reads, but not program arguments. The third
    element flags each token that was one fully quoted word: the shell does not
    glob-expand it, so it reaches the program as written. The fourth flags each
    token whose leading ``~`` the shell turns into a home folder.
    """
    segments: list[tuple[list[str], list[str], list[bool], list[bool]]] = []
    for line in _split_lines(strip_transparent_wrappers(cmd)):
        # Split before unquoting. shlex loses the distinction between a shell
        # operator and quoted/escaped data such as the filename '()'.
        regions = _find_quotes(line)
        start = 0
        index = 0
        pieces: list[str] = []
        while index < len(line):
            if line[index] == "\\" and not _is_in_quoted_region(index, regions):
                index += 2
                continue
            if line[index] in ";&|()" and not _is_in_quoted_region(index, regions):
                pieces.append(line[start:index])
                start = index + 1
            index += 1
        pieces.append(line[start:])
        for piece in pieces:
            try:
                piece, targets = _input_redirections(piece)
                lexer = shlex.shlex(piece, posix=True, punctuation_chars="><")
                lexer.whitespace_split = True
                lexer.commenters = ""
                tokens = list(lexer)
            except ValueError:
                tokens = piece.split()
                targets = []
                quoted = [False] * len(tokens)
                homes = [False] * len(tokens)
            else:
                try:
                    quoted = _quoted_words(piece, len(tokens))
                    homes = _tilde_expanded_words(piece, tokens)
                except ValueError:  # e.g. ``"\""``: only POSIX lexing accepts it
                    quoted = [False] * len(tokens)
                    homes = [False] * len(tokens)
            if tokens or targets:
                segments.append((tokens, targets, quoted, homes))
    return segments


# Commands that only report names or metadata: they never print file contents,
# so the name/glob rule would turn ``ls .env``, ``stat .env`` or
# ``echo "edit your .env"`` into needless prompts (maintainer review,
# 2026-12-23). Path traversal and sensitive-directory checks still apply.
_NAME_ONLY_COMMANDS = frozenset(
    {"echo", "ls", "stat", "du", "tree", "which", "type", "cd"}
)
# Options that make ``tree`` or ``du`` read a file and print its lines, as entries
# or in error messages. The exemption above does not hold when one is present.
_CONTENT_PRINTING_OPTIONS = frozenset(
    {
        "--fromfile",
        "--fromtabfile",
        "--infofile",
        "--hintro",
        "--houtro",
        "--files0-from",
    }
)


def _only_reports_names(name: str, args: list[str]) -> bool:
    return name in _NAME_ONLY_COMMANDS and not (
        name in ("tree", "du")
        and any(arg.partition("=")[0] in _CONTENT_PRINTING_OPTIONS for arg in args)
    )


def _token_is_sensitive(
    token: str,
    cwd: Path | None,
    *,
    is_pattern: bool = False,
    skip_name_rule: bool = False,
    quoted: bool = True,
) -> bool:
    """Whether one argument names a sensitive path, read from ``cwd``.

    ``is_pattern`` marks a grep/rg/ag search pattern: ``TODO.*`` is a regex
    there, not a glob that could expand to ``TODO.env``. ``skip_name_rule``
    does the same for a metadata-only command whose arguments are never
    printed as file contents. ``quoted`` is whether the shell leaves a leading
    ``~`` alone; it is true when that is not known.
    """
    if token and all(char in ";&|><()" for char in token):
        return False
    if token.startswith("~") and not is_pattern:
        prefix = token.split("/", 1)[0]
        # ``~+``, ``~-`` and ``~1`` are folders of the shell that nobody has looked at.
        if re.fullmatch(r"~[+-]?\d+|~[+-]", prefix):
            return True
        # Quoted, or without such a user, it is a name like any other, and may be a
        # link to anywhere. An unquoted ``~`` is the home folder, never that name.
        # ``~?`` or ``~*`` is no home to the shell either, and globs the folder.
        if any(char in prefix for char in "*?[{"):
            return True
        if (quoted or prefix != "~") and os.path.lexists(
            (cwd if cwd is not None else Path()) / prefix
        ):
            return True
        # Another user's home is ``/`` for some system accounts. If this spelling is
        # harmless, the checks below still look for ``~name/.ssh``.
        if prefix != "~":
            expanded = os.path.expanduser(token)
            if expanded != token and _token_is_sensitive(
                expanded, cwd, skip_name_rule=skip_name_rule
            ):
                return True
    # Bare root directory — e.g. `find /` or `ls /`
    if token == "/":
        return True
    # Secret file names wherever they live: ``cat .env``, ``head prod.env.local``,
    # ``cat deploy/server.pem``. Same rule guardrails blocks on, so the two
    # lists cannot drift apart again (guardrails had .env, this list did not).
    from ..guards.secret_path import (  # local: avoids a cycle
        _glob_may_name_secret,
        _is_secret_basename,
    )

    last_component = token.rstrip("/").rsplit("/", 1)[-1]
    # A search pattern is text for grep to match (``'\.env'``, ``'api.key'``),
    # not a file it reads, so neither the name nor the glob rule applies.
    if not (is_pattern or skip_name_rule) and (
        _is_secret_basename(last_component) or _glob_may_name_secret(last_component)
    ):
        return True
    # Path traversal that could escape to a sensitive directory.
    # Catches both absolute traversal (e.g. /home/user/../../../etc/passwd)
    # and relative traversal (e.g. ../../etc/passwd) — bash resolves the
    # latter relative to the current working directory, which we cannot
    # predict at validation time, so any `..` in a path is treated as
    # potentially sensitive and requires explicit confirmation.
    if ".." in token:
        return True
    # Shell pathname and brace expansion happen after validation. Literal
    # tokens such as /e??/shadow or /{etc/shadow,tmp/file} can therefore
    # become /etc/shadow at execution time. Require confirmation whenever
    # a path-like argument contains expansion metacharacters; ordinary
    # search patterns such as ``*.py`` remain eligible for auto-approval
    # because they contain no path separator.
    if "/" in token and any(char in token for char in "*?[{"):
        return True
    # Relative path arguments are interpreted from the persistent shell's
    # effective cwd. Check both the lexical path (what bash uses after a
    # ``cd`` through a symlink such as ``~/.config``) and the resolved one, so
    # a confirmed ``cd ~/.ssh`` cannot make a later ``cat id_rsa``
    # auto-approved, and neither can ``cd ~/.config/gptme && cat config.toml``.
    if cwd is not None and token and not token.startswith(("/", "~", "$")):
        bases = {Path(os.path.normpath(cwd.absolute())), cwd.resolve()}
        for base in bases:
            joined = str(base / token)
            if any(char in token for char in "*?[{"):
                # A slash-free glob expands inside ``base``: ``cat *`` from
                # ``~/.ssh``, or ``cat conf*`` from ``~/.config/gptme``.
                if _token_is_sensitive(base.as_posix(), None) or (
                    _contains_sensitive_location(base.as_posix(), None)
                ):
                    return True
            elif _token_is_sensitive(
                joined, None, is_pattern=is_pattern, skip_name_rule=skip_name_rule
            ):
                return True
        return False
    # Sensitive directory prefixes (absolute paths). Collapse repeated
    # leading slashes before normalizing no-op dot segments: POSIX permits
    # normpath() to preserve exactly two leading slashes even though the
    # shell resolves //etc and /./etc to /etc on our supported platforms.
    abs_token = (
        os.path.normpath(re.sub(r"^/+", "/", token)) if token.startswith("/") else token
    )
    home = os.path.expanduser("~")

    # Sensitive home-relative credential directories.
    # Normalize $HOME/... and ${HOME}/... to ~/... before matching so that
    # shell-variable spellings (cat "$HOME/.ssh/id_rsa") are caught too.
    # Use a boundary check (exact match or followed by "/") to avoid
    # false-positives on sibling paths like ~/.sshrc or ~/.npmrc-public.
    normalized = abs_token
    if token.casefold() == home.casefold() or token.casefold().startswith(
        home.casefold() + "/"
    ):
        normalized = "~" + token[len(home) :]
    else:
        for sub in ("${HOME}/", "$HOME/"):
            if token.startswith(sub):
                normalized = "~/" + token[len(sub) :]
                break
    # ~username/... spellings (e.g. ~root/.ssh/id_rsa) name another user's
    # home dir; strip the username component and treat the rest as ~/...
    # so the sensitive-dir boundary check below fires for those too.
    if re.match(r"^~[^/]+/", normalized) and not normalized.startswith("~/"):
        normalized = "~/" + re.sub(r"^~[^/]+/", "", normalized)
    # Relative path arguments are interpreted from the persistent shell's
    # effective cwd. Resolve lexical components here so a confirmed
    # ``cd ~/.ssh`` cannot make a later ``cat id_rsa`` auto-approved.
    if cwd is not None and not normalized.startswith(("/", "~")):
        normalized = str(cwd.resolve() / normalized)
        if normalized == home or normalized.startswith(home + "/"):
            normalized = "~" + normalized[len(home) :]

    # Collapse redundant separators so that $HOME//.ssh/id_rsa (→ ~//.ssh/id_rsa)
    # still matches the ~/ prefix boundary after double-slash removal.
    while "//" in normalized:
        normalized = normalized.replace("//", "/")
    # Remove no-op ./ segments (e.g. ~/./.ssh/id_rsa → ~/.ssh/id_rsa) that
    # bash resolves at runtime but which bypass literal prefix matching.
    while "/./" in normalized:
        normalized = normalized.replace("/./", "/")
    # Resolve parent-directory (..) segments within the home-relative path
    # (e.g. ~/tmp/../.ssh/id_rsa → ~/.ssh/id_rsa).  Tokens with ".." are
    # already caught by the path-traversal check above; this normpath pass
    # ensures the prefix check below is also correct as belt-and-suspenders.
    if ".." in normalized:
        normalized = os.path.normpath(normalized)
    # Normalize home variables before resolving paths, then check both system
    # and credential locations. Resolve the protected locations too: ~/.ssh
    # may link outside home, and macOS /etc links to /private/etc. Retain the
    # literal spellings for case variants and paths that do not exist yet.
    locations = {
        spelling.rstrip("/").casefold()
        for location in (*_SENSITIVE_PATH_PREFIXES, *_credential_locations())
        for spelling in (location, _resolve_symlinks(location, home))
    }
    # Keep the lexical absolute spelling too, including expansion of ~/$HOME:
    # a home symlink can otherwise erase a protected ancestor such as /root.
    # Resolve the original spelling independently: case-folded home matching
    # must not redirect resolution to a different path on case-sensitive hosts.
    absolute = home + normalized[1:] if normalized.startswith("~") else normalized
    for candidate in (
        abs_token,
        normalized,
        absolute,
        _resolve_symlinks(abs_token, home),
        _resolve_symlinks(normalized, home),
    ):
        folded = candidate.casefold()
        if any(
            folded == location
            or folded.startswith(location + "/")
            # gptme's own backups: config.toml.orig, config.toml.<time>.bak
            or (
                location.endswith(_LOGIN_FILE_ENDINGS)
                and folded.startswith(location + ".")
            )
            for location in locations
        ):
            return True
    return False


# Stands in a word for a parameter that only the shell can fill in.
_UNKNOWN_VALUE = "\ue000"

_PARAMETER_RE = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)|\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}"
    r"|[0-9@*#?$!-]"
)

# Each ``cd`` can double the folders that a command may run in.
_MAX_FOLDERS = 16

# Allowlisted commands that never open a file their arguments name.
_ARGUMENTS_ARE_TEXT = frozenset({"echo", "pwd", "type", "which"})


def _mark_parameters(cmd: str) -> str:
    """Replace each parameter that bash will expand by ``_UNKNOWN_VALUE``.

    Bash fills parameters in after validation, so nobody has seen yet what a word
    with one in it says. ``/etc$UNSET/shadow`` and ``/home/$USER/.ssh/id_rsa``
    look harmless as text, and ``echo etc/shadow; cat /$_`` plants the path
    itself. ``$HOME`` at the start of a word stays as written: the path checks
    know that spelling.
    """
    # Bash joins continued lines first: ``$HOME\\<newline>X`` is ``$HOMEX``.
    ctx = _shell_context(cmd)
    joined: list[str] = []
    i = 0
    while i < len(cmd):
        step = 2 if cmd[i] == "\\" and ctx[i] not in (_SINGLE, _COMMENT) else 1
        if cmd[i : i + step] != "\\\n":
            joined.append(cmd[i : i + step])
        i += step
    cmd = "".join(joined)

    ctx = _shell_context(cmd)
    out: list[str] = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "\\" and ctx[i] not in (_SINGLE, _COMMENT):
            out.append(cmd[i : i + 2])
            i += 2
            continue
        match = (
            _PARAMETER_RE.match(cmd, i + 1)
            if cmd[i] == "$" and ctx[i] in (_UNQUOTED, _DOUBLE)
            else None
        )
        if match is None:
            out.append(cmd[i])
            i += 1
            continue
        start = i
        while start and cmd[start - 1] in "\"'":
            start -= 1
        starts_word = not start or cmd[start - 1].isspace() or cmd[start - 1] in "=<"
        name = match["name"] or match["braced"]
        if name == "HOME" and starts_word:
            out.append(cmd[i : match.end()])
        else:
            out.append(_UNKNOWN_VALUE)
        i = match.end()
    return "".join(out)


def _star_may_reach_secret(cwd: Path | None) -> bool:
    """Whether a bare ``*`` in ``cwd`` matches a secret file or a link to one.

    A file named like an option (``-r``) counts too: the shell passes it on as one.
    """
    from ..guards.secret_path import (  # local: avoids a cycle
        _credential_files_scoped,
        _is_secret_target,
    )

    @_credential_files_scoped
    def scan() -> bool:
        base = os.path.abspath(cwd or ".")
        return any(
            name.startswith("-") or _is_secret_target(os.path.join(base, name), base)
            for name in os.listdir(base)
            if not name.startswith(".")
        )

    try:
        return scan()
    except OSError:
        return True


def _has_sensitive_args(cmd: str, cwd: Path | None = None) -> bool:
    """Check whether any argument in the command targets a sensitive system path.

    Heredoc delimiters and bodies are shell syntax and stdin data rather than
    filesystem arguments, so blank them before tokenizing.

    P1 fix: `is_allowlisted()` previously checked command NAMES only, so
    ``cat /etc/shadow`` was auto-approved because ``cat`` is allowlisted.
    This helper rejects the command when any argument matches a sensitive
    path prefix, is the bare root directory ``/``, or contains shell glob
    metacharacters that could expand to a sensitive path after validation.

    Also covers P4: ``find /`` traverses the entire filesystem; the ``/``
    argument is caught here.

    Three spellings used to hide the path from the literal-token check:

    - a value attached to an option (``grep --file=/etc/shadow``,
      ``grep -f/etc/shadow``) is scanned as an argument of its own;
    - a ``cd`` earlier in the same command moves the directory that later
      relative arguments are read from (``cd ~ && cat .ssh/id_rsa``), so
      relative arguments are resolved from every directory the command can
      be in, and a ``cd`` whose destination is unknown requires confirmation;
    - a recursive reader (``grep -r``, ``rg``, ``find``, ``ls -R``, ``du``)
      pointed at a directory that *contains* a credential location
      (``grep -r AWS_SECRET ~``) requires confirmation. With no directory
      operand it reads the current directory, which is checked the same way.

    A word that the shell still has to fill in (``/etc$UNSET/shadow``, ``$FILE``)
    may name any path or add an option, so it requires confirmation too, see
    :func:`_mark_parameters`.

    Returns True if a sensitive argument is found (approval should be denied).
    """
    # Blank heredoc bodies (stdin data) *and* headers (the << / <<- opener and
    # its delimiter word). Both are shell syntax, not filesystem arguments.
    # Critically, header blanking is spacing-aware: ``<<-`` (attached) treats
    # the following word as the delimiter and blanks it, while ``<< -`` (spaced)
    # is a delimiter literally named ``-`` whose next token is a real argument.
    # The old token loop could not distinguish these (shlex collapses the
    # whitespace), so ``cat << - /etc/shadow`` auto-approved a genuine read;
    # regex-based blanking keeps the real path visible, so it is scanned.
    cmd_blanked = _blank_heredoc_headers(_blank_heredoc_bodies(cmd))
    segments = _command_segments(_mark_parameters(cmd_blanked))

    # Every directory the shell can be in when a given segment runs. A ``cd``
    # adds its destination rather than replacing the start directory: a
    # subshell, pipeline or failed ``cd`` leaves the old directory in effect,
    # so checking all of them never under-approximates.
    cwds: list[Path | None] = [cwd]
    star_reaches_secret: bool | None = None  # listed at most once per command
    for index, (segment, targets, quoted, homes) in enumerate(segments):
        if any(
            _UNKNOWN_VALUE in target or _token_is_sensitive(target, base)
            for target in targets
            for base in cwds
        ):
            return True
        if not segment:
            continue
        name, args = segment[0], segment[1:]
        candidates: list[tuple[str, bool, bool]] = []
        patterns: set[int] = set()
        filename_filters: set[int] = set()
        if name in ("grep", "rg", "ag"):
            _, patterns, filename_filters = _split_search_args(name, args)
        for arg_index, token in enumerate(args):
            # Attached filters remain option words even if the shell globs
            # them; a separate unquoted glob can become file operands, so it
            # still needs the ordinary path check. reads_secret() below
            # checks the files selected by these filters.
            if arg_index in filename_filters and (
                quoted[arg_index + 1]
                or token.startswith(("--include=", "--exclude=", "--exclude-dir="))
                or not any(char in token for char in "*?[{")
            ):
                continue
            # find's name patterns are matched by find, not read as files.
            # A quoted '*.py' must not become a cwd-wide credential glob.
            if (
                name == "find"
                and arg_index > 0
                and args[arg_index - 1]
                in (
                    "-name",
                    "-iname",
                    "-path",
                    "-ipath",
                    "-regex",
                    "-iregex",
                    "-lname",
                    "-ilname",
                )
            ):
                continue
            # A quoted search pattern is a regex for grep, never a glob.
            # A word with no glob metacharacter reaches grep unchanged, quoted or not.
            candidates.append(
                (
                    token,
                    arg_index in patterns
                    and (quoted[arg_index + 1] or not any(c in token for c in "*?[{")),
                    not homes[arg_index + 1],
                )
            )
            if (value := _attached_option_value(name, token)) is not None:
                candidates.append((value, False, True))
        skip_name_rule = _only_reports_names(name, args)
        # A bare ``*`` can match any visible name, so look at what it matches
        # in the start directory; ``reads_secret`` checks subdirectories for
        # recursive readers like ``grep -r KEY *``.
        star_is_harmless = False
        if (
            not skip_name_rule
            and len(cwds) == 1
            and any(token and not token.strip("*") for token in args)
        ):
            if star_reaches_secret is None:
                star_reaches_secret = _star_may_reach_secret(cwd)
            star_is_harmless = not star_reaches_secret
        for token, is_pattern, token_quoted in candidates:
            if any(
                _token_is_sensitive(
                    token,
                    base,
                    is_pattern=is_pattern,
                    quoted=token_quoted,
                    skip_name_rule=skip_name_rule
                    or (not token.strip("*") and star_is_harmless),
                )
                for base in cwds
            ):
                return True
        # Any argument, not only the ones that name a path: an unquoted value is
        # split into words, so ``echo 'x -exec id {} +'; find . -name $_`` adds
        # an action. ``cd`` alone does no harm, what follows it is judged below.
        if name != "cd" and name not in _ARGUMENTS_ARE_TEXT:
            if any(_UNKNOWN_VALUE in arg for arg in args):
                return True

        if name == "cd":
            destinations = _cd_destinations(args, cwds)
            if destinations is None:
                # Unknown destination: anything after it may read from it.
                if index + 1 < len(segments):
                    return True
            else:
                cwds.extend(d for d in destinations if d not in cwds)
                if len(cwds) > _MAX_FOLDERS:
                    return True
        elif _is_recursive_reader(name, args):
            roots = _recursive_roots(name, args)
            for root in roots:
                if any(_contains_sensitive_location(root, base) for base in cwds):
                    return True

    # After a ``cd``, globs and searches read another folder. is_allowlisted() looks
    # at the first one.
    from ..guards.secret_path import reads_secret  # local: avoids a cycle

    return any(reads_secret(cmd, base) for base in cwds[1:] if base is not None)


def _resolve_symlinks(normalized: str, home: str) -> str:
    """Return the absolute symlink target of a normalized path.

    ``os.path.realpath`` resolves the components that exist, so a symlinked
    directory is followed even when the leaf does not exist yet. Keep the
    absolute spelling: mapping back to ~ would hide system ancestors when
    home is nested inside a protected directory (e.g. /root/app).
    """
    if normalized == "~":
        absolute = home
    elif normalized.startswith("~/"):
        absolute = os.path.join(home, normalized[2:])
    elif normalized.startswith("/"):
        absolute = normalized
    else:
        return normalized
    return os.path.realpath(absolute)


# The only parameter expansion the substitution scanner treats as inert.
_PLAIN_PARAM_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


def _has_command_substitution(cmd: str) -> bool:
    """Check whether the command contains shell command substitution.

    P2 fix: backtick and ``$(...)`` command substitution are not reliably
    parsed as command separators by ``cmd_regex``. Commands such as
    ``ls `cat /etc/shadow``` and ``cat "$(echo /etc/passwd)"`` were therefore
    previously auto-approved.

    Bash semantics for backticks:
    - Outside quotes or inside double quotes → command substitution (unsafe)
    - Inside single quotes → literal character (safe)

    P2b fix: single quotes inside a double-quoted string are **literal
    characters** in bash — they do NOT create a nested single-quote context.
    The original implementation only tracked single-quote state, so a command
    like ``echo "it's `cmd`"`` incorrectly set ``in_single=True`` when it saw
    the apostrophe, then missed the backtick because it appeared to be inside
    single quotes.  The fix adds ``in_double`` tracking and gates single-quote
    transitions on ``not in_double``.

    Returns True if executable backtick, ``$(...)``, ``<(...)``/``>(...)``
    process-substitution, ``$[...]`` arithmetic or any ``${...}`` other than a
    plain ``${NAME}`` reference is found.
    """
    # A heredoc body is not shell syntax: ``#`` does not start a comment and
    # quotes are literal, but an *unquoted* heredoc still expands ``$(...)``
    # and backticks. Two things are needed:
    #   1. classify the body positions as unquoted so a substitution there is
    #      never mistaken for comment or string data, and
    #   2. blank the body *before* computing the shared quote state, so an
    #      apostrophe in the body cannot open a string that swallows the
    #      commands after the terminator.
    # (Conservative for quoted delimiters: it forces a confirmation prompt
    # instead of auto-approving.)
    heredoc_body = bytearray(len(cmd))
    heredoc_regions = _find_heredoc_regions(cmd)
    masked = list(cmd)
    for start, end in heredoc_regions:
        heredoc_body[start:end] = b"\x01" * (end - start)
        for k in range(start, end):
            if masked[k] != "\n":
                masked[k] = " "
    # Reuse the shared, ANSI-C-aware quote classifier so this scanner cannot
    # disagree with ``_find_quotes`` about where a string starts or ends.
    ctx = _shell_context("".join(masked))
    i = 0
    n = len(cmd)
    while i < n:
        kind = _UNQUOTED if heredoc_body[i] else ctx[i]
        # Plain single quotes and comments are literal; nothing substitutes.
        if kind == _SINGLE or kind == _COMMENT:
            i += 1
            continue
        c = cmd[i]
        # Escape sequences: active outside plain single quotes (so also inside
        # ANSI-C strings and double quotes). The escaped character is literal.
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        # Inside an ANSI-C string nothing substitutes.
        if kind == _ANSI_C:
            i += 1
            continue
        # Backticks and $(...) substitute outside single quotes, including
        # inside double-quoted strings.
        if c == "`":
            return True
        if c == "$":
            # Bash drops a backslash-newline before parsing, so ``$\<newline>(``
            # is ``$(``: look past continuations for the expansion character.
            j = i + 1
            while cmd.startswith("\\\n", j):
                j += 2
            nxt = cmd[j : j + 1]
            if nxt == "(":
                return True
            # Expansions that re-evaluate a value run commands too, and the
            # value can be planted by an earlier allowlisted command through
            # ``$_``: ``echo '$(id)' && echo "${_@P}"`` prompt-expands it, and
            # ``echo 'a[$(id)]' && echo "${!_}"`` (or ``$[_]``) evaluates it as
            # an array subscript. Only a plain, unsplit ``${NAME}`` is inert.
            if nxt == "[":
                return True
            if nxt == "{" and (j != i + 1 or not _PLAIN_PARAM_RE.match(cmd, i)):
                return True
        # Process substitution <(...) / >(...) runs a command too, but unlike
        # $(...) it is inert inside double quotes, so only unquoted positions
        # count. Without this, `rg pattern <(sh -c id)` auto-approved: the
        # inner command never appears at a separator cmd_regex looks for.
        if kind == _UNQUOTED and (cmd.startswith("<(", i) or cmd.startswith(">(", i)):
            return True
        i += 1
    return False


def _blank_shell_comments(cmd: str) -> str:
    """Replace unquoted shell comments with blanks, preserving newlines."""
    # Shared classifier: ANSI-C strings are single-quoted contexts, so a ``#``
    # inside ``$'...'`` is not a comment (a private scanner used to blank it).
    ctx = _shell_context(cmd)
    chars = list(cmd)
    for i, kind in enumerate(ctx):
        if kind == _COMMENT and chars[i] != "\n":
            chars[i] = " "
    return "".join(chars)


def _has_ansi_c_or_locale_string(cmd: str) -> bool:
    """Whether ``cmd`` contains an unquoted ``$'...'`` or ``$"..."`` string.

    Bash decodes ANSI-C escapes (``$'\\x2fetc'`` is ``/etc``) and strips the
    ``$`` of a locale string before running the command, but every check in
    :func:`is_allowlisted` reads the text as written. Rather than re-implement
    bash's decoding, refuse auto-approval: the command falls through to the
    normal confirmation prompt.
    """
    ctx = _shell_context(cmd)
    for i, char in enumerate(cmd):
        if ctx[i] == _ANSI_C:
            return True
        if char == "$" and ctx[i] == _UNQUOTED:
            nxt = _skip_line_continuations(cmd, i + 1)
            if cmd[nxt : nxt + 1] == '"':
                return True
    return False


def is_allowlisted(cmd: str, cwd: Path | None = None) -> bool:
    """Check if a shell command is safe to auto-approve.

    Uses a conservative allowlist approach:
    1. All commands in the pipeline must be in the allowlist, after stripping
       transparent wrappers (``time``, ``timeout N``, ``nohup``, ``env -i``,
       ``nice -n N``, ``stdbuf``, ``command``, ``builtin``)
    2. No file redirections (>, >>) - these can write malicious content
    3. No sensitive path arguments (e.g. /etc/shadow, /root/, /proc/), no reader
       that reaches a secret file (``grep -r KEY .``), and no file operand that
       only bash can expand (``cat $X``)
    4. No executable shell command substitution
    5. Every flag must be in its binary's *permitted* flag set

    This means commands like xargs, sh, bash, python, perl, etc. are automatically
    blocked since they're not in the allowlist, even if piped to from safe commands.

    Step 5 is a permitted-flag model, not a forbidden-flag model: an
    unrecognised flag makes this function return False, which does not forbid
    the command — it falls through to the normal confirmation prompt. See
    ``gptme/tools/shell_flags.py`` for the tables and the rationale.
    """
    # Bash keeps ``\r``, ``\v``, ``\f`` and the Unicode spaces inside a word, while
    # ``isspace()``, ``\s`` and ``split()`` below would end the word there.
    if any(char.isspace() and char not in _BASH_BLANKS for char in cmd):
        return False

    # A command line with more than one heredoc is not modelled by the region
    # finder: a later body can stay unmasked and hide a substitution behind a
    # leading ``#``. Refuse auto-approval rather than risk a bypass.
    if _has_multiple_heredoc_openers(cmd):
        return False

    # Heredoc bodies are data, not command segments or arguments. Keep the
    # original command for substitution/redirection checks below: an unquoted
    # heredoc body can itself perform command substitution.
    cmd_without_heredoc_data = _blank_heredoc_bodies(cmd)
    cmd_without_inert_data = strip_transparent_wrappers(
        _blank_shell_comments(cmd_without_heredoc_data)
    )

    # Check if all commands in the pipeline are allowlisted
    # This blocks non-allowlisted commands like: python, perl, xargs, sh, bash, etc.
    for match in cmd_regex.finditer(cmd_without_inert_data):
        for group in match.groups():
            if group and group not in allowlist_commands:
                return False

    # Check for file redirections (>, >>)
    # File redirections with allowlisted commands can be used to write malicious content
    # Example: echo "malicious_code" > /tmp/exploit.sh
    if _has_file_redirection(cmd):
        return False

    # Every check below reads the command as written. Bash decodes $'...' and
    # $"..." first, so a path spelled with them hides from all of them.
    if _has_ansi_c_or_locale_string(cmd_without_heredoc_data):
        return False

    # P1/P4: Check for sensitive path arguments (e.g. /etc/shadow, /root/, /)
    # Allowlisted commands like `cat` must not auto-approve reads of sensitive paths.
    if _has_sensitive_args(cmd, cwd=cwd):
        return False

    # P2: Check for executable shell command substitution. Both backticks and
    # $(...) imply a nested execution context that should require confirmation.
    if _has_command_substitution(cmd):
        return False

    # GHSA-mfh4-cxj2-jc9p: every flag must be permitted for its binary.
    #
    # This replaces a four-entry denylist ({-exec, -execdir, -delete, -ok})
    # that modelled `find` only. Other allowlisted binaries have their own
    # subprocess-spawning and file-writing flags (`rg --pre`,
    # `sort --compress-program`, `sort -o`, `find -fprintf`, `tree -o`, ...),
    # none of which the denylist covered. A permitted-flag model fails closed
    # on flag number five instead of waiting for someone to report it.
    #
    # Heredoc bodies and shell comments are data, not arguments, so use the
    # blanked command — otherwise inert text starting with `-` would look like
    # a flag and force an unnecessary confirmation prompt.
    if not flags_permitted(cmd_without_inert_data):
        return False

    # Last, because it lists directories: the check guardrails uses.
    from ..guards.secret_path import reads_secret  # local: avoids a cycle

    return not reads_secret(cmd, cwd)


# Appended to every shell-command denial. A denied pattern rejects the whole
# invocation before anything runs, but in an ``a && b && c`` chain the model
# would otherwise assume (normal shell semantics) that earlier steps ran.
NOT_EXECUTED_NOTE = "Nothing was executed: the whole command was rejected."


def format_denial(message: str) -> str:
    """Format a shell-command denial so it states that nothing ran."""
    return f"{message}\n\n{NOT_EXECUTED_NOTE}"


def format_denylist_denial(
    matched_cmd: str | None, reason: str | None, label: str = "Command denied"
) -> str:
    """Format the message for a command rejected by :func:`is_denylisted`."""
    return format_denial(f"{label}: `{matched_cmd}`\n\n{reason}")


def shell_allowlist_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: "Path | None" = None,
):
    """Auto-approve hook for allowlisted shell commands.

    This hook is registered with high priority (10) to check allowlisted
    commands before falling through to CLI/server confirmation hooks.

    Returns:
        ConfirmationResult.confirm() for allowlisted commands,
        None to fall through to the next hook for non-allowlisted commands.
    """
    from ..hooks.confirm import ConfirmationResult

    # Only handle shell tool
    if tool_use.tool != "shell":
        return None

    # Get the command to check.  For bg sequences the preview contains the full
    # command context (preceding + bg + remaining) while tool_use.content is
    # only the bg_cmd fragment.  Always prefer preview when present so that a
    # dangerous preceding command (e.g. "cat ~/.ssh/id_rsa\nbg ls") is not
    # silently approved because the isolated bg fragment ("ls") is allowlisted.
    cmd = (preview or tool_use.content or "").strip()
    if not cmd:
        return None

    # ``bg`` is gptme control syntax, not a shell binary, so remove its prefix
    # before checking the complete sequence.  A bg command may follow a shell
    # separator on the same line as well as start a line. Keep every separator
    # and surrounding command in place so is_allowlisted() still validates the
    # complete sequence. Only remove prefixes outside quoted regions; text such
    # as ``echo "hi; bg ls"`` is ordinary shell content, not gptme syntax.
    quote_regions = _find_quotes(cmd)

    def _strip_bg_prefix(match: re.Match[str]) -> str:
        return (
            match.group(0)
            if _is_in_quoted_region(match.start(), quote_regions)
            else match.group(1) + match.group(2)
        )

    check_cmd = re.sub(
        r"(^|(?<=[;&|]))(\s*)bg\s+",
        _strip_bg_prefix,
        cmd,
        flags=re.MULTILINE,
    )

    # Check if command is allowlisted
    if is_allowlisted(check_cmd, cwd=workspace):
        logger.debug(f"Shell command allowlisted, auto-confirming: {cmd[:50]}...")
        return ConfirmationResult.confirm()

    # Not allowlisted - fall through to next hook (CLI/server)
    return None


def check_with_shellcheck(cmd: str) -> tuple[bool, bool, str]:
    """
    Run shellcheck on command if available.

    Returns: Tuple of (has_issues: bool, should_block: bool, message: str)
    - has_issues: True if there are findings to show
    - should_block: True if the command is broken and must not run
    - message: Description of the findings

    Blocks on ``error``-severity findings, which mean the command is broken
    or wrong rather than unidiomatic: parse errors (an unclosed quote, a
    heredoc without its terminator) and bugs like unquoted ``$@`` or a
    string compared with ``-eq``. Also blocks on the codes in
    GPTME_SHELLCHECK_ERROR_CODES (default: SC1011, SC2006). Other findings (style, quoting advice) are hidden: in
    one-off agent commands they were nearly always ignored and only cost
    context. Show them with GPTME_SHELLCHECK_WARNINGS=1.

    SC2284 is never blocking: shellcheck 0.9.x reports it with error
    severity and fires it on literal ``==``/``===`` arguments (e.g.
    ``echo ===``), which would reject a valid command outright.

    Note:
        - Requires shellcheck (sudo apt install shellcheck)
        - Can be disabled with GPTME_SHELLCHECK=off
        - Non-blocking if shellcheck unavailable
        - Custom excludes via GPTME_SHELLCHECK_EXCLUDE (comma-separated codes)
    """
    # Check if disabled via environment variable
    if os.environ.get("GPTME_SHELLCHECK", "").lower() in ("off", "false", "0"):
        return False, False, ""

    # Check if shellcheck is available
    if not shutil.which("shellcheck"):
        return False, False, ""

    # Default excluded codes (only matter with GPTME_SHELLCHECK_WARNINGS)
    # SC2002: Useless cat. Consider 'cmd < file | ..' or 'cmd file | ..' instead
    # SC2016: Expressions don't expand in single quotes, use double quotes for that.
    # SC2164: Use 'cd ... || exit' in case cd fails (too noisy for interactive commands)
    default_excludes = ["SC2002", "SC2016", "SC2164"]

    # Get custom excludes from environment variable
    custom_excludes = os.environ.get("GPTME_SHELLCHECK_EXCLUDE", "").split(",")
    custom_excludes = [code.strip() for code in custom_excludes if code.strip()]

    # Codes that are reported but never block execution.
    # SC2284 ("Use [ x = y ] to compare values") is a style hint, but
    # shellcheck 0.9.x (e.g. Ubuntu 24.04) reports it with error severity
    # and fires it on literal `==`/`===` arguments, e.g. `echo ===` used as
    # a section separator. Blocking that rejects a valid command outright.
    non_blocking_codes = {"SC2284"}

    # Combine default and custom excludes
    all_excludes = default_excludes + custom_excludes
    exclude_str = ",".join(all_excludes)

    # Codes that block besides error-severity findings
    # SC1011: This apostrophe terminated the single quoted string!
    # SC2006: Use $(...) notation instead of legacy backticks (causes formatting issues in commits/PRs)
    default_error_codes = ["SC1011", "SC2006"]

    # Get custom error codes from environment variable
    custom_error_codes_str = os.environ.get("GPTME_SHELLCHECK_ERROR_CODES", "")
    if custom_error_codes_str:
        custom_error_codes = [
            code.strip() for code in custom_error_codes_str.split(",") if code.strip()
        ]
        error_codes = set(default_error_codes + custom_error_codes)
    else:
        error_codes = set(default_error_codes)
    show_warnings = os.environ.get("GPTME_SHELLCHECK_WARNINGS", "").lower() in (
        "1",
        "true",
        "on",
    )

    # Write command to temp file

    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".sh", delete=False
    ) as f:
        f.write("#!/bin/bash\n")
        f.write(cmd)
        temp_path = f.name

    try:
        shellcheck_cmd = ["shellcheck", "-f", "gcc"]
        if exclude_str:
            shellcheck_cmd.extend(["--exclude", exclude_str])
        shellcheck_cmd.append(temp_path)

        result = subprocess.run(
            shellcheck_cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode != 0 and result.stdout:
            output = result.stdout.replace(temp_path, "<command>")
            # gcc format: <file>:<line>:<col>: <severity>: <message> [SCxxxx]
            findings = [
                (match.group(1), match.group(2), line)
                for line in output.splitlines()
                if (match := re.search(r": (\w+): .*\[(SC\d+)\]$", line))
            ]
            blocking = [
                (code, line)
                for severity, code, line in findings
                if code not in non_blocking_codes
                and (code in error_codes or severity == "error")
            ]

            if blocking:
                codes_str = ", ".join(sorted({code for code, _ in blocking}))
                lines = "\n".join(line for _, line in blocking)
                message = f"Shellcheck found critical issues that prevent execution:\n{md_codeblock('', lines)}\n\nBlocking codes: {codes_str}"
                if any(code == "SC1044" for code, _ in blocking):
                    message += (
                        "\n\nA here document is missing its end marker (it "
                        "must be alone on its line, unindented unless <<- is "
                        "used). Bash would have run it with whatever came "
                        "after as its content. To write a file, the save tool "
                        "avoids quoting and heredoc pitfalls."
                    )
                return True, True, message
            if show_warnings:
                message = (
                    f"Shellcheck found potential issues:\n{md_codeblock('', output)}"
                )
                return True, False, message

        return False, False, ""
    except (OSError, subprocess.SubprocessError):
        return False, False, ""
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
