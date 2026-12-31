"""Contrib compatibility policy for the shared secret-path rule.

The default rule remains content-aware. This opt-in policy preserves the
contrib hook's reach-only checks, supported value-free operations and scoped
read override. Parsing, shell words and glob expansion come from the shared
engine; no command is executed and refusal messages contain no file values.
"""

from __future__ import annotations

import itertools
import os
import re
import shlex
import stat
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

from ._glob_reading import filter_matches
from ._secret_reach import (
    _MAY_BE_BSD_GREP,
    _Budget,
    _expand,
    _glob_patterns,
    _Grep,
    _parse_grep,
    _selected,
)
from .shell import Fragment, Word, split_commands, split_pipelines

_CRED_NAME_RE = re.compile(
    r"^(?:\.env(?:\.(?!(?:.*\.)?(?:example|sample|template|dist)$)[\w.\-]+)?"
    r"|config\.local\.toml)$",
    re.IGNORECASE,  # .ENV opens .env on the usual macOS and Windows volumes
)
# Substring screen for text the tokenizer cannot parse; deliberately loose.
_CRED_MENTION_RE = re.compile(
    r"\.env(?:\.[\w.\-]*)?(?![\w\-])|config\.local\.toml", re.IGNORECASE
)
_OVERRIDE_NAMES = {"AGENT_ALLOW_CREDENTIAL_READ", "BOB_ALLOW_CREDENTIAL_READ"}
# NAME=, NAME+=, NAME[0]= and NAME[0]+=, as bash reads them before a command.
_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[.*\])?\+?=", re.DOTALL)
# A subscript with a space: one assignment for bash, several words here.
_OPEN_SUBSCRIPT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[")

_READERS = {
    "cat", "tac", "head", "tail", "less", "more", "most", "sed", "awk", "gawk",
    "mawk", "nawk", "grep", "egrep", "fgrep", "rg", "ag", "ack", "bat", "batcat",
    "nl", "cut", "sort", "uniq", "paste", "strings", "xxd", "od", "hexdump",
    "base64", "fold", "fmt", "column", "diff", "cmp", "comm", "join", "pr", "rev",
    "jq", "yq", "dd", "tee",
}  # fmt: skip
_GREPS = {"grep", "egrep", "fgrep", "rg"}
_WRAPPERS = {
    "sh", "bash", "zsh", "dash", "ksh", "fish", "eval", "exec", "command",
    "builtin", "env", "sudo", "doas", "nohup", "time", "timeout", "nice",
    "ionice", "xargs", "find", "watch", "script", "stdbuf", "setsid", "ssh",
    "perl", "ruby", "node", "php", "uv", "uvx", "npx", "for", "case", "select",
}  # fmt: skip
# Compound-command keywords that prefix a simple command (``{ cat .env; }``).
_KEYWORDS = {"{", "!", "then", "do", "else", "elif", "if", "while", "until"}
_INTERPRETER_RE = re.compile(r"^(?:python|pypy)[\d.]*$")

_WALK_SKIP = {".git", "node_modules", ".venv", "__pycache__", ".mypy_cache"}
_WALK_MAX_ENTRIES = 100_000
_WALK_MAX_SECONDS = 2.0
_MAX_FOLDERS = 64

READ_REASON = (
    "Blocked: this command would print credential file contents (.env or "
    "config.local.toml) into the conversation. Use grep -c/-l/-q for "
    "presence checks, `source .env` to load values, or prefix "
    "AGENT_ALLOW_CREDENTIAL_READ=1 for a deliberate read."
)
WRAPPER_REASON = (
    "Blocked: a credential file is passed to a wrapper or interpreter this "
    "guard does not interpret. Run the read directly, or prefix "
    "AGENT_ALLOW_CREDENTIAL_READ=1 if it provably prints no values."
)
UNSUPPORTED_REASON = (
    "Blocked: the command mentions a credential file and uses shell syntax "
    "this guard cannot check (heredoc, redirection, substitution, "
    "continuation, grouping, background job or unbalanced quote). Rewrite it "
    "as simple commands, or prefix AGENT_ALLOW_CREDENTIAL_READ=1."
)
UNRESOLVED_REASON = (
    "Blocked: this guard cannot tell whether the search reaches a credential "
    "file: a path or directory is unresolvable or too large to check, or an "
    "option is not one it reads. Name the directory literally, use short "
    "options, exclude the credential files, or prefix "
    "AGENT_ALLOW_CREDENTIAL_READ=1."
)


class _Unresolved(ValueError):
    """The strict policy cannot establish safe reach."""


def _basename(word: Word) -> str:
    return os.path.basename(word.value)


def _is_cred_path(path: str) -> bool:
    return bool(_CRED_NAME_RE.fullmatch(os.path.basename(path)))


def _resolve(value: str | Word, cwd: str | None) -> str:
    if isinstance(value, Word):
        fragments = value.fragments
        value = value.value
        # A tilde prefix must be wholly unquoted. Quoting later pathname
        # components does not suppress an already complete prefix.
        first = fragments[0] if fragments else None
        if (
            first is not None
            and first.kind == "unquoted"
            and first.text.startswith("~")
            and ("/" in first.text or len(fragments) == 1)
        ):
            value = os.path.expanduser(value)
    else:
        value = os.path.expanduser(value)
    if os.path.isabs(value):
        return value
    if cwd is None:
        raise _Unresolved
    return os.path.join(cwd, value)


def _links_to_cred(path: str) -> bool:
    # Check every hop: a credential file can itself link to an ordinary name.
    if os.path.isdir(path):
        return False
    for _ in range(40):
        if not os.path.islink(path):
            break
        path = os.path.join(os.path.dirname(path), os.readlink(path))
        if _is_cred_path(path):
            return True
    return False


def _raw_word(word: Word) -> str:
    return "".join(
        f.text if f.kind == "unquoted" else shlex.quote(f.text) for f in word.fragments
    )


def _is_list(word: Word) -> bool:
    """Whether the shell may turn *word* into several."""
    return word.globs or any(
        f.kind == "unquoted" and "{" in f.text for f in word.fragments
    )


def _operand_paths(
    word: Word, cwd: str | None, budget: _Budget, *, widest: bool = False
) -> list[str]:
    if any(f.kind == "unquoted" and "{" in f.text for f in word.fragments):
        raise _Unresolved
    if word.globs and (
        any(
            f.kind != "unquoted" and any(c in f.text for c in "*?[]")
            for f in word.fragments
        )
        or any(mark in word.value for mark in ("[^", "[:", "[=", "[."))
    ):
        raise _Unresolved
    if not word.globs:
        return [_resolve(word, cwd)]
    if widest and "**" in word.value:
        raise _Unresolved  # with globstar it reaches every folder below
    patterns = _glob_patterns(_raw_word(word), include_literal=True)
    if not patterns:
        return [_resolve(word, cwd)]
    paths = [
        path
        for pattern in patterns
        for path in _expand(
            pattern, budget, workspace=Path(cwd) if cwd else None, widest=widest
        )
    ]
    if budget.expansion_truncated:
        raise _Unresolved
    return paths


def _ignore_whitelists(directory: Path) -> bool:
    """Treat standard ignore-file negations as possibly selecting hidden files.

    This is only an additional refusal screen, not an ignore-pattern evaluator.
    A bounded read cannot prove anything about an unread tail or special file.
    """
    for name in (".ignore", ".rgignore", ".gitignore", ".git/info/exclude"):
        try:
            fd = os.open(directory / name, os.O_RDONLY | os.O_NONBLOCK)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as error:
            raise _Unresolved from error
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise _Unresolved
            text = stream.read(65537)
        if len(text) > 65536:
            raise _Unresolved
        # ripgrep 15 and git skip a byte order mark at the start.
        text = text.removeprefix(b"\xef\xbb\xbf")
        if any(line.startswith(b"!") for line in text.splitlines()):
            return True
    return False


def _reads(search: _Grep, path: str, root: str) -> bool:
    # How the operand was typed matters to an --include only, and this policy
    # refuses those.
    return _selected(search, path, root, root)


def _walk_reaches(root: str, search: _Grep, budget: _Budget) -> bool:
    # The same glob/entry budget as other reach checks bounds this deep walk.
    deadline = time.monotonic() + _WALK_MAX_SECONDS
    hidden_options: dict[Path, bool] = {}

    def includes_hidden(directory: str) -> bool:
        if not search.ripgrep or search.searches_hidden:
            return True
        current = Path(os.path.abspath(directory))
        inherited = False
        for folder in reversed((current, *current.parents)):
            if time.monotonic() > deadline:
                raise _Unresolved
            if folder not in hidden_options:
                hidden_options[folder] = inherited or _ignore_whitelists(folder)
            inherited = hidden_options[folder]
        return inherited

    def failed(error: OSError) -> None:
        raise _Unresolved from error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=failed):
        hidden = includes_hidden(directory)
        dirs[:] = [
            d
            for d in dirs
            if d not in _WALK_SKIP
            and not any(
                filter_matches(d, p, include=False, bsd=_MAY_BE_BSD_GREP)
                for p in search.exclude_dirs
            )
            and (hidden or not d.startswith("."))
        ]
        if search.dereference and any(
            os.path.islink(os.path.join(directory, d)) for d in dirs
        ):
            raise _Unresolved
        budget.remaining -= len(dirs) + len(files)
        if budget.remaining < 0 or time.monotonic() > deadline:
            raise _Unresolved
        for name in files:
            if time.monotonic() > deadline:
                raise _Unresolved
            path = os.path.join(directory, name)
            if not hidden and name.startswith("."):
                continue
            if (
                _is_cred_path(path) or (search.dereference and _links_to_cred(path))
            ) and _reads(search, path, root):
                return True
        if time.monotonic() > deadline:
            raise _Unresolved
    return False


def _read_override(words: tuple[Word, ...]) -> bool:
    assignments = {}
    for word in words:
        match = _ASSIGNMENT_RE.match(word.value)
        if not match:
            break
        # Only a plain NAME=1 approves; any later form of it takes that back.
        plain = match[0] == f"{match[1]}="
        assignments[match[1]] = word.value[match.end() :] if plain else ""
    return any(assignments.get(name) == "1" for name in _OVERRIDE_NAMES)


def _changes_directory(words: tuple[Word, ...]) -> bool:
    while words and (
        (words[0].value in _KEYWORDS and len(words[0].fragments) == 1)
        or _ASSIGNMENT_RE.match(words[0].value)
    ):
        words = words[1:]
    if not words:
        return False
    name = _basename(words[0])
    return name in {"cd", "pushd", "popd"} or (
        (name in _WRAPPERS or _INTERPRETER_RE.fullmatch(name) is not None)
        and any(re.search(r"\b(?:cd|pushd|popd)\b", word.value) for word in words[1:])
    )


def _changed_directories(commands: list[tuple[Word, ...]]) -> list[Word]:
    """The literal targets of every ``cd`` and ``pushd``, in any position."""
    targets = []
    for words in filter(_changes_directory, commands):
        names = [_basename(word) for word in words]
        start = next((i for i, n in enumerate(names) if n in {"cd", "pushd"}), None)
        if start is None:
            continue  # popd returns to a folder that is already known
        args = list(words[start + 1 :])
        while args and re.fullmatch(r"-[A-Za-z@-]+", args[0].value):
            args.pop(0)
        if not args:
            targets.append(Word((Fragment("unquoted", "~"),)))
        elif not (args[0].expands or _is_list(args[0])):
            targets.append(args[0])
    return targets


_CDPATH_RE = re.compile(r"CDPATH(?:\[.*?\])?\+?=(.*)", re.DOTALL)
_TEXT_CDPATH_RE = re.compile(
    r"\bCDPATH(?:\[[^\]]*\])?\+?=((?:\\.|\"[^\"]*\"|'[^']*'|[^\s;&|()`<>\"'])*)"
)


def _cd_path(values: Iterable[str], env: Mapping[str, str]) -> list[str]:
    """Where else ``cd`` may look for a folder: every CDPATH, set anywhere."""
    values = (env.get("CDPATH", ""), *values)
    entries = (entry for value in values for entry in value.split(":") if entry)
    return list(dict.fromkeys(os.path.expanduser(entry) for entry in entries))


def _possible_folders(
    targets: list[Word], start: str | None, cd_path: Iterable[str] = ()
) -> list[str]:
    """Every folder these changes can lead to, in any order.

    A change can fail, be skipped or repeat in a loop, so each one starts from
    every folder found so far. Only used to refuse more.
    """
    folders = [start] if start is not None else []
    seen = {_folder_key(folder) for folder in folders}
    pending: list[str | None] = [start]
    while pending:
        base = pending.pop(0)
        bases = [base]
        bases += [
            os.path.join(base or "", entry)
            for entry in cd_path
            if base is not None or os.path.isabs(entry)
        ]
        for target, origin in itertools.product(targets, bases):
            try:
                path = _resolve(target, origin)
            except _Unresolved:
                continue
            # The shell drops ".." from the name it used; "cd -P" follows links.
            for folder in (os.path.normpath(path), os.path.realpath(path)):
                key = _folder_key(folder)
                if key in seen or not os.path.isdir(folder):
                    continue
                if len(folders) >= _MAX_FOLDERS:
                    raise _Unresolved
                seen.add(key)
                folders.append(folder)
                pending.append(folder)
    return folders


def _folder_key(folder: str) -> tuple[str, str]:
    # A link to an ancestor has endless names; ".." can only tell parents apart.
    return os.path.realpath(folder), os.path.realpath(os.path.dirname(folder))


_READER_SETTINGS = {"POSIXLY_CORRECT", "GREP_OPTIONS", "RIPGREP_CONFIG_PATH"}


def _inherited_settings(env: Mapping[str, str]) -> set[str]:
    names = {name for name in _READER_SETTINGS if env.get(name)}
    if "POSIXLY_CORRECT" in env:
        names.add("POSIXLY_CORRECT")  # counts when it is empty, too
    # An old habit in shell profiles, and harmless: don't refuse every grep for it.
    if re.fullmatch(r"\s*--colou?r(?:=\w+)?\s*", env.get("GREP_OPTIONS", "")):
        names.discard("GREP_OPTIONS")
    return names


def _reader_settings(commands: list[tuple[Word, ...]]) -> set[str]:
    """The settings of a reader made anywhere: a loop can make one after it."""
    names: set[str] = set()
    for words in commands:
        while words and words[0].value in _KEYWORDS and len(words[0].fragments) == 1:
            words = words[1:]
        # Assignments precede the command or belong to a shell declaration;
        # an ordinary reader's argument is data even if it names a setting.
        for index, word in enumerate(words):
            if match := _ASSIGNMENT_RE.match(word.value):
                names.add(match[1])
                continue
            if word.value in {"export", "readonly", "declare", "typeset", "local"}:
                names.update(
                    match[1]
                    for arg in words[index + 1 :]
                    if (match := _ASSIGNMENT_RE.match(arg.value))
                )
            break
    return names & _READER_SETTINGS


def _changes_globs(commands: list[tuple[Word, ...]], env: Mapping[str, str]) -> bool:
    """Whether the shell's globs may match more names than they do by default.

    Any mention of a setting counts, in any order: a loop can set it after the
    reader. A wrong yes only makes the globs of this command match more.
    """
    # bash takes BASHOPTS from its environment, but not the effect of GLOBIGNORE.
    if "glob" in env.get("BASHOPTS", ""):
        return True
    return any(
        _basename(word) in {"shopt", "setopt"} or "GLOBIGNORE" in word.value
        for words in commands
        for word in words
    )


def _simple_command(
    words: tuple[Word, ...], *, approved: bool = False
) -> tuple[Word, ...] | None:
    """*words* from the command name on; None if there is no name.

    Also None if the override approves its reads, unless ``approved`` asks for it.
    """
    while words and words[0].value in _KEYWORDS and len(words[0].fragments) == 1:
        words = words[1:]
    if not approved and _read_override(words):
        return None
    while words and _ASSIGNMENT_RE.match(words[0].value):
        words = words[1:]
    return words or None


def _hides_reader(commands: list[tuple[Word, ...]]) -> bool:
    """Whether a subscript with a space hides which command runs, near a reader."""
    heads = [words[0] for c in commands if (words := _simple_command(c))]
    return any(_OPEN_SUBSCRIPT_RE.match(head.value) for head in heads) and any(
        _basename(word) in _READERS for words in commands for word in words
    )


def _links_credential(words: tuple[Word, ...]) -> bool:
    """Whether this is ``ln`` making a symbolic link that names a credential.

    What a wrapper or interpreter runs is not read, so any ``ln`` in it counts.
    """
    name = _basename(words[0])
    if not any(_CRED_MENTION_RE.search(w.value) for w in words[1:]):
        return False
    if name in _WRAPPERS or _INTERPRETER_RE.fullmatch(name):
        return any(re.search(r"\bln\b", w.value) for w in words[1:])
    if name != "ln":
        return False
    for word in words[1:]:
        value = word.value
        if value == "--":
            return False
        if value.startswith("--"):
            # getopt_long takes any unique start; "--s" is also --suffix.
            if value.startswith("--sy") and "--symbolic".startswith(value):
                return True
        # -S and -t take the rest of the cluster as their value.
        elif value.startswith("-") and "s" in re.split("[St]", value)[0]:
            return True
    return False


def _may_read(words: tuple[Word, ...]) -> bool:
    name = _basename(words[0])
    return (
        words[0].dynamic
        or name in _READERS
        or name in _WRAPPERS
        or bool(_INTERPRETER_RE.fullmatch(name))
    )


def _reads_new_alias(commands: list[tuple[Word, ...]]) -> bool:
    """A credential link and a possible reader in one command, in any order.

    The link does not exist yet, so its reader looks like it opens a plain file.
    A loop can put the reader first. Creating the link alone prints nothing.
    """
    # The override approves what its own command prints, and a link prints nothing.
    links = [words for c in commands if (words := _simple_command(c, approved=True))]
    readers = [words for c in commands if (words := _simple_command(c))]
    return any(map(_links_credential, links)) and any(map(_may_read, readers))


def _glob_may_add_options(args: list[Word], folders: list[str]) -> bool:
    """Whether a glob can match a file whose name the reader takes as an option."""
    end = next((i for i, word in enumerate(args) if word.value == "--"), len(args))
    return any(
        word.globs and _raw_word(word)[0] in "*?[" for word in args[:end]
    ) and any(name.startswith("-") for folder in folders for name in os.listdir(folder))


def _segment_reason(
    words: tuple[Word, ...],
    cwd: str | None,
    reader_env: set[str],
    *,
    widest: bool = False,
    folders: list[str],
    piped: bool = False,
) -> str | None:
    while words and words[0].value in _KEYWORDS and len(words[0].fragments) == 1:
        words = words[1:]
    if _read_override(words):
        return None
    lead = 0
    while lead < len(words) and _ASSIGNMENT_RE.match(words[lead].value):
        lead += 1
    if lead == len(words):
        return None
    head, args = words[lead], list(words[lead + 1 :])
    name = _basename(head)
    mentioned = any(_CRED_MENTION_RE.search(w.value) for w in (*words[:lead], *args))
    if name == "function":
        return UNSUPPORTED_REASON if mentioned else None
    if head.dynamic:
        return WRAPPER_REASON if mentioned else None
    if name in _WRAPPERS or _INTERPRETER_RE.fullmatch(name):
        return (
            WRAPPER_REASON
            if mentioned or any(_basename(w) in _READERS for w in args)
            else None
        )
    if name not in _READERS:
        return None
    if name in _GREPS and reader_env & (
        {"RIPGREP_CONFIG_PATH"} if name == "rg" else {"POSIXLY_CORRECT", "GREP_OPTIONS"}
    ):
        return UNRESOLVED_REASON
    if name in {"ag", "ack"}:
        return (
            f"{name} search options are not modelled by the contrib policy. "
            "Use grep/rg or a command-scoped AGENT_ALLOW_CREDENTIAL_READ=1 override."
        )
    budget = _Budget(remaining=_WALK_MAX_ENTRIES)
    search = None
    recursive = False
    operands = []
    options = True
    for word in args:
        value = word.value
        if options and value == "--":
            options = False
            continue
        option = options and value.startswith("-")
        carried_path = (option and "=" in value) or (
            name == "dd" and value.startswith("if=")
        )
        if not option and not carried_path:
            operands.append(word)
        # Preserve quoting only on operands that actually carry a path.
        if carried_path:
            remaining = word.value.index("=") + 1
            fragments = []
            for fragment in word.fragments:
                if remaining >= len(fragment.text):
                    remaining -= len(fragment.text)
                else:
                    fragments.append(
                        Fragment(
                            fragment.kind, fragment.text[remaining:], fragment.expands
                        )
                    )
                    remaining = 0
            # --option=~ is not shell assignment syntax: stripping the option
            # prefix must not introduce tilde expansion. dd's if= keeps it.
            if (
                option
                and fragments
                and fragments[0].kind == "unquoted"
                and fragments[0].text.startswith("~")
            ):
                first = fragments[0]
                fragments[:1] = [
                    Fragment("escaped", "~"),
                    Fragment(first.kind, first.text[1:], first.expands),
                ]
            operands.append(Word(tuple(fragments)))
    if name in _GREPS:
        # The shared parser would expand it from this process's environment.
        if any(w.expands and w.value.startswith("--exclude") for w in args):
            raise _Unresolved
        search = _parse_grep(
            [w.value for w in args],
            ripgrep=name == "rg",
            strict=True,
            workspace=Path(cwd) if cwd else None,
            argument_texts=[_raw_word(w) for w in args],
        )
        for _, pattern in search.filters:
            if any(mark in pattern for mark in ("[^", "[:", "[=", "[.")) or (
                "[" in pattern and "\\" in pattern
            ):
                raise _Unresolved
        for pattern in search.exclude_dirs:
            if any(mark in pattern for mark in ("[^", "[:", "[=", "[.")) or (
                "[" in pattern and "\\" in pattern
            ):
                raise _Unresolved
        # A shell glob or brace list as a pattern or an option's value can generate
        # extra file operands. An attached value (--exclude=*.log) stays one option.
        by_raw = {_raw_word(w): w for w in args}
        if any(
            _is_list(w)
            for raw, w in by_raw.items()
            if raw in search.raw_patterns
            or not (raw in search.raw_files or w.value.startswith("-"))
        ):
            raise _Unresolved
        if _glob_may_add_options(args, folders):
            raise _Unresolved
        if search.strict_value_free:
            return None
        recursive = name == "rg" or bool(set(search.flags) & set("rR"))
        # Retain fragments rather than re-expand a flattened quoted pattern.
        operands = [by_raw[raw] for raw in search.raw_files]
        # Without a file operand, rg reads its pipe; grep -r reads the folder.
        if not operands and recursive and not (piped and name == "rg"):
            operands = [Word((Fragment("unquoted", "."),))]
    searched = len(operands)
    if search is not None:
        # Read as patterns whatever --exclude says about the searched files.
        # An empty or missing value names no file.
        operands.extend(
            words[0]
            for raw in search.raw_pattern_files
            for words in split_commands(raw)[:1]
            if words
        )
    for index, word in enumerate(operands):
        filtered = search is not None and not search.ripgrep and index < searched
        if word.expands:
            if recursive:
                raise _Unresolved
            if _CRED_MENTION_RE.search(word.value):
                return READ_REASON
            continue
        # A direct named credential remains a credential if it is absent.
        excluded = (
            search is not None
            and filtered
            and not _reads(search, word.value, os.path.dirname(word.value) or ".")
        )
        if _is_cred_path(word.value) and not excluded:
            return READ_REASON
        relative = not os.path.isabs(os.path.expanduser(word.value))
        if relative and not word.globs:
            for folder in folders:
                path = _resolve(word, folder)
                if _links_to_cred(path) and (
                    not filtered
                    or search is None
                    or _reads(search, path, os.path.dirname(path))
                ):
                    return READ_REASON
        # After a cd whose target is unknown, only the folders above are checked;
        # direct credential names are still protected.
        if cwd is None and relative:
            if recursive or word.globs:
                raise _Unresolved
            continue
        for path in _operand_paths(word, cwd, budget, widest=widest):
            selected = (
                search is None
                or not filtered
                or _reads(search, path, os.path.dirname(path))
            )
            if selected and (_is_cred_path(path) or _links_to_cred(path)):
                return READ_REASON
            if recursive and search is not None:
                if not os.path.exists(path):
                    raise _Unresolved
                if os.path.isdir(path) and _walk_reaches(path, search, budget):
                    return READ_REASON
    return None


def detect(command: str, cwd: Path | None, env: Mapping[str, str]) -> str | None:
    here = str(cwd) if cwd is not None else None
    if here is None:
        try:
            here = os.getcwd()
        except OSError:
            pass
    stripped = _strip_harmless_redirects(command)
    try:
        stages = [
            (words, index > 0)
            for pipeline in split_pipelines(stripped)
            for index, words in enumerate(pipeline.stages)
        ]
    except Exception:
        if _raw_mentions(command):
            return UNSUPPORTED_REASON
        folders: list[str | None] = [here]
        if re.search(r"\b(?:cd|pushd|popd)\b", command):
            try:
                values = _TEXT_CDPATH_RE.findall(stripped)
                cd_path = _cd_path((v.translate(_QUOTE_CHARS) for v in values), env)
                targets = _text_directories(stripped)
                folders = [None, *_possible_folders(targets, here, cd_path)]
            except (ValueError, OSError):
                return UNRESOLVED_REASON
        if any(_unparseable_reader_risk(stripped, folder) for folder in folders):
            return UNSUPPORTED_REASON
        return None
    commands = [words for words, _ in stages]
    if _reads_new_alias(commands):
        return READ_REASON  # deliberately extend the old snapshot-only boundary
    if _hides_reader(commands):
        return UNRESOLVED_REASON
    reader_env = _reader_settings(commands) | _inherited_settings(env)
    widest = _changes_globs(commands, env)
    moves = any(map(_changes_directory, commands))
    try:
        found = (_CDPATH_RE.match(word.value) for words in commands for word in words)
        cd_path = _cd_path((match[1] for match in found if match), env)
        known = _possible_folders(_changed_directories(commands), here, cd_path)
        for words, piped in stages:
            # A loop can change the folder after the reader.
            if moves and words and words[0].value in {"while", "until", "do"}:
                here = None
            if reason := _segment_reason(
                words, here, reader_env, widest=widest, folders=known, piped=piped
            ):
                return reason
            if _changes_directory(words):
                here = None
    except (ValueError, OSError):
        return UNRESOLVED_REASON
    return None


_TEXT_CD_RE = re.compile(
    r"\b(?:cd|pushd)\b['\"]?((?:[ \t]+(?:\\.|\"[^\"]*\"|'[^']*'|[^\s;&|()`<>\"'])+)*)"
)


def _text_directories(command: str) -> list[Word]:
    """The literal ``cd`` targets in text that the tokenizer cannot parse."""
    targets = []
    for match in _TEXT_CD_RE.finditer(command):
        try:
            targets += _changed_directories(split_commands("cd" + match[1]))
        except ValueError:
            continue
    return targets


def _raw_mentions(command: str) -> bool:
    # Relevance screen only, not a shell parser: remove quote/escape characters
    # conservatively so `.e"nv"` and `.e\\nv` do not hide a literal filename
    # when unsupported syntax prevents tokenization. False positives are safe.
    return any(
        _CRED_MENTION_RE.search(text.translate(_QUOTE_CHARS))
        for text in _with_continuations_joined(command)
    )


_QUOTE_CHARS = str.maketrans("", "", "'\"\\")
# Backslash-newline, but not an escaped backslash at the end of a line.
_CONTINUATION_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\\n")


def _with_continuations_joined(text: str) -> tuple[str, str]:
    """Both readings of *text*, for screens that may only add denials.

    Bash joins continuation lines, but not inside comments or quoted heredoc
    bodies, so replacing the original could hide a command on the next line.
    """
    return text, _CONTINUATION_RE.sub(r"\1", text)


# Redirections that cannot change what a reader opens or prints: discards to
# /dev/null and fd duplication (`2>&1`). Stripped before tokenizing so the
# suffix agents add most often (`2>/dev/null`, `2>&1 | head`) does not push a
# recursive search into the unsupported-syntax path. Must stand alone as a word.
_HARMLESS_REDIRECT_RE = re.compile(
    r"(?<![^\s;&|])(?:&>>?|\d*>>?)\s*/dev/null(?![^\s;&|])"
    r"|(?<![^\s;&|])\d*>&\d+(?![^\s;&|])"
)
_READER_ALT = "(?:" + "|".join(sorted(_READERS)) + ")"
_WORD_END = r"(?=[\s;&|)`}<>]|$)"
# `rest` is a lookahead so one reader's arguments cannot swallow the next
# (`cat x $(rg KEY)`).
_RISKY_READER_RE = re.compile(
    r"(?:^|[\s;&|(`{])(?:[^\s;&|()`{}]*/)?"
    rf"(?P<name>{_READER_ALT}){_WORD_END}"
    r"(?=(?P<rest>[^;&|\n]*))"
)
_RECURSIVE_FLAG_RE = re.compile(
    r"(?:^|\s)(?:-[A-Za-z]*[rR][A-Za-z]*|--(?:dereference-)?recursive"
    r"|(?:--directories(?:=|\s+)|-[A-Za-z]*d\s*)recurse)(?=[\s)`}]|$)"
)
# A substitution that lists files hands the reader names the text never spells.
_LISTED_OPERAND_RE = re.compile(
    r"(?:\$\(|`)\s*(?:[^\s;&|()`]*/)?(?:ls|find|fd|git\s+ls-files)(?![\w\-])"
)
# A reader run by xargs or find -exec gets its operands at run time.
_INDIRECT_READER_RE = re.compile(
    r"(?<![\w.\-])(?:xargs(?![\w\-])[^;&|\n]*?[\s/]"
    r"|find(?![\w\-])[^;&|\n]*?\s-(?:exec|ok)(?:dir)?\s+(?:[^\s;&|]*/)?)"
    rf"{_READER_ALT}{_WORD_END}"
)


def _strip_harmless_redirects(command: str) -> str:
    return _HARMLESS_REDIRECT_RE.sub(" ", command)


_HEREDOC_RE = re.compile(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
# Rest of the header line after the delimiter: only closers and whitespace, so
# nothing pipes, redirects or chains the body into another command.
_HEREDOC_HEADER_REST_RE = re.compile(r'\s*(?:\)\s*"?\s*)?')
# `git commit -F - <<'EOF'` / `gh ... --body-file - <<'EOF'`: the outer command
# is the printer and takes the body as text. No substitution or redirection
# may sit between the command and the heredoc.
_HEREDOC_DIRECT_RE = re.compile(r"\s*(?:git\s+commit|gh)\s[^()`<>]*")
# `git commit -m "$(cat <<'EOF'`: cat inside a double-quoted substitution that
# is an argument to git commit or gh (not process substitution, not command
# position).
_HEREDOC_CAT_ARG_RE = re.compile(r"\s*(?:git\s+commit|gh)\s[^()`<>]*?\"\$\(\s*cat\s+")


def _heredoc_is_message_text(prefix: str) -> bool:
    """True when *prefix* (the text before ``<<``) feeds the body as plain text."""
    if _HEREDOC_DIRECT_RE.fullmatch(prefix):
        return True
    match = _HEREDOC_CAT_ARG_RE.fullmatch(prefix)
    if not match:
        return False
    # An odd quote count before the `"$(` means it is quoted or escaped away,
    # so the heredoc is not what it appears to be.
    before = prefix[: match.group(0).rindex('"$(')]
    return before.count('"') % 2 == 0 and before.count("'") % 2 == 0


def _heredoc_command_prefix(prefix: str) -> str | None:
    """Keep quoted/escaped separators inside the consumer's arguments.

    This only locates a candidate for the narrow message-text whitelist; it
    does not interpret nested shell programs or expand their arguments.
    """
    # Comments are outside this whitelist's small quoting model. Keep the
    # body for screening rather than letting comment quotes change consumers.
    if "#" in prefix:
        return None
    quote = ""
    escaped = False
    start = 0
    for index, char in enumerate(prefix):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in ";&|\n":
            start = index + 1
    return prefix[start:]


def _drop_printed_heredocs(command: str) -> str:
    """Remove bodies of heredocs that only feed message text to git commit or gh.

    A commit or PR message may mention rg or ``head [bug]``; that text is data,
    not a command. A body is dropped only when the delimiter is quoted (an
    unquoted body still runs ``$(...)`` and backticks), nothing but closers
    follows the delimiter on its line, and the outer command is ``git commit``
    or ``gh`` (directly, or via ``"$(cat <<'EOF'`` as an argument). Any other
    consumer (``bash <<EOF``, ``cat <<EOF | sh``, ``bash <(...)``, a bare
    ``$(cat ...)``) keeps its body since it can run. An unterminated heredoc
    is kept too.
    """
    out, pos = [], 0
    for match in _HEREDOC_RE.finditer(command):
        if match.start() < pos or not match.group(2):
            continue
        line_end = command.find("\n", match.end())
        if line_end < 0:
            continue
        if not _HEREDOC_HEADER_REST_RE.fullmatch(command[match.end() : line_end]):
            continue
        # Join only the prefix: a continued `bash -s` changes who consumes the
        # body. Keep the original body/terminator boundaries intact below.
        prefix = _CONTINUATION_RE.sub(r"\1", command[: match.start()])
        consumer = _heredoc_command_prefix(prefix)
        if consumer is None or not _heredoc_is_message_text(consumer):
            continue
        header_end = line_end + 1
        offset = header_end
        for line in command[header_end:].split("\n"):
            if (line.lstrip("\t") if match.group(1) else line) == match.group(3):
                out.append(command[pos:header_end])
                pos = offset
                break
            offset += len(line) + 1
    out.append(command[pos:])
    return "".join(out)


def _unparseable_reader_risk(command: str, cwd: str | None = None) -> bool:
    """Heuristic for unparseable text: a reader that can reach .env unnamed.

    Used only after the tokenizer gave up. Blocks a reader that recurses
    (grep -r, any rg/ag/ack, which walk trees), takes a glob or a file-listing
    substitution as operand, or is run by xargs / find -exec, since those reach
    credential files without the text ever naming one. False positives are
    acceptable; rewriting as simple commands avoids them.
    """
    # Heredocs are dropped before joining lines: joining first could erase a
    # terminator Bash honors and hide the commands after it.
    return any(
        _quoted_alias_risk(text, cwd)
        or _text_reader_risk(text.translate(_QUOTE_CHARS), cwd)
        for text in _with_continuations_joined(_drop_printed_heredocs(command))
    )


def _quoted_alias_risk(text: str, cwd: str | None) -> bool:
    """Check literal shell words after readers without expanding nested programs.

    Start at each reader so an outer substitution's quotes do not swallow its
    operands. shlex joins adjacent quoted/escaped fragments within each word.
    This is an extra refusal screen, not an allowance or a nested shell parser.
    """
    # Probe word boundaries independently: an outer substitution's quotes can
    # be unbalanced from a candidate's perspective. Decode the executable and
    # its operands together so literal fragments retain their shell meaning.
    for boundary in re.finditer(r"(?:^|(?<=[\s;&|(`{]))", text):
        words = shlex.shlex(
            text[boundary.end() :], posix=True, punctuation_chars="();|&<>"
        )
        words.whitespace_split = True
        words.commenters = ""
        try:
            executable = next(words, "")
            if os.path.basename(executable) not in _READERS:
                continue
            for word in words:
                # shlex has removed quoting: even a token consisting only of
                # punctuation could be a quoted filename. Check, don't discard.
                for path in (word, word.partition("=")[2]):
                    if not path or (
                        cwd is None and not os.path.isabs(os.path.expanduser(path))
                    ):
                        continue
                    if _links_to_cred(_resolve(path, cwd)):
                        return True
        except ValueError:
            # Unbalanced outer quotes / unsupported text remain covered by
            # the raw refusal screen; never treat lexer failure as safe.
            continue
        except OSError:
            return True
    return False


def _text_reader_risk(text: str, cwd: str | None = None) -> bool:
    if _INDIRECT_READER_RE.search(text):
        return True
    for match in _RISKY_READER_RE.finditer(text):
        name, rest = match.group("name"), match.group("rest")
        if name in {"rg", "ag", "ack"}:
            return True
        if name in _GREPS and _RECURSIVE_FLAG_RE.search(rest):
            return True
        if re.search(r"[*?\[]|[@+!]\(", rest):  # with extglob, .@(env) is one too
            return True
        # Only the listing-substitution screen needs to cross a newline:
        # `cat $(\nls -A\n)` passes generated paths to cat. Ordinary argument
        # checks must not inherit glob/flag text from a later line or heredoc.
        listing_rest = re.split(r"[;&|]", text[match.end() :], maxsplit=1)[0]
        listing = _LISTED_OPERAND_RE.search(listing_rest)
        if listing and listing.start() < len(rest):
            return True
        # Unsupported syntax cannot use the tokenized operand checker, but
        # literal aliases must not disappear merely inside $(cat settings).
        # This is only an additional refusal screen, not a nested shell parser.
        for path in re.split(r"[\s()`<>{}=]+", rest):
            if not path or (
                cwd is None and not os.path.isabs(os.path.expanduser(path))
            ):
                continue
            try:
                if _links_to_cred(_resolve(path, cwd)):
                    return True
            except OSError:
                return True
    return False
