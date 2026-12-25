"""Claude Code PreToolUse hook: deny Bash reads that print credential values.

Tool output goes straight into the conversation and to its provider, so a
printed key is exposed even when nothing else reads it. This hook tokenizes the
command (see ``shell_tokens.py``) and denies a *known printing reader*
(``cat``, ``head``, ``sed``, ``awk``, ``grep``, ``rg``, ...) that reaches a
credential file: ``.env``, ``.env.<name>`` (not ``.example``/``.sample``/
``.template``/``.dist``) or ``config.local.toml``.

The boundary is explicit and fails closed:

* A reader reaches a file by naming it, by a glob that expands to it, or by a
  recursive ``grep -r`` / ``rg --hidden`` walk over a directory that contains
  it. Reach is decided from the filesystem, never from what the search pattern
  matches. An existing symlink whose chain passes through a credential name
  counts as that file (named, globbed, or met by a link-following walk). (A
  pattern-based check drops lines of a multiline quoted value that have no
  ``=``, so ``grep -rn SECOND_SECRET .`` leaked the second line.)
* Only value-free output is allowed: ``grep``/``rg`` with ``-l``, ``-c`` or
  ``-q`` (file names, counts, exit status) using a short whitelist of other
  flags. Listing names with ``grep -o '^[A-Z_]+='`` is **not** supported: a
  continuation line of a multiline value can look like ``NAME=`` and print
  value text. ``source .env`` / ``. .env`` / ``test -f .env`` / ``wc`` are not
  readers and stay allowed.
* Wrappers that run nested text (``bash -c``, ``eval``, ``env``, ``xargs``,
  ``find -exec``, ``ssh``, ``python -c`` ...) are denied when any argument
  or leading environment assignment mentions a credential file, or an argument
  names a known reader. Reader wrappers are refused even for harmless reads:
  run the reader directly so reach analysis can check it. The guard does not
  interpret nested programs or wrapper options.
* Syntax outside the tokenizer model (heredocs, redirections, command
  substitution, backslash-newline, subshells, background ``&``, unbalanced
  quotes) is denied when the command text mentions a credential file. Commands
  that do not mention one are out of scope. A heredoc commit message that
  mentions ``.env`` is therefore a documented false positive. This relevance
  screen conservatively removes quote/escape characters first.
  Redirections to ``/dev/null`` and fd duplication (``2>&1``) are stripped
  first. For other unparseable text, a recursive ``grep``, any ``rg``/``ag``/
  ``ack``, a reader with a glob or file-listing ``$(ls ...)`` operand, or a
  reader run by ``xargs`` / ``find -exec`` is denied even without a credential
  name, since it can reach one unnamed. Bodies of quoted-delimiter heredocs fed
  to ``git commit`` or ``gh`` (directly or through ``"$(cat <<'EOF'``) are
  message text and are not scanned this way.
* Reader operands with brace expansion or Bash-specific bracket patterns
  (``[^...]``, POSIX character classes) are refused rather than approximated
  with Python glob; so are exclusion patterns using them, or a backslash in a
  bracket set. Mixed quoted glob metacharacters and active globs are refused
  too. Function definitions mentioning credentials are refused.
* Positive rg globs are refused: they can include hidden files even without
  ``--hidden``. Negative exclusion globs remain supported.
* Unknown grep/rg long options (including abbreviations) are refused; use
  full supported spellings. ``POSIXLY_CORRECT`` for grep and a nonempty
  ``RIPGREP_CONFIG_PATH`` for rg are refused, including inherited settings
  and mentions earlier in the command. Their semantics are not modeled.
  A command that sets either one (assignment, ``export``, ``declare``) is
  refused too: gptme's shell keeps the setting for later calls, and this
  guard only sees the environment gptme itself was started with.
* A recursive walk over an unresolvable directory or one too large to check
  is denied rather than assumed safe. Any directory change invalidates cwd:
  separators and shell exit statuses are not modeled, so use an absolute
  search root after ``cd``/``pushd``/``popd``.

There is no in-band override. The command text is written by the model, so a
prefix it can add would approve nothing; a deliberate read is run by the user.

Not covered (this is a mistake guard, not a sandbox): xtrace (``bash -x``),
``env``/``systemctl`` dumps, unit-file reads, and any program not listed above
(``curl -d @.env``, ``uv run``, ``make``), paths held in variables
(``F=.env; cat $F``), hard links or copies, symlinks created or retargeted within
this command (the filesystem is inspected before execution), and relative symlink
aliases once the cwd is unknown. Deny reasons are generic and never echo the command.

Wire it in ``~/.claude/settings.json``::

    {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command",
      "command": "python3 /path/to/gptme-contrib/scripts/claude-code-hooks/credential-value-read-guard.py"}]}]}}
"""

from __future__ import annotations

import fnmatch
import glob
import os
import re
import shlex
import time
from typing import TYPE_CHECKING

from .shell import Fragment, Word, split_commands

if TYPE_CHECKING:
    from collections.abc import Mapping

RULE = "credential-read"

_CRED_NAME_RE = re.compile(
    r"^(?:\.env(?:\.(?!(?:.*\.)?(?:example|sample|template|dist)$)[\w.\-]+)?"
    r"|config\.local\.toml)$"
)
# Substring screen for text the tokenizer cannot parse; deliberately loose.
_CRED_MENTION_RE = re.compile(r"\.env(?:\.[\w.\-]*)?(?![\w\-])|config\.local\.toml")
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

_READERS = {
    "cat", "tac", "head", "tail", "less", "more", "most", "sed", "awk", "gawk",
    "mawk", "nawk", "grep", "egrep", "fgrep", "rg", "ag", "ack", "bat", "batcat",
    "nl", "cut", "sort", "uniq", "paste", "strings", "xxd", "od", "hexdump",
    "base64", "fold", "fmt", "column", "diff", "cmp", "comm", "join", "pr", "rev",
    "jq", "yq", "dd", "tee",
}  # fmt: skip
_GREPS = {"grep", "egrep", "fgrep", "rg"}
_UNMODELED_SEARCHERS = {"ag", "ack"}
_WRAPPERS = {
    "sh", "bash", "zsh", "dash", "ksh", "fish", "eval", "exec", "command",
    "builtin", "env", "sudo", "doas", "nohup", "time", "timeout", "nice",
    "ionice", "xargs", "find", "watch", "script", "stdbuf", "setsid", "ssh",
    "perl", "ruby", "node", "php", "uv", "uvx", "npx", "for", "case", "select",
}  # fmt: skip
# Compound-command keywords that prefix a simple command (``{ cat .env; }``).
_KEYWORDS = {"{", "!", "then", "do", "else", "elif", "if", "while", "until"}
_INTERPRETER_RE = re.compile(r"^(?:python|pypy)[\d.]*$")

# grep/rg flags that cannot print file content when -l/-c/-q is present.
_NAMES_SHORT = {"grep": set("lcqnHhisIFEPwxrR"), "rg": set("lcqnHhisIFPwx")}
_NAMES_LONG = {
    "files-with-matches", "count", "quiet", "silent", "line-number",
    "no-filename", "with-filename", "ignore-case", "extended-regexp",
    "fixed-strings", "perl-regexp", "no-messages", "recursive",
    "dereference-recursive", "hidden",
}  # fmt: skip
# Long options that neither add a path nor widen what is read. They keep the
# search "not value-free" (only the _NAMES_LONG flags are) but must not make
# `grep --color=never TODO file` unresolvable. Unknown long options still are.
_NEUTRAL_LONG = {
    "color", "colour", "no-heading", "heading", "include", "max-count", "type",
    "type-not", "binary-files", "text", "null", "byte-offset", "only-matching",
    "context", "before-context", "after-context", "no-line-number", "column",
    "line-buffered", "pretty", "smart-case", "case-sensitive", "word-regexp",
    "line-regexp", "invert-match", "no-ignore-case", "trim", "stats", "json",
    "max-columns", "initial-tab", "unix-byte-offsets",
}  # fmt: skip
# The subset that requires a value (`--type py`); `--color` takes one only as
# `--color=when`.
_NEUTRAL_LONG_VALUE = {
    "include", "max-count", "type", "type-not", "context", "before-context",
    "after-context", "max-columns", "binary-files",
}  # fmt: skip
_NAMES_ONLY = {"l", "c", "q", "files-with-matches", "count", "quiet", "silent"}
# Value-taking short options; their argument is never a path operand.
_VALUE_SHORT = {"grep": set("efmABCdD"), "rg": set("efmABCgtTjMEr")}
_WALK_MAX_ENTRIES = 100_000
_WALK_MAX_SECONDS = 2.0

READ_REASON = (
    "Blocked: this command would print credential file contents (.env or "
    "config.local.toml) into the conversation. Use grep -c/-l/-q for "
    "presence checks, or `source .env` to load values. A deliberate read is "
    "for the user to run."
)
WRAPPER_REASON = (
    "Blocked: a reader runs behind a wrapper or interpreter this guard does "
    "not interpret, so reaching a credential file (.env or config.local.toml) "
    "cannot be ruled out. Run the read directly so it can be checked."
)
UNSUPPORTED_REASON = (
    "Blocked: the command mentions a credential file and uses shell syntax "
    "this guard cannot check (heredoc, redirection, substitution, "
    "continuation, grouping, background job or unbalanced quote). Rewrite it "
    "as simple commands."
)
UNRESOLVED_REASON = (
    "Blocked: a recursive search could reach a credential file and the "
    "directory is unresolvable or too large to check. Name the directory "
    "literally or exclude the credential files."
)


READER_SETTING_REASON = (
    "Blocked: this command sets POSIXLY_CORRECT, RIPGREP_CONFIG_PATH, GLOBIGNORE "
    "or the dotglob shell option. The shell keeps it for later commands, where "
    "this guard cannot see it and grep/rg/cat could print credential values. "
    "Leave them unset."
)
_SETTING_NAMES = r"(?:POSIXLY_CORRECT|RIPGREP_CONFIG_PATH|GLOBIGNORE)"
# A word that is the assignment: a leading `VAR=x`, or the argument of
# export/declare/env/command/builtin. Prose that merely contains `VAR=x` (a
# commit message, a grep pattern) is not one.
_READER_ASSIGN_RE = re.compile(rf"^{_SETTING_NAMES}=")
# Inside an `eval` string the assignment can sit anywhere.
_READER_EVAL_ASSIGN_RE = re.compile(rf"(?:^|[\s;&|(){{}}`]){_SETTING_NAMES}=")
# Builtins that assign a named variable without an `=` word.
_ASSIGNING_BUILTINS = {"printf", "read", "getopts", "mapfile", "readarray"}
_READER_BARE_RE = re.compile(rf"^{_SETTING_NAMES}$")
_SETTING_BUILTINS = {"export", "declare", "typeset", "readonly", "local"}
# Words a builtin can sit behind without ceasing to run in the current shell.
_SETTING_PREFIXES = _KEYWORDS | {"command", "builtin", "eval", "time"}
_BARE_SETTING_IN_STRING_RE = re.compile(
    rf"\b(?:export|declare|typeset|readonly|local)\b[^;&|]*\b{_SETTING_NAMES}\b"
)
_DOTGLOB_RE = re.compile(r"\bshopt\b(?![^;&|\n]*\s-u\b)[^;&|\n]*\bdotglob\b")


def _sets_reader_env(words: tuple[Word, ...]) -> bool:
    """True if a segment assigns, exports or enables a reader setting.

    A leading assignment counts too: it is harmless only for the one command,
    but on its own (``VAR=x;``) it stays in the shell. Wrapper heads
    (``command export``, ``builtin export``, ``eval``) and a keyword segment
    (``then export X=1``) run in the current shell too, so the match does not
    depend on the head.
    """
    if any(
        w.fragments[0].kind == "unquoted" and _READER_ASSIGN_RE.match(w.value)
        for w in words
        if w.fragments
    ):
        return True
    if any(w.value == "eval" for w in words):
        # The string eval runs is shell text: look for the setting inside it.
        text = " ".join(w.value for w in words)
        if (
            _READER_EVAL_ASSIGN_RE.search(text)
            or _BARE_SETTING_IN_STRING_RE.search(text)
            or _DOTGLOB_RE.search(text)
        ):
            return True
    i = 0
    while i < len(words) and (
        words[i].value in _SETTING_PREFIXES or _ASSIGNMENT_RE.match(words[i].value)
    ):
        i += 1
    if i >= len(words):
        return False
    head = _basename(words[i])
    rest = words[i + 1 :]
    if head in _SETTING_BUILTINS:
        return any(
            _READER_BARE_RE.match(w.value) or _READER_ASSIGN_RE.match(w.value)
            for w in rest
        )
    if head in _ASSIGNING_BUILTINS:
        return any(_READER_BARE_RE.match(w.value) for w in rest)
    if head == "shopt":
        return any(w.value == "dotglob" for w in rest) and not any(
            w.value == "-u" for w in rest
        )
    return False


class _Unresolved(Exception):
    """Reach could not be decided; the caller denies."""


def _basename(word: Word) -> str:
    return os.path.basename(word.value)


def _is_cred_path(path: str) -> bool:
    return bool(_CRED_NAME_RE.match(os.path.basename(path)))


def _links_to_cred(path: str) -> bool:
    """True if *path* is a symlink whose chain passes through a credential name.

    Each hop is checked, not only the final target: ``.env`` is often itself a
    link to a file with an unremarkable name.
    """
    if os.path.isdir(path):  # e.g. a virtualenv called .env
        return False
    for _ in range(40):  # the kernel gives up on longer chains too
        if not os.path.islink(path):
            break
        path = os.path.join(os.path.dirname(path), os.readlink(path))
        if _is_cred_path(path):
            return True
    return False


def _mentions(word: Word) -> bool:
    return bool(_CRED_MENTION_RE.search(word.value))


def _resolve(value: str, cwd: str | None) -> str:
    value = os.path.expanduser(value)
    if os.path.isabs(value):
        return value
    if cwd is None:
        raise _Unresolved
    return os.path.join(cwd, value)


def _bash_only_bracket(pattern: str) -> bool:
    """Negation, class, equivalence or collating syntax fnmatch does not share."""
    return any(mark in pattern for mark in ("[^", "[:", "[=", "[."))


class _Search:
    """Parsed operands and flags of one grep/rg command."""

    def __init__(self, tool: str, args: list[Word], cwd: str | None = None) -> None:
        tool = "grep" if tool in ("egrep", "fgrep") else tool
        self.tool = tool
        self.operands: list[Word] = []
        self.recursive = tool == "rg"
        self.hidden = tool != "rg"
        self.follow_links = False
        self.excludes: list[str] = []
        self.exclude_dirs: list[str] = []
        self.names_only = False
        self.clean = True  # every flag is in the value-free whitelist
        has_pattern_flag = False
        has_include = False
        unrestricted = 0
        i = 0
        while i < len(args):
            arg = args[i].value
            if arg == "--":
                self.operands.extend(args[i + 1 :])
                break
            if arg.startswith("--") and len(arg) > 2:
                name, eq, val = arg[2:].partition("=")
                if name in ("exclude", "exclude-dir") and eq:
                    (self.excludes if name == "exclude" else self.exclude_dirs).append(
                        val
                    )
                elif name == "exclude-from" and tool == "grep":
                    if not eq:
                        i += 1
                        val = args[i].value if i < len(args) else ""
                    if not val:
                        raise _Unresolved
                    # The file is workspace state the same command can rewrite
                    # before grep reads it, so its patterns never exclude.
                    self.clean = False
                elif name == "glob" and tool == "rg":
                    if not eq:
                        i += 1
                        val = args[i].value if i < len(args) else ""
                    if not val.startswith("!"):
                        # Positive globs can explicitly include hidden files.
                        raise _Unresolved
                    self.excludes.append(val[1:])
                    self.clean = False
                elif name in ("recursive", "dereference-recursive"):
                    self.recursive = True
                    self.follow_links |= name == "dereference-recursive"
                elif name == "follow" and tool == "rg":
                    self.follow_links = True
                    self.clean = False
                elif name == "directories":
                    if not eq:
                        i += 1
                        val = args[i].value if i < len(args) else ""
                    self.recursive = val == "recurse"
                    self.clean = False
                elif name == "hidden":
                    self.hidden = True
                elif name == "unrestricted":
                    unrestricted += 1
                elif name in ("regexp", "file"):
                    has_pattern_flag = True
                    self.clean = False
                    i += 0 if eq else 1
                elif name in _NEUTRAL_LONG:
                    self.clean = False
                    has_include |= name == "include"
                    if not eq and name in _NEUTRAL_LONG_VALUE:
                        i += 1  # the value is the next argument, not a path
                elif name not in _NAMES_LONG:
                    # GNU grep accepts long-option abbreviations. Guessing an
                    # unknown option is nonrecursive would silently miss reads.
                    raise _Unresolved
                if name in _NAMES_ONLY:
                    self.names_only = True
                i += 1
                continue
            if arg.startswith("-") and len(arg) > 1:
                j = 1
                while j < len(arg):
                    ch = arg[j]
                    if ch in _VALUE_SHORT[tool]:
                        has_pattern_flag = has_pattern_flag or ch in "ef"
                        self.clean = False
                        if ch == "d" and tool == "grep":
                            val = arg[j + 1 :] or (
                                args[i + 1].value if i + 1 < len(args) else ""
                            )
                            self.recursive = self.recursive or val == "recurse"
                        if ch == "g" and tool == "rg":
                            val = arg[j + 1 :] or (
                                args[i + 1].value if i + 1 < len(args) else ""
                            )
                            if not val.startswith("!"):
                                raise _Unresolved
                            self.excludes.append(val[1:])
                        if j + 1 >= len(arg):
                            i += 1  # value is the next argument
                        break
                    if ch in "rR" and tool == "grep":
                        self.recursive = True
                        self.follow_links |= ch == "R"
                    if ch == "L" and tool == "rg":
                        self.follow_links = True
                    if ch == "." and tool == "rg":
                        self.hidden = True
                    if ch == "u":
                        unrestricted += 1
                    if ch in _NAMES_ONLY:
                        self.names_only = True
                    if ch not in _NAMES_SHORT[tool]:
                        self.clean = False
                    j += 1
                i += 1
                continue
            self.operands.append(args[i])
            i += 1
        if unrestricted >= 2:
            self.hidden = True
        if has_include and tool == "grep":
            # grep applies the last matching --include/--exclude, so a later
            # --include can re-include a file an --exclude seemed to drop.
            self.excludes = []
        if not has_pattern_flag and self.operands:
            # Shell expansion precedes option parsing: one unquoted pattern
            # word can become the pattern AND extra credential-file operands.
            if self.operands[0].globs:
                raise _Unresolved
            self.operands.pop(0)  # the pattern
        # An exclusion may only be honored if fnmatch agrees with grep/rg.
        # `[^e]` negates there but is a literal set here, so `.[^e]nv` would
        # look like it excludes .env while the tool still reads it. A backslash
        # inside a set differs the same way (`[\-z]` is not a range there).
        for pat in (*self.excludes, *self.exclude_dirs):
            if _bash_only_bracket(pat) or ("[" in pat and "\\" in pat):
                raise _Unresolved
        self.value_free = self.names_only and self.clean

    def excluded(self, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in self.excludes)


def _walk_reaches(root: str, search: _Search) -> bool:
    """Bounded walk: does *root* contain a non-excluded credential file?"""
    deadline = time.monotonic() + _WALK_MAX_SECONDS
    seen = 0
    for _dir, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [
            d
            for d in dirs
            if not any(fnmatch.fnmatch(d, p) for p in search.exclude_dirs)
            and (search.hidden or not d.startswith("."))
        ]
        # Do not follow links: a bounded walk cannot safely mirror cycles or
        # tool-specific dereferencing. Refuse rather than overlook a subtree.
        if search.follow_links and any(
            os.path.islink(os.path.join(_dir, d)) for d in dirs
        ):
            raise _Unresolved
        seen += len(files) + len(dirs)
        if seen > _WALK_MAX_ENTRIES or time.monotonic() > deadline:
            raise _Unresolved
        for name in files:
            if time.monotonic() > deadline:
                raise _Unresolved
            # grep -R / rg -L also open file links; --exclude and hidden-file
            # rules apply to the link's name, not the target's.
            is_cred = _CRED_NAME_RE.match(name) or (
                search.follow_links and _links_to_cred(os.path.join(_dir, name))
            )
            if is_cred and not search.excluded(name):
                # rg skips hidden files unless asked; grep -r does not.
                if search.hidden or not name.startswith("."):
                    return True
        if time.monotonic() > deadline:
            raise _Unresolved
    return False


def _operand_reaches(word: Word, cwd: str | None, search: _Search | None) -> bool:
    value = word.value
    # Python glob does not implement Bash brace expansion. Refuse it instead
    # of interpreting an empty glob result as proof that no file is reached.
    if any(f.kind == "unquoted" and "{" in f.text for f in word.fragments):
        raise _Unresolved
    if word.globs and any(
        f.kind != "unquoted" and any(ch in f.text for ch in "*?[]")
        for f in word.fragments
    ):
        # Flattening would reactivate quoted metacharacters in directory names.
        # Refuse mixed literal/pattern metacharacters rather than mis-glob them.
        raise _Unresolved
    if word.globs and _bash_only_bracket(value):
        # Bash negation, character classes, equivalence and collating symbols
        # do not share Python fnmatch semantics. Refuse rather than miss files.
        raise _Unresolved
    if word.expands:
        # An expanded recursive root cannot be walked from its source text.
        # Do not let an unknown directory become evidence of no credential.
        if search is not None and search.recursive:
            raise _Unresolved
        # Nonrecursive expanded paths remain outside the modeled boundary
        # unless they explicitly spell a credential name.
        return _mentions(word)
    # rg always opens explicitly supplied files, including shell-expanded globs;
    # its negative globs only filter descendants discovered by a directory walk.
    excluded = search.excluded if search and search.tool != "rg" else None
    literal = _is_cred_path(value) and not (excluded and excluded(_basename(word)))
    if literal:
        return True
    paths = [value]
    if word.globs or value.startswith("~"):
        paths = glob.glob(_resolve(value, cwd))
    for path in paths:
        # A relative name cannot be checked for links once cwd is unknown.
        alias = (
            cwd is not None or os.path.isabs(os.path.expanduser(path))
        ) and _links_to_cred(_resolve(path, cwd))
        if (alias or _is_cred_path(path)) and not (
            excluded and excluded(os.path.basename(path))
        ):
            return True
        if search is not None and search.recursive:
            full = _resolve(path, cwd)
            if not os.path.exists(full):
                raise _Unresolved
            if os.path.isdir(full) and _walk_reaches(full, search):
                return True
    return False


def _segment_reaches(name: str, args: list[Word], cwd: str | None) -> tuple[bool, bool]:
    """Return ``(reaches_credential_file, value_free_output)`` for a reader."""
    if name in _GREPS:
        search = _Search(name, args, cwd)
        operands = search.operands
        if not operands and search.recursive:
            operands = [_dot_word()]
        reached = any(_operand_reaches(w, cwd, search) for w in operands)
        return reached, search.value_free
    if name in _UNMODELED_SEARCHERS:
        # ag and ack search directories recursively by default; refuse until
        # their option and walk semantics are modeled.
        raise _Unresolved
    # Readers also take paths inside options/assignments (dd if=PATH,
    # diff --from-file=PATH). Preserve quoting when checking that suffix.
    operands = [w for w in args if not w.value.startswith("-")]
    operands.extend(_after_equals(w) for w in args if "=" in w.value)
    walk: _Search | None = None
    if name == "diff" and any(_is_recursive_diff_flag(w.value) for w in args):
        operands = _diff_operands(args)
        # `diff -r` opens every file under both trees and prints differing
        # lines (and whole one-sided files with -N). Walk it like `grep -r`,
        # ignoring -x/--exclude so an exclusion can never hide a credential.
        walk = _Search("grep", [], cwd)
        walk.recursive = walk.follow_links = True
    return any(_operand_reaches(w, cwd, walk) for w in operands), False


_DIFF_VALUE_SHORT = set("xXIUCFLWDS")
_DIFF_VALUE_LONG = (
    "exclude", "exclude-from", "ignore-matching-lines", "label", "width",
    "starting-file", "ifdef", "show-function-line", "from-file", "to-file",
)  # fmt: skip


def _diff_operands(args: list[Word]) -> list[Word]:
    """Paths of a recursive diff: option values (`-x '*.log'`) are not paths."""
    operands: list[Word] = []
    i = 0
    while i < len(args):
        arg = args[i].value
        if arg == "--":
            operands.extend(args[i + 1 :])
            break
        if arg.startswith("--"):
            name, eq, _ = arg[2:].partition("=")
            if name in ("from-file", "to-file"):
                # `--from-file=.env` or `--from-file .env`: diff opens that path.
                if eq:
                    operands.append(_after_equals(args[i]))
                elif i + 1 < len(args):
                    i += 1
                    operands.append(args[i])
            elif name in _DIFF_VALUE_LONG and not eq:
                i += 1  # the value is the next argument
        elif arg.startswith("-") and len(arg) > 1:
            for j, ch in enumerate(arg[1:], 1):
                if ch in _DIFF_VALUE_SHORT:
                    i += 0 if arg[j + 1 :] else 1  # attached value or next arg
                    break
        else:
            operands.append(args[i])
        i += 1
    return operands


def _is_recursive_diff_flag(arg: str) -> bool:
    if arg.startswith("--"):
        # GNU long options accept any unambiguous prefix (--rec, --recur...).
        return len(arg) > 4 and "--recursive".startswith(arg.split("=", 1)[0])
    return arg.startswith("-") and "r" in arg[1:]


def _after_equals(word: Word) -> Word:
    remaining = word.value.index("=") + 1
    fragments: list[Fragment] = []
    for fragment in word.fragments:
        if remaining >= len(fragment.text):
            remaining -= len(fragment.text)
        else:
            fragments.append(
                Fragment(fragment.kind, fragment.text[remaining:], fragment.expands)
            )
            remaining = 0
    return Word(tuple(fragments))


def _dot_word() -> Word:
    return Word((Fragment("unquoted", "."),))


def _segment_reason(
    words: tuple[Word, ...], cwd: str | None, reader_env: set[str]
) -> str | None:
    while words and words[0].value in _KEYWORDS and len(words[0].fragments) == 1:
        words = words[1:]
    lead = 0
    while lead < len(words) and _ASSIGNMENT_RE.match(words[lead].value):
        lead += 1
    if lead == len(words):
        return None
    head, args = words[lead], list(words[lead + 1 :])
    name = _basename(head)
    mentioned = any(_mentions(w) for w in (*words[:lead], *args))
    if name == "function":
        return UNSUPPORTED_REASON if mentioned else None
    if head.dynamic:
        if mentioned:
            return WRAPPER_REASON  # the head may word-split into another command
        if not (name in _READERS or name in _WRAPPERS or _INTERPRETER_RE.match(name)):
            return None
        # `~/bin/cat .e*`, `$HOME/bin/grep -r K .`: the basename names the
        # program, so glob and walk reach analysis must still run below.
    if name in _READERS:
        if "dotglob" in reader_env and any(w.globs for w in args):
            # Dotfiles are matched by `*` here; glob.glob cannot model that.
            return UNRESOLVED_REASON
        if (name in (_GREPS - {"rg"}) and "POSIXLY_CORRECT" in reader_env) or (
            name == "rg" and "RIPGREP_CONFIG_PATH" in reader_env
        ):
            return UNRESOLVED_REASON
        try:
            reached, value_free = _segment_reaches(name, args, cwd)
        except (_Unresolved, OSError):
            return UNRESOLVED_REASON
        return READ_REASON if reached and not value_free else None
    if name in _WRAPPERS or _INTERPRETER_RE.match(name):
        # Do not partially parse each wrapper's option/assignment grammar.
        # A known reader anywhere in its argv must run directly instead;
        # otherwise a prefix would bypass recursive and glob reach checks.
        if mentioned or any(_basename(w) in _READERS for w in args):
            return WRAPPER_REASON
    return None


def _next_cwd(words: tuple[Word, ...], cwd: str | None) -> str | None:
    """Invalidate cwd after a possible directory change.

    split_commands intentionally drops separators. A cd may be skipped by
    short-circuiting, fail, or run in a pipeline child; guessing its outcome
    would make a later relative walk fail open. Absolute roots still work.
    """
    # Conservatively include keyword/builtin prefixes and nested command text.
    # Even `echo cd` invalidates cwd: distinguishing shell grammar here would
    # duplicate a parser whose separators and execution outcomes we lack.
    if any(re.search(r"\b(?:cd|pushd|popd)\b", word.value) for word in words):
        return None
    return cwd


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
        if re.search(r"[*?\[]", rest):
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


def evaluate(
    command: str,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return a generic deny reason for *command*, or None to allow it."""
    here: str | None = cwd
    if not here:
        try:
            here = os.getcwd()
        except OSError:
            # Deleted cwd: relative walks cannot establish safe reach.
            here = None
    stripped = _strip_harmless_redirects(command)
    try:
        commands = split_commands(stripped)
    except Exception:
        # Unsupported syntax, or a tokenizer fault. Fail closed where a
        # credential file could be involved, or where a reader could reach one
        # without being named; other commands are out of scope.
        if re.search(r"\b(?:cd|pushd|popd)\b", command):
            here = None
        if _raw_mentions(command) or _unparseable_reader_risk(stripped, here):
            return UNSUPPORTED_REASON
        return None
    environ = os.environ if env is None else env
    reader_env = set()
    if "POSIXLY_CORRECT" in environ:
        reader_env.add("POSIXLY_CORRECT")
    if environ.get("RIPGREP_CONFIG_PATH"):
        reader_env.add("RIPGREP_CONFIG_PATH")
    # Bash imports both: `*` then matches dotfiles, which Python's glob skips.
    if environ.get("GLOBIGNORE") or "dotglob" in environ.get("BASHOPTS", ""):
        reader_env.add("dotglob")
    try:
        for words in commands:
            # Do not execute assignments or infer whether they ran/exported.
            # A mention taints later readers, even after an unset/empty value;
            # splitting environment setup and reads avoids this false positive.
            if _sets_reader_env(words):
                return READER_SETTING_REASON
            for variable in ("POSIXLY_CORRECT", "RIPGREP_CONFIG_PATH"):
                if any(variable in word.value for word in words):
                    reader_env.add(variable)
            if any("GLOBIGNORE" in w.value or "dotglob" in w.value for w in words):
                reader_env.add("dotglob")
            reason = _segment_reason(words, here, reader_env)
            if reason is not None:
                return reason
            here = _next_cwd(words, here)
    except Exception:
        return UNRESOLVED_REASON if _raw_mentions(command) else None
    return None
