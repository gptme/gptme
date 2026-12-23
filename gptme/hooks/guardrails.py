"""Deterministic pre-execution guardrail hook.

Provides a TOOL_CONFIRM hook that blocks clearly dangerous tool executions
before they reach the OS, independent of human review or model decisions.

Secret-path ``read`` calls are enforced at the central TOOL_EXECUTE_PRE seam
instead (``guardrail_pre_hook``): ``read`` is read-only and deliberately skips
``execute_with_confirmation()``, so the confirmation chain cannot see it, and
a pre-hook denial can block without ever prompting. Both hooks are registered
under the same name, so ``HOOK_ALLOWLIST`` and ``disable_hook("guardrails")``
apply to both.

This addresses the "confused deputy" problem for headless/autonomous gptme runs:
when ``auto_confirm`` or ``--no-confirm`` is used, there is no human in the
loop to catch dangerous commands. This hook inserts a deterministic layer
BELOW the model and ABOVE the OS that:

1. **Blocks destructive shell commands** — ``rm -rf /``, ``curl | bash``, etc.
2. **Blocks secret-path reads** — ``~/.ssh``, ``~/.aws``, ``.env``, ``*.pem``
   files, etc., from ``shell`` (cat/grep/less), ``read``, file tools, and
   ``rag_index``.
3. **Blocks obvious credential output** — shell xtrace, environment/state
   dumps, and sensitive variable expansions printed by echo/printf. Uses
   literal shell syntax, not a sandbox: arbitrary programs, dynamic command
   names and obfuscated expansions remain outside this policy. Quoted prose
   and non-executed heredoc data are not commands. ``printenv PATH/HOME/LANG``
   and other explicitly non-secret diagnostics are allowed; ``compgen -e``
   lists names only. Existing secret-path rules still apply independently.

**Modes** (set via ``GPTME_GUARDRAILS`` env var):
  ``shadow``  — log what would be blocked, return ``None`` (allow, fall through).
                This is the default — zero behavior change, fully observable.
  ``enforce`` — return ``ConfirmationResult.skip(reason)`` to block execution.
  ``off``     — return ``None`` always (hook is a no-op; disable fully).

**Priority** is 200 — higher than ``server_confirm`` (100) and ``cli_confirm``
(0), so the guardrail fires before any interactive prompt in server/CLI mode
and before ``auto_confirm`` in autonomous mode. In shadow mode the hook falls
through, so existing behavior is fully preserved.

Example usage in a plugin or gptme.toml::

    GPTME_GUARDRAILS=enforce gptme --no-confirm "rm -rf /"
    # → Tool execution skipped: Blocked by guardrail: Destructive file operations…

The ``GPTME_GUARDRAILS`` env var is intentionally a runtime knob so a single
installed hook implementation can run in shadow mode during evaluation and be
promoted to enforcement without changing code.

Hook types: TOOL_CONFIRM (priority 200) for the confirmation-gated tools, and
TOOL_EXECUTE_PRE (priority 200) for ``read``'s secret-path rule.
"""

import ast
import logging
import os
import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from ..message import Message
from ._policy_block import policy_block_message
from .confirm import ConfirmationResult
from .types import StopPropagation, ToolExecutePreData

if TYPE_CHECKING:
    from ..tools.base import ToolUse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Secret-path detection (for both shell and read tools)
# ---------------------------------------------------------------------------

# Sensitive home-relative directory prefixes (resolved against "~").
# If a tool reads a path under one of these, it's a secret-path access.
_SECRET_HOME_DIRS: tuple[str, ...] = (
    "~/.ssh",
    "~/.aws",
    "~/.gnupg",
    "~/.pgp",
    "~/.kube",
    "~/.docker",
    "~/.config/gcloud",
    "~/.azure",
    "~/.netrc",
    "~/.npmrc",
    "~/.pypirc",
    "~/.git-credentials",
    "~/.config/gptme/config.toml",
    "~/.config/gptme/config.local.toml",
    "~/.config/gptme",
)

# Absolute path prefixes that are always sensitive.
_SECRET_ABS_PREFIXES: tuple[str, ...] = (
    "/etc/shadow",
    "/etc/passwd",
    "/etc/sudoers",
    "/root/",
    "/proc/",
    "/sys/",
    "/boot/",
    "/etc/ssh/",
)

# File extension patterns that typically contain secrets.
_SECRET_EXTENSIONS: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".pkcs12",
    ".id_rsa",
    ".id_ecdsa",
    ".id_ed25519",
    ".keystore",
)


def _normalize_path_token(path: str) -> str:
    """Expand ``~``, ``$HOME``, ``${HOME}``, and env vars; collapse no-op separators.

    Shell commands reach this scanner *before* the shell expands them, so a
    literal ``$HOME/.ssh/id_rsa`` token must be treated as the same path as
    ``~/.ssh/id_rsa``. ``os.path.expandvars`` is not sufficient on its own:
    it is a no-op when ``HOME`` is unset, so we also rewrite the two common
    spellings against ``Path.home()``.
    """
    token = path.strip().strip("'\"")
    home = str(Path.home())
    if token.startswith("${HOME}"):
        token = home + token[len("${HOME}") :]
    elif token.startswith("$HOME"):
        token = home + token[len("$HOME") :]
    token = os.path.expandvars(token)
    token = os.path.expanduser(token)
    while "//" in token:
        token = token.replace("//", "/")
    while "/./" in token:
        token = token.replace("/./", "/")
    return token


def _path_has_prefix(path: str, prefix: str) -> bool:
    """True if ``path`` is ``prefix`` or a descendant, not a sibling.

    ``~/.ssh-backup`` must not match ``~/.ssh``; ``~/.ssh/id_rsa`` must.
    """
    # Case-folded: case-insensitive filesystems (macOS, Windows) map
    # ``~/.SSH/config`` to ``~/.ssh/config``.
    path, prefix = path.casefold(), prefix.rstrip("/").casefold()
    return path == prefix or path.startswith(prefix + "/")


def _path_spellings(expanded: str, workspace: Path | None = None) -> list[str]:
    """Literal spelling plus its ``..``-collapsed, tool-cwd-anchored form.

    The prefix rules below match text, so ``~/work/../.ssh/config`` and a
    relative ``.ssh/config`` slip past a literal comparison. Symlink targets
    are not resolved here: :func:`_links_to_secret` does that for literal shell
    operands, and the reader-reach scan does it for glob matches.
    Metacharacters may be literal filename characters after shell quoting
    (``work$/../.ssh/config``), including operands of arbitrary programs that
    the reader-reach analysis does not inspect. Check the collapsed spelling
    too; this does not evaluate substitutions or resolve symlinks.
    """
    if not expanded:
        return [expanded]
    try:
        anchored = os.path.abspath(
            os.path.join(workspace, expanded) if workspace is not None else expanded
        )
    except (OSError, ValueError):
        return [expanded]
    return [expanded] if anchored == expanded else [expanded, anchored]


_ENV_TEMPLATE_SUFFIXES = (".example", ".sample", ".template", ".dist")
_ENV_TEMPLATE_WORDS = frozenset({"example", "sample", "template", "dist"})


def _is_secret_path(path: str, workspace: Path | None = None) -> bool:
    """Return True if ``path`` looks like it leads to a secret/credential file.

    ``workspace`` is both the anchor for a relative ``path`` and the directory
    exempted from broad system prefixes (see :func:`_is_secret_spelling`).
    """
    expanded = _normalize_path_token(path)
    exempt = str(workspace) if workspace is not None else None
    return any(
        _is_secret_spelling(s, exempt) for s in _path_spellings(expanded, workspace)
    )


def _is_secret_spelling(expanded: str, exempt_under: str | None = None) -> bool:
    for secret_dir in _SECRET_HOME_DIRS:
        if _path_has_prefix(expanded, _normalize_path_token(secret_dir)):
            return True

    for prefix in _SECRET_ABS_PREFIXES:
        normalized = _normalize_path_token(prefix)
        if not _path_has_prefix(expanded, normalized):
            continue
        # ``exempt_under`` is the workspace the tool operates in. Only the
        # user's own home directory is exempt: a container running as root has
        # HOME=/root, so its workspace lives under the broad ``/root/`` prefix
        # and would otherwise have every file blocked. Do NOT exempt other
        # system prefixes (``/proc``, ``/sys``, ``/etc/ssh``, ``/boot``): the
        # agent controls its cwd, so ``cd /proc`` would otherwise make
        # ``/proc/self/environ`` readable in enforce mode. The enumerated
        # credential directories above still apply either way.
        home = _normalize_path_token("~")
        if (
            exempt_under
            and _path_has_prefix(expanded, exempt_under)
            and normalized.rstrip("/").casefold() == home.rstrip("/").casefold()
        ):
            continue
        return True

    # Check for secret file extensions (basename only to avoid false positives)
    basename = Path(expanded).name.lower()
    for ext in _SECRET_EXTENSIONS:
        if basename.endswith(ext):
            return True
    # Common literal filenames without extensions
    if basename in ("id_rsa", "id_ecdsa", "id_ed25519", "id_dsa", "credentials"):
        return True

    # .env and its environment variants (.env.production, .env.test.local,
    # prod.env.local, app.env.bak, ...), but not .envrc or templates such as
    # .env.example and .env.production.example. The template exemption is scoped
    # to this branch so it cannot mask a non-.env name that happens to end in a
    # template suffix. A `.env` token counts at any dot-separated position, so
    # named variants (prod.env), dash/underscore markers (.env-staging,
    # .env_local) and environment suffixes after a name (prod.env.local) match.
    if basename.endswith(".env") or any(
        marker in basename for marker in (".env.", ".env-", ".env_")
    ):
        # Templates are exempt whether the marker is dot-, dash- or
        # underscore-separated: .env.example, .env-example and .env_sample are
        # all checked-in placeholders, not live secrets.
        return re.split(r"[._-]", basename)[-1] not in _ENV_TEMPLATE_WORDS
    return False


def _is_secret_target(literal: str, exempt_under: str | None = None) -> bool:
    """True if an absolute tool target, or the file it resolves to, is secret.

    Unlike shell text, a file tool's target is one concrete path, so its
    symlinks are resolved: an in-workspace link to ``~/.ssh/id_rsa`` is the key.
    ``exempt_under`` is the tool's workspace, exempted from broad system
    prefixes (see :func:`_is_secret_spelling`).
    """
    if _is_secret_spelling(literal, exempt_under):
        return True
    try:
        resolved = os.path.realpath(literal)
    except (OSError, ValueError):
        return False
    return resolved != literal and _is_secret_spelling(resolved, exempt_under)


# These link into /proc, which the broad secret prefixes would otherwise block.
_DEV_STREAM_LINKS = ("/dev/stdin", "/dev/stdout", "/dev/stderr", "/dev/fd")


def _links_to_secret(operand: str, workspace: Path | None = None) -> bool:
    """True if a literal shell operand leads through a symlink to a secret file.

    Only the resolved target is judged here; the operand's own spelling is the
    caller's job. The broad ``/root/`` prefix is not applied to targets inside
    the user's own home, so ``.venv/bin/python`` linking into ``~/.local`` still
    runs as root. Credential directories and file names always apply.

    Globs and substitutions are not evaluated here. Glob matches are resolved by
    :func:`._secret_reach.find_secret_reach`; substitution output is not. The
    standard stream aliases are skipped (see :data:`_DEV_STREAM_LINKS`).
    """
    # A quoted operand is opened exactly as written (trailing spaces, a literal
    # ``$``); an unquoted one is expanded first. Check both spellings.
    return any(
        _spelling_links_to_secret(spelling, workspace)
        for spelling in {operand, _normalize_path_token(operand)}
        if spelling
    )


def _spelling_links_to_secret(spelling: str, workspace: Path | None) -> bool:
    from ..util.workspace import current_workspace

    try:
        # Resolve the workspace first, so a link on the way to it does not make
        # every word look linked.
        base = os.path.realpath(workspace or current_workspace())
        anchored = os.path.join(base, spelling)
        spelled = os.path.abspath(anchored)
        if any(_path_has_prefix(spelled, alias) for alias in _DEV_STREAM_LINKS):
            return False
        resolved = os.path.realpath(anchored)
        if resolved == spelled:
            return False  # no link on the path
    except (OSError, ValueError):
        return False
    return _is_secret_spelling(resolved, exempt_under=str(Path.home()))


def _shell_words(tokens: list[str]) -> Iterator[tuple[str, bool, bool]]:
    """Yield each word, whether it is an operand, and whether it follows an option.

    A word following ``--`` or a redirect is a file name even if it starts with a
    dash. Redirects (including their fd and target) do not consume an option's
    value. Words still wrapped in backticks are also yielded without them.
    """
    options_ended = redirected = after_option = False
    for index, word in enumerate(tokens):
        is_operand = options_ended or redirected
        follows_option = after_option
        if word and set(word) <= set(";&|()<>"):
            # Still yielded below: a quoted file name looks like this too.
            redirected = "<" in word or ">" in word
            options_ended = options_ended and redirected
            if not redirected:
                after_option = False
        else:
            # shlex splits `2>/dev/null` into `2`, `>`, `/dev/null`.
            is_fd = (
                word.isdecimal()
                and index + 1 < len(tokens)
                and bool(re.fullmatch(r"[<>][<>&|]*", tokens[index + 1]))
            )
            if not redirected and not is_fd:
                # The unmatched-quote fallback retains surrounding quotes.
                # Track options using the same spelling as the path scan below.
                token = word.strip("'\"")
                after_option = (
                    token.startswith("-") and "=" not in token and token != "--"
                )
            redirected = False
            options_ended = options_ended or word == "--"
        for spelling in dict.fromkeys((word, word.strip("`"))):
            if spelling:
                yield spelling, is_operand, follows_option


# `$(< file)` and `` `< file` `` read a file without a command word. Inside a
# double-quoted string the whole substitution is one shell word, so the token
# scan below never sees the path as its own operand.
_SUBSTITUTION_READ = re.compile(
    r"(?:\$\(|`)\s*<\s*((?:\"[^\"]*\"|'[^']*'|[^\s)`\"'])+)"
)


def _substitution_read_secret(cmd: str, workspace: Path | None) -> str | None:
    import shlex

    for match in _SUBSTITUTION_READ.finditer(cmd):
        operand = match.group(1)
        try:
            token = shlex.split(operand)[0]
        except (ValueError, IndexError):
            token = operand.strip("'\"")
        if _is_secret_path(token, workspace) or _links_to_secret(token, workspace):
            return operand
    return None


_SHORT_CLUSTER = re.compile(r"-[A-Za-z0-9]+(-.+)\Z", re.DOTALL)


def _find_secret_path_in_cmd(cmd: str, workspace: Path | None = None) -> str | None:
    """Return the first token in ``cmd`` that looks like a secret path, or None."""
    import shlex

    if read := _substitution_read_secret(cmd, workspace):
        return read

    try:
        # punctuation_chars splits shell operators glued to a word, so
        # `cd ~/.config/gptme;` yields the path rather than `~/.config/gptme;`.
        lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        # Match shlex.split's comments=False; a word-internal # is literal in shell.
        lexer.commenters = ""
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        # Unmatched quotes etc. — check both readings: whitespace words, which
        # keep a quoted name like 'a;b' whole, then words with operators split
        # off, as the lexer above does.
        split = re.findall(r"[;&|<>()]+|[^\s;&|<>()]+", cmd)
        tokens = [*cmd.split(), ";", *split]
        # Recover shell quoting on each complete fallback word. Unlike strip,
        # shlex preserves literal quote characters inside a quoted filename.
        for index, word in enumerate(tokens):
            try:
                words = shlex.split(word)
            except ValueError:
                continue
            if len(words) == 1:
                tokens[index] = words[0]

    for operand, is_operand, after_option in _shell_words(tokens):
        token = operand.strip("'\"")
        # Option flags: check a value carried after '='
        # (`python script.py --aws_key=~/.aws/credentials`).
        if token.startswith("-"):
            if "=" in token:
                value = token.split("=", 1)[1].strip("'\"")
                if value and _is_secret_path(value, workspace):
                    return value
                linked = operand.split("=", 1)[1]
                if _links_to_secret(linked, workspace):
                    return linked
            # A short option can carry a dash-named value without a separator
            # (`ssh -F-notes`, `xargs -a-notes`), including after other
            # switches in a cluster (`xargs -ra-notes`, `tar -xf-notes`).
            # Each dash after the leading alphanumerics starts a candidate;
            # `-la` has none, so it never becomes an unrelated file name `a`.
            # Consecutive switches (`-ab-c`) still check `-c`: fail closed.
            # Checked even after the '=' split above: the file name itself can
            # contain '=' (`xargs -ra-notes=backup`).
            if not is_operand and (cluster := _SHORT_CLUSTER.match(operand)):
                linked = cluster.group(1)
                if _links_to_secret(linked, workspace):
                    return linked
            # After `--` or a redirect, a leading dash is part of a file name.
            if not is_operand:
                # A separate option value can name a file
                # (`openssl base64 -in -notes`). `ls -notes` is a flag
                # cluster, so only a word after an option is checked.
                if after_option and _links_to_secret(operand, workspace):
                    return operand
                continue
        # A bare name can be a link too (`cat notes.txt`), so check links
        # before the path-shape heuristic below.
        if _links_to_secret(operand, workspace):
            return operand
        # Skip command names (heuristic: no path separators and no home marker)
        if (
            "/" not in token
            and "~" not in token
            and "$HOME" not in token
            and "${HOME}" not in token
            and not token.startswith(".")
        ):
            continue
        if _is_secret_path(token, workspace):
            return token

    from ..util.workspace import current_workspace
    from ._secret_reach import find_secret_reach

    try:
        base = workspace or current_workspace()
    except OSError:
        base = None  # the process cwd was removed; keep the lexical scan
    return find_secret_reach(
        cmd,
        _is_secret_path,
        _normalize_path_token,
        links_to_secret=lambda path: _spelling_links_to_secret(path, base),
        workspace=base,
    )


def _read_paths_from_tool_use(tool_use: "ToolUse") -> list[str]:
    """Extract read-tool paths from the production ToolUse layout.

    Markdown ``read <path>`` stores the path in ``args``; native/tool-format
    calls store it in ``kwargs["path"]``; a markdown code-block may list one
    path per line in ``content``. Tests that stuff the path into ``content``
    still work as the last fallback.
    """
    kwargs = getattr(tool_use, "kwargs", None)
    if kwargs and kwargs.get("path"):
        return [kwargs["path"]]
    args = getattr(tool_use, "args", None)
    if args:
        return [" ".join(args)]
    content = (getattr(tool_use, "content", None) or "").strip()
    if content:
        return [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return []


def _read_secret_path_reason(
    tool_use: "ToolUse",
    preview: str | None = None,
) -> str | None:
    """Return the block reason if a ``read`` call references a secret path.

    Shared by the TOOL_CONFIRM hook (for callers that do route ``read``
    through the confirmation chain) and the TOOL_EXECUTE_PRE seam, so the two
    cannot drift apart.

    A relative target is anchored exactly where ``read`` resolves it: the
    configured read root if set, otherwise the live session workspace
    (``resolve_in_workspace``), which follows a CLI ``cd``. The workspace a
    caller passes to ``ToolUse.execute`` is the initial session workspace, not
    the live one, so it is not used as the anchor.
    """
    path_candidates = _read_paths_from_tool_use(tool_use)
    if preview:
        path_candidates = path_candidates or [
            line.strip()
            for line in preview.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    from ..tools.read import _configured_read_root
    from ..util.workspace import current_workspace

    for path_arg in path_candidates:
        # read expands ~, not shell variables or substitutions. Check its
        # literal spelling too: work$/../.ssh/config still reaches ~/.ssh.
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            read_root, _ = _configured_read_root()
            base = read_root if read_root is not None else current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Keep symlink/.. ordering: collapsing .. before realpath can
            # check a different file than read's Path.resolve() opens.
        except (OSError, ValueError, RuntimeError):
            # A bad relative operand must not hide a later absolute secret
            # in a batch (e.g. when the process cwd has been deleted).
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: read tool references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _patch_many_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if a ``patch_many`` call writes a secret path.

    Uses the tool's public targets accessor, so the paths checked are exactly
    the ones the call would write, whichever of the three input shapes it uses.
    """
    from ..tools.base import ToolUse
    from ..tools.patch_many import get_patch_many_targets

    # execute_with_confirmation previews the canonical editable payload. MCP
    # previews serialized kwargs instead; in that case inspect the actual call.
    if preview is not None and preview.lstrip().startswith("=== PATH: "):
        tool_use = ToolUse("patch_many", [], preview)
    for resolve_symlinks in (False, True):
        for path, _ in (
            get_patch_many_targets(tool_use, resolve_symlinks=resolve_symlinks) or []
        ):
            if _is_secret_path(str(path)):
                return (
                    f"Secret path access blocked: patch_many writes {str(path)!r}. "
                    "Use a dedicated secrets manager or explicit user approval."
                )
    return None


# Tools whose target is a single path argument (see ``tools.base.get_path``).
_FILE_PATH_TOOLS: tuple[str, ...] = (
    "save",
    "append",
    "patch",
    "morph",
    "hashline_edit",
)

# ipython helper confirmation rewrites a ``rag_index(...)`` cell as tool="rag"
# with the cell as content. Native function-subtoolspec calls use rag.rag_index.
_RAG_INDEX_TOOLS: tuple[str, ...] = (
    "rag",
    "rag.rag_index",
)


def _file_tool_paths(tool_use: "ToolUse") -> list[str]:
    """Every spelling of the target a save/append/patch/morph call may write."""
    candidates: list[str] = []
    kwargs = getattr(tool_use, "kwargs", None) or {}
    if kwargs.get("path"):
        candidates.append(str(kwargs["path"]))
    args = getattr(tool_use, "args", None)
    if args:
        fn = " ".join(args)
        if fn.startswith(("save ", "append ", "patch ")):
            fn = fn.split(" ", 1)[1]
        candidates.append(fn)
    return [c for c in candidates if c.strip()]


def _file_tool_secret_path_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a file tool targets a secret path.

    Checked before the tool runs: ``patch`` reads the file and ``morph``
    uploads it before any confirmation, so a later check would be too late.

    A relative target is anchored at the live session workspace, which is
    exactly what these tools use (``resolve_in_workspace``) and which follows
    a CLI ``cd``. The workspace a caller passes to ``ToolUse.execute`` is the
    initial session workspace, not the live one, so it is not used here.
    """
    from ..util.workspace import current_workspace

    for path_arg in _file_tool_paths(tool_use):
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
            # Do not abspath/normpath here: realpath must follow symlinks
            # before interpreting .., just like resolve_in_workspace().
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: {tool_use.tool} targets {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


def _rag_index_call_paths(code: str) -> tuple[list[str], bool] | None:
    """Return ``(literal_paths, has_non_literal)`` if *code* is a rag_index call.

    Matches the confirmation payload ipython builds for a registered helper: a
    single call statement. Every path argument is classified rather than
    filtered, so a call shape the parser does not understand cannot silently
    skip the check — callers must treat ``has_non_literal`` as unverifiable
    rather than as "no paths to check".
    """
    if not code.strip():
        return None
    try:
        body = ast.parse(code.strip(), mode="exec").body
    except SyntaxError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return None
    if name != "rag_index":
        return None
    literals: list[str] = []
    non_literal = False
    # ``*paths`` is the only path parameter; ``path``/``paths`` keywords are
    # accepted defensively so a signature change cannot reopen the gap.
    values = list(call.args) + [
        kw.value for kw in call.keywords if kw.arg in ("path", "paths")
    ]
    for arg in values:
        elements: list[ast.expr] = [arg]
        if isinstance(arg, ast.Starred):
            inner = arg.value
            if isinstance(inner, (ast.List, ast.Tuple)):
                elements = list(inner.elts)
            else:
                non_literal = True
                continue
        for element in elements:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                literals.append(element.value)
            else:
                non_literal = True
    return literals, non_literal


def _rag_index_paths(
    tool_use: "ToolUse", preview: str | None = None
) -> tuple[list[str], bool]:
    """Collect the paths a ``rag_index`` call would index.

    Returns ``(paths, unverifiable)``. ``rag_index()`` with no paths indexes
    ``"."`` (see ``tools.rag.rag_index``); that default applies only to an
    actual index call, never to ``rag_search`` and friends.
    """
    paths: list[str] = []
    unverifiable = False
    code = (getattr(tool_use, "content", None) or preview or "").strip()
    parsed = _rag_index_call_paths(code)
    if parsed is not None:
        literals, unverifiable = parsed
        paths.extend(literals)
    kwargs = getattr(tool_use, "kwargs", None) or {}
    for key in ("path", "paths"):
        value = kwargs.get(key)
        if not value:
            continue
        if isinstance(value, str):
            paths.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str):
                    paths.append(item)
                else:
                    unverifiable = True
        else:
            unverifiable = True
    # Native rag.rag_index puts the indexed paths in args.
    native = getattr(tool_use, "tool", None) == "rag.rag_index"
    if native:
        for arg in getattr(tool_use, "args", None) or []:
            if isinstance(arg, str) and arg.strip():
                paths.append(arg)
            elif arg:
                unverifiable = True
    if not paths and not unverifiable and (parsed is not None or native):
        paths.append(".")
    return paths, unverifiable


def _rag_index_secret_path_reason(
    tool_use: "ToolUse", preview: str | None = None
) -> str | None:
    """Return the block reason if ``rag_index`` would read a secret path.

    ipython confirmation rewrites a ``rag_index(...)`` cell as ``tool="rag"``
    with the cell as content, so --no-confirm + enforce still sees the call.
    ``rag_search`` / ``rag_status`` / ``rag_index_conversations`` are not
    this check; they do not take source paths to index.

    A path argument that is not a literal cannot be verified, so enforce mode
    refuses it instead of letting a dynamic expression (f-string, concatenation,
    starred variable) index an unchecked directory.
    """
    from ..util.workspace import current_workspace

    paths, unverifiable = _rag_index_paths(tool_use, preview)
    if unverifiable:
        return (
            "rag_index target is not a literal path, so guardrails cannot "
            "verify it in enforce mode. Pass an explicit path or get user approval."
        )
    for path_arg in paths:
        literal = os.path.expanduser(path_arg)
        base: Path | None = None
        try:
            base = current_workspace()
            if not os.path.isabs(literal):
                literal = os.path.join(base, literal)
        except (OSError, ValueError, RuntimeError):
            base = None
        exempt = str(base) if base is not None else None
        if _is_secret_path(path_arg, base) or _is_secret_target(literal, exempt):
            return (
                f"Secret path access blocked: rag_index references {path_arg!r}. "
                "Use a dedicated secrets manager or explicit user approval."
            )
    return None


# Cell/line magics whose body is Python, so it gets the literal rules; every
# other magic (``%cat``, ``%sx``, ``%%bash``, ``%%writefile``, ...) takes
# shell-style operands and gets the ``shell`` tool's rules.
_IPYTHON_PYTHON_MAGICS = frozenset(
    {"time", "timeit", "prun", "capture", "debug", "pdb", "memit", "lprun"}
)
# Cell magics whose body is data (written to a file, or only rendered): only the
# line (a path) is checked.
_IPYTHON_DATA_MAGICS = frozenset(
    {"writefile", "file", "markdown", "html", "latex", "svg", "js", "javascript"}
)
_IPYTHON_SHELL_CALLS = frozenset({"system", "getoutput", "system_raw", "system_piped"})
# Cell magics that run their body with a Python interpreter in a subprocess
# (``%%python3``, ``%%script python3``): the body is Python, so it gets the
# literal rules rather than the shell's command-name skip.
_IPYTHON_PYTHON_INTERPRETERS = re.compile(r"^pypy\d*$|^python[\d.]*$")
# Cell magics (or ``%%script`` interpreters) whose body is shell: it gets only
# the shell rules. Parsing it as Python too would read ``key="example.key"`` as
# a string literal naming a secret.
_IPYTHON_SHELL_INTERPRETERS = frozenset(
    {"sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "fish"}
)
# Calls whose first string argument is handed to a shell (or run as a command
# line): ``os.system("cat ~/.netrc")``. The string is one token to the literal
# rules, so ``~`` is not expanded and the path is never seen.
_PYTHON_SHELL_CALLS = {
    "os": frozenset({"system", "popen"}),
    "subprocess": frozenset(
        {
            "run",
            "call",
            "check_call",
            "check_output",
            "Popen",
            "getoutput",
            "getstatusoutput",
        }
    ),
}
# Keyword spellings of the command a ``_PYTHON_SHELL_CALLS`` runner executes.
_PYTHON_SHELL_CALL_KEYWORDS = frozenset({"args", "command", "cmd"})
# ``-n 1``, ``-s cumulative``, ``-T out.txt``: a flag and an optional plain value.
_IPYTHON_MAGIC_OPTIONS = re.compile(
    r"^(?:\s*-\w+(?:\s+[^\s'\"()\[\]{}=-][^\s'\"()\[\]{}=]*(?=\s))?)+\s*"
)
_QUOTED = re.compile(r"""(['\"])(.+?)\1""")


def _str_args(call: ast.Call) -> list[str]:
    return [
        a.value
        for a in call.args
        if isinstance(a, ast.Constant) and isinstance(a.value, str)
    ]


def _is_get_ipython_method(func: ast.expr) -> bool:
    """Whether ``func`` is ``get_ipython().<attr>``."""
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == "get_ipython"
    )


# IPython's magic runners and their parameter names, in call order.
_IPYTHON_MAGIC_RUNNERS = {
    "run_line_magic": ("magic_name", "line"),
    "run_cell_magic": ("magic_name", "line", "cell"),
}


def _magic_runner_bound(call: ast.Call, func: ast.Attribute) -> dict[str, ast.expr]:
    """Arguments of ``<x>.run_line_magic``/``run_cell_magic`` by parameter name,
    whether passed by position or keyword."""
    params = _IPYTHON_MAGIC_RUNNERS[func.attr]
    bound: dict[str, ast.expr] = dict(zip(params, call.args))
    bound.update({k.arg: k.value for k in call.keywords if k.arg in params})
    return bound


def _magic_runner_args(call: ast.Call, func: ast.Attribute) -> list[str]:
    """Literal arguments of ``<x>.run_line_magic``/``run_cell_magic``, by position
    or keyword; empty unless every parameter is a string literal."""
    params = _IPYTHON_MAGIC_RUNNERS[func.attr]
    bound = _magic_runner_bound(call, func)
    texts: list[str] = []
    for name in params:
        node = bound.get(name)
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return []
        texts.append(node.value)
    return texts


def _python_shell_call_text(call: ast.Call) -> str | None:
    """The shell text of ``os.system("...")``-style calls, if it is a literal."""
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    module = func.value.id if isinstance(func.value, ast.Name) else None
    # ``ip = get_ipython(); ip.system(...)``: IPython's shell runners on any
    # reference to the shell, and the ``os``/``subprocess`` command runners.
    if not (
        func.attr in _IPYTHON_SHELL_CALLS
        or func.attr in _PYTHON_SHELL_CALLS.get(module or "", ())
    ):
        return None
    if call.args:
        # A positional argument wins, because that is the one the call binds.
        return _literal_command(call.args[0])
    # The same command is often spelled as a keyword: ``subprocess.run(
    # args="cat ~/.netrc", shell=True)``, ``os.system(command=...)``,
    # ``subprocess.getoutput(cmd=...)``.
    for keyword in call.keywords:
        if keyword.arg in _PYTHON_SHELL_CALL_KEYWORDS:
            return _literal_command(keyword.value)
    return None


def _literal_command(node: ast.expr) -> str | None:
    """A command given as a string, or as a list/tuple of strings
    (``subprocess.run(["sh", "-c", "cat ~/.netrc"])``), joined by spaces."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, (ast.List, ast.Tuple)):
        parts = [
            e.value
            for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
        return " ".join(parts) if parts else None
    return None


def _ipython_magic_block_reason(
    call: ast.Call, workspace: Path | None, depth: int
) -> str | None:
    """Reason for an IPython-transformed ``get_ipython().<call>(...)`` node,
    or for a Python call that hands a literal string to a shell."""
    func = call.func
    # ``ip = get_ipython(); ip.run_cell_magic(...)``: the magic runners on any
    # reference to the shell, as for ``ip.system_raw`` below.
    is_magic_runner = (
        isinstance(func, ast.Attribute) and func.attr in _IPYTHON_MAGIC_RUNNERS
    )
    if not (
        isinstance(func, ast.Attribute)
        and (_is_get_ipython_method(func) or is_magic_runner)
    ):
        text = _python_shell_call_text(call)
        if text is None or not text.strip():
            return None
        return _shell_text_block_reason(
            text, "ipython shell command", workspace, workspace
        )
    args = _magic_runner_args(call, func) if is_magic_runner else _str_args(call)
    if not args and func.attr in _IPYTHON_SHELL_CALLS:
        # ``get_ipython().system(cmd="...")``: the keyword spelling of the command.
        shell_text = _python_shell_call_text(call)
        args = [shell_text] if shell_text is not None else []
    texts: list[str] = []
    nested: list[str] = []
    if func.attr in _IPYTHON_SHELL_CALLS and args:
        texts = args[:1]  # ``!cmd`` and ``x = !cmd``
    elif func.attr == "run_line_magic" and len(args) == 2:
        name, line = args
        if name in _IPYTHON_PYTHON_MAGICS:
            # Drop magic options (``%timeit -n 1 -r 3 expr``): not Python.
            nested = [_IPYTHON_MAGIC_OPTIONS.sub("", line)]
            reason = _quoted_secret_reason(line, workspace)
            if reason is not None:
                return reason
        elif name in ("sx", "system"):
            texts = [line]
        else:
            texts = [f"{name} {line}"]  # ``%cat``-style aliases, ``%run``, ``%load``
    elif func.attr == "run_cell_magic" and len(args) == 3:
        name, line, body = args
        interpreter = line.split()[0] if name == "script" and line.split() else name
        if name in _IPYTHON_PYTHON_MAGICS or _IPYTHON_PYTHON_INTERPRETERS.match(
            interpreter.rsplit("/", 1)[-1]
        ):
            nested = [body]
            if name in _IPYTHON_PYTHON_MAGICS:
                # ``%%timeit -n1 setup``: the line is options plus setup code.
                nested.append(_IPYTHON_MAGIC_OPTIONS.sub("", line))
                reason = _quoted_secret_reason(line, workspace)
                if reason is not None:
                    return reason
        else:
            parts = (line,) if name in _IPYTHON_DATA_MAGICS else (line, body)
            texts = [t for t in parts if t.strip()]
            if (
                name not in _IPYTHON_DATA_MAGICS
                and interpreter.rsplit("/", 1)[-1] not in _IPYTHON_SHELL_INTERPRETERS
            ):
                # ``%%script --bg python3``, ``%%script /usr/bin/env python3``,
                # ``%%script ipython``: an interpreter we cannot name from the
                # line still runs a Python body. A known shell is skipped: its
                # body can parse as Python (``key="example.key"``) and match.
                nested = [body]
    for text in texts:
        reason = _shell_text_block_reason(
            # IPython escapes run in the process's cwd, not the shell tool's.
            text,
            "ipython shell escape",
            workspace,
            workspace,
        )
        if reason is not None:
            return reason
    for text in nested:
        reason = _ipython_secret_path_reason(text, workspace, depth + 1)
        if reason is not None:
            return reason
    return None


def _ipython_secret_path_reason(
    code: str, workspace: Path | None = None, depth: int = 0
) -> str | None:
    """Return the block reason if an ``ipython`` cell names a secret path.

    Like the other rules here this is a literal-input policy, not a sandbox:
    it catches a string literal that is a secret path (``open("~/.ssh/id_rsa")``)
    and the IPython escapes that run a shell or a magic (``!cmd``, ``x = !cmd``,
    ``%cat path``, ``%%bash``), which get the ``shell`` tool's rules. A path
    built at runtime is out of reach, as it is for shell text.

    The cell is first run through IPython's own input transformer, so escapes
    are recognised by its tokenizer (a ``!`` inside a string is just text) and
    the result is valid Python for ``ast``.
    """
    if depth > 3:
        # ``%%capture`` nested past the limit: unverifiable, so not allowed.
        return (
            "Secret path access blocked: ipython cell magics nested too deeply "
            "to check. Split the cell."
        )
    try:
        from IPython.core.inputtransformer2 import TransformerManager
    except ImportError:
        return None  # the ipython tool cannot run without IPython
    if workspace is None:
        from ..util.workspace import current_workspace

        # Where the cell's relative paths resolve; the home-prefix exemption for a
        # root container (HOME=/root) needs it, as in the rag_index rule.
        try:
            workspace = current_workspace()
        except (OSError, ValueError, RuntimeError):
            workspace = None
    try:
        tree = ast.parse(TransformerManager().transform_cell(code))
    except (SyntaxError, ValueError):
        return None  # the cell fails before it can read anything
    # Bodies of data magics (``%%writefile``) are file content, not paths.
    data_bodies: set[int] = set()
    # ``ip = get_ipython()``: names bound to IPython's shell in this cell.
    shell_names = {
        target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "get_ipython"
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        # IPython's own runner, directly or through a name bound to it, by
        # position or keyword. Another object's method is ordinary code.
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run_cell_magic"
            and (
                _is_get_ipython_method(node.func)
                or (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in shell_names
                )
            )
        ):
            continue
        bound = _magic_runner_bound(node, node.func)
        name, cell = bound.get("magic_name"), bound.get("cell")
        if (
            cell is not None
            and isinstance(name, ast.Constant)
            and name.value in _IPYTHON_DATA_MAGICS
        ):
            data_bodies.add(id(cell))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            reason = _ipython_magic_block_reason(node, workspace, depth)
            if reason is not None:
                return reason
        if not (
            isinstance(node, ast.Constant)
            and id(node) not in data_bodies
            and isinstance(node.value, (str, bytes))
        ):
            continue
        # ``open(b".env")``: the file APIs accept bytes paths too.
        text = (
            node.value.decode("utf-8", "replace")
            if isinstance(node.value, bytes)
            else node.value
        )
        if (
            text.strip()
            and "\n" not in text
            # Long prose is not a path; a short name may contain spaces
            # ("production secrets.env"), and a longer path has a separator.
            and ("/" in text or len(text.split()) <= 3)
            and _is_secret_path(text, workspace)
        ):
            return _secret_literal_reason(text)
    return None


def _quoted_secret_reason(line: str, workspace: Path | None) -> str | None:
    """Check the quoted strings of a magic's line directly.

    Options we cannot strip make the line unparseable; this keeps that from
    hiding a literal path.
    """
    for _, text in _QUOTED.findall(line):
        if _is_secret_path(text, workspace):
            return _secret_literal_reason(text)
    return None


def _secret_literal_reason(value: str) -> str:
    return (
        f"Secret path access blocked: ipython code references {value!r}. "
        "Use a dedicated secrets manager or explicit user approval."
    )


def _shell_cwd(workspace: Path | None) -> Path | None:
    """Where the ``shell`` tool will run: its persistent shell may have moved."""
    from ..tools.shell import _shell_var

    shell = _shell_var.get(None)
    return shell.get_cwd() if shell is not None else workspace


def _shell_text_block_reason(
    cmd: str,
    subject: str,
    workspace: Path | None = None,
    cwd: Path | None = None,
) -> str | None:
    """Return the block reason for shell text, or None if it is allowed.

    The one rule set for anything that ends up in a shell: ``shell`` commands,
    and the text ``tmux`` hands to one (``new-session`` commands, ``send-keys``).
    ``subject`` names the source in the message.
    """
    from ..tools.shell_validation import is_denylisted  # local import for speed

    denied, reason, matched = is_denylisted(cmd)
    if denied:
        block_reason = f"Destructive shell command blocked: {reason}"
        if matched:
            block_reason += f" (matched: {matched!r})"
        return block_reason

    from ._credential_output import credential_output_reason

    credential_reason = credential_output_reason(cmd)
    if credential_reason:
        return credential_reason
    secret = _find_secret_path_in_cmd(cmd, workspace)
    if secret:
        return (
            f"Secret path access blocked: {subject} references {secret!r}. "
            "Use a dedicated secrets manager or explicit user approval."
        )

    # Rules shared with other harnesses (``gptme-util guard check``).
    from ..guards import check

    decision = check(cmd, cwd=cwd or workspace)
    if decision.action == "ask":
        # Fail closed: the guardrail can't prompt, and passing ``ask`` on to
        # gptme's confirmation chain would auto-run under auto-confirm.
        return (
            f"{decision.reason} [rule: {decision.rule}; the rule asked for "
            "confirmation, which gptme's guardrail treats as a block]"
        )
    if decision.action != "allow":
        return f"{decision.reason} [rule: {decision.rule}]"
    return None


def _watch_block_reason(tool_use: "ToolUse", preview: str | None) -> str | None:
    """Return the block reason if a ``watch`` call runs a disallowed shell text.

    ``watch run/until/stream`` hands its command to a shell, so it gets the same
    rules as the ``shell`` tool. The other verbs run no caller-supplied command.
    """
    from ..tools.watch import _command_from_watch_content
    from ..util.workspace import current_workspace

    try:
        # The watched child runs here, not in the hook's workspace (the logdir).
        directory: Path | None = current_workspace()
    except OSError:
        directory = None

    # Check every text that may run, not one preferred source: MCP previews are
    # all argument values joined, while only ``content`` is executed.
    content = (tool_use.kwargs or {}).get("content")
    for text in (preview, tool_use.content, content):
        command = _command_from_watch_content((text or "").strip())
        if command is not None:
            if reason := _shell_text_block_reason(command, "watch command", directory):
                return reason
    return None


def _tmux_block_reason(tool_use: "ToolUse") -> str | None:
    """Return the block reason if a ``tmux`` call runs a disallowed shell text.

    ``tmux`` starts shells (``new-session``) and types into them
    (``send-keys``), so it would otherwise bypass every rule that polices the
    ``shell`` tool. The operations come from the tool's public accessor.
    """
    from ..tools.tmux import (
        get_tmux_key_text,
        get_tmux_operations,
        get_tmux_pane_cwd,
    )

    for verb, arguments in get_tmux_operations(tool_use) or []:
        directory: Path | None
        if verb == "new-session":
            # new_session passes this workspace explicitly via tmux's -c option;
            # the server process cwd may belong to a different conversation.
            from ..util.workspace import current_workspace

            text = arguments
            try:
                directory = current_workspace()
            except OSError:
                directory = None
        elif verb == "send-keys":
            parts = arguments.split(maxsplit=1)
            text = get_tmux_key_text(parts[1]) if len(parts) > 1 else ""
            directory = get_tmux_pane_cwd(parts[0]) if parts else None
        else:
            continue
        # This is a snapshot, not shell emulation: a preceding cd or dynamic
        # shell code can still change how later input resolves paths.
        reason = _shell_text_block_reason(text.strip(), f"tmux {verb}", directory)
        if reason:
            return reason
    return None


# ---------------------------------------------------------------------------
# Mode helpers
# ---------------------------------------------------------------------------

_GUARDRAILS_MODE_ENV = "GPTME_GUARDRAILS"
_VALID_MODES = {"shadow", "enforce", "off"}


def _get_mode() -> str:
    """Read the guardrail mode from the environment (default: shadow)."""
    raw = os.environ.get(_GUARDRAILS_MODE_ENV, "shadow").strip().lower()
    if raw not in _VALID_MODES:
        logger.warning(
            f"Unknown GPTME_GUARDRAILS mode {raw!r}, defaulting to 'shadow'. "
            f"Valid modes: {', '.join(sorted(_VALID_MODES))}"
        )
        return "shadow"
    return raw


# ---------------------------------------------------------------------------
# The guardrail hook
# ---------------------------------------------------------------------------


def guardrail_hook(
    tool_use: "ToolUse",
    preview: str | None = None,
    workspace: Path | None = None,
) -> ConfirmationResult | None:
    """Deterministic pre-execution guardrail hook (TOOL_CONFIRM, priority 200).

    In shadow mode (default) — logs what would be blocked but returns ``None``
    to fall through to the next hook (no behavior change).

    In enforce mode — returns ``ConfirmationResult.skip(reason)`` to prevent
    the tool from running.

    In off mode — returns ``None`` always (hook is a no-op).
    """
    mode = _get_mode()
    if mode == "off":
        return None

    try:
        block_reason = _tool_block_reason(tool_use, preview, workspace)
    except Exception:
        # The hook registry logs and skips a raising hook, which would let the
        # call through. A policy that cannot evaluate a call must not allow it.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"

    if block_reason is None:
        return None  # Allow — fall through to next hook

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return None  # Shadow mode: log but don't actually block

    # Enforce mode — policy_block_message logs the block once at WARNING
    message = f"Blocked by guardrail: {block_reason}"
    if tool_use.tool == "shell":
        from ..tools.shell_validation import format_denial  # fmt: skip

        message = format_denial(message)
    return ConfirmationResult.skip(policy_block_message("guardrail", message).content)


def _ipython_cell_text(tool_use: "ToolUse", preview: str | None) -> str:
    """The cell ``execute_python`` will run, selected the way it selects it.

    ``preview_content`` prefers ``command`` because the ``shell`` and ``tmux``
    tools run that key. A tool-format ``ipython`` call with both ``command``
    and ``code`` would then be checked as the harmless one while
    ``execute_python`` runs ``code``.
    """
    if tool_use.content is not None and tool_use.args is not None:
        return tool_use.content.strip()
    if tool_use.kwargs is not None:
        code = tool_use.kwargs.get("code")
        return code.strip() if isinstance(code, str) else ""
    return (tool_use.content or preview or "").strip()


def _tool_block_reason(
    tool_use: "ToolUse", preview: str | None, workspace: Path | None
) -> str | None:
    block_reason: str | None = None

    if tool_use.tool == "shell":
        cmd = (preview or tool_use.preview_content or "").strip()
        if cmd:
            block_reason = _shell_text_block_reason(
                cmd, "shell command", workspace, _shell_cwd(workspace)
            )

    elif tool_use.tool == "read":
        # Not dead code: reads dispatched by ToolUse.execute() are policed at
        # the TOOL_EXECUTE_PRE seam, but direct executors (the in-process MCP
        # server) call tool.execute() themselves and dispatch TOOL_CONFIRM.
        # Dropping this branch would silently reopen that MCP gap.
        block_reason = _read_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "patch_many":
        block_reason = _patch_many_secret_path_reason(tool_use, preview)

    elif tool_use.tool == "tmux":
        block_reason = _tmux_block_reason(tool_use)

    elif tool_use.tool == "watch":
        block_reason = _watch_block_reason(tool_use, preview)

    elif tool_use.tool == "ipython":
        code = _ipython_cell_text(tool_use, preview)
        if code:
            # Not the hook's workspace (the logdir): the cell runs in the current one.
            block_reason = _ipython_secret_path_reason(code)

    elif tool_use.tool in _FILE_PATH_TOOLS:
        block_reason = _file_tool_secret_path_reason(tool_use)

    elif tool_use.tool in _RAG_INDEX_TOOLS:
        block_reason = _rag_index_secret_path_reason(tool_use, preview)

    return block_reason


def guardrail_pre_hook(
    data: ToolExecutePreData,
) -> Generator[Message | StopPropagation, None, None]:
    """TOOL_EXECUTE_PRE hook: deny secret-path file tool calls and disallowed ``tmux`` shell text.

    ``read`` is read-only and never calls ``execute_with_confirmation()``, so
    the confirmation chain cannot see it. Blocking here keeps that no-prompt
    guarantee: nothing in this path can ask for consent, and in shadow/off
    modes it does not block at all. A denial is reported to the model by
    ``ToolUse.execute`` as the call's result.

    ``patch_many`` and ``tmux`` are checked here too, through their public
    structured-input accessors: one secret-path target denies the whole
    (atomic) ``patch_many`` call, and ``tmux`` ``new-session``/``send-keys``
    text gets the same rules as the ``shell`` tool. ``save``, ``append``,
    ``patch`` and ``morph`` targets are checked here, before the tool can read
    or upload the file. ``rag`` / ``rag.rag_index`` catch a native
    ``rag_index`` of a secret path (ipython helper confirmation is the
    TOOL_CONFIRM branch).

    These are literal-input policies, not a sandbox for arbitrary programs.
    """
    mode = _get_mode()
    if mode == "off":  # pragma: no cover - register() skips registration
        return

    tool_use = data.tool_use
    if tool_use is None or tool_use.tool not in (
        "read",
        "patch_many",
        "tmux",
        *_FILE_PATH_TOOLS,
        *_RAG_INDEX_TOOLS,
    ):
        return

    try:
        if tool_use.tool == "read":
            block_reason = _read_secret_path_reason(tool_use)
        elif tool_use.tool in _FILE_PATH_TOOLS:
            block_reason = _file_tool_secret_path_reason(tool_use)
        elif tool_use.tool == "patch_many":
            block_reason = _patch_many_secret_path_reason(tool_use)
        elif tool_use.tool in _RAG_INDEX_TOOLS:
            block_reason = _rag_index_secret_path_reason(tool_use)
        else:
            block_reason = _tmux_block_reason(tool_use)
    except Exception:
        # The registry logs and skips a raising hook, which would allow the call.
        logger.exception("Guardrail check failed")
        block_reason = "guardrail check failed internally (fail closed)"
    if block_reason is None:
        return

    if mode == "shadow":
        logger.warning("Guardrail (shadow): would block — %s", block_reason)
        return

    data.deny(
        policy_block_message(
            "guardrail", f"Blocked by guardrail: {block_reason}"
        ).content
    )
    return
    yield  # make generator (hook protocol shape; the registry always iterates)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def is_guardrail_active() -> bool:
    """True when a guardrail hook is registered and enabled in the registry.

    The guardrail registers under one name at two seams: TOOL_CONFIRM for the
    tools that route through ``execute_with_confirmation()``, and
    TOOL_EXECUTE_PRE for ``read``. Both are gated by ``HOOK_ALLOWLIST`` and
    ``disable_hook``, so this answers whether *any* guardrail enforcement is
    live rather than assuming a particular hook type.
    """
    from . import HookType, get_hooks

    return any(
        h.name == "guardrails" and h.enabled
        for hook_type in (HookType.TOOL_CONFIRM, HookType.TOOL_EXECUTE_PRE)
        for h in get_hooks(hook_type)
    )


def register() -> None:
    """Register the guardrail hooks with the hook registry."""
    from . import HookType, register_hook

    mode = _get_mode()
    if mode == "off":
        logger.debug("Guardrail hook disabled (GPTME_GUARDRAILS=off)")
        return

    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_CONFIRM,
        func=guardrail_hook,
        priority=200,  # above server_confirm (100) and cli_confirm (0)
        enabled=True,
    )
    # read never reaches TOOL_CONFIRM, so its secret-path policy lives on the
    # central pre-execution seam instead. patch_many and tmux are checked at
    # both seams: MCP dispatches only TOOL_CONFIRM, and patch_many edits must
    # be checked again using the canonical confirmation payload.
    register_hook(
        name="guardrails",
        hook_type=HookType.TOOL_EXECUTE_PRE,
        func=guardrail_pre_hook,
        priority=200,  # before anomaly_watchdog (150) and auto snapshots (90)
        enabled=True,
    )
    logger.debug(f"Registered guardrail hooks (mode={mode})")
