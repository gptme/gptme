import logging
import os
import re
import shlex
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import ANSI, HTML, to_formatted_text
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.lexers import PygmentsLexer
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style
from pygments.lexer import RegexLexer
from pygments.token import Name, Text

from ..dirs import get_pt_history_file
from .history import LockedFileHistory
from .rich_text import rich_to_str
from .url_confirm import note_paste

# Make cache management functions available at module level
__all__ = [
    "NOTIFICATION_WAKE",
    "PathLexer",
    "arm_idle_prompt",
    "check_cwd",
    "clear_path_cache",
    "disarm_idle_prompt",
    "is_valid_path",
    "request_idle_wake",
    "reset_idle_prompt_state",
]


logger = logging.getLogger(__name__)

# Cache management
_last_cwd: str | None = None
_last_check = 0.0
_pwd_files: set[str] | None = None
CHECK_INTERVAL = 1.0  # seconds


def _get_pwd_files() -> set[str]:
    """Get a cached set of filenames in the current directory."""
    global _pwd_files
    if _pwd_files is None:
        _pwd_files = {f.name for f in Path.cwd().glob("*")}
        # logger.debug(f"Updated pwd files cache: {_pwd_files}")
    return _pwd_files


def clear_path_cache() -> None:
    """Clear the path validation cache.

    This should be called when:
    - The working directory changes
    - Files are created or deleted
    - The filesystem changes significantly
    """
    global _last_cwd, _last_check, _pwd_files
    is_valid_path.cache_clear()
    _last_cwd = None
    _last_check = 0
    _pwd_files = None
    # logger.debug("Path validation cache cleared")


def check_cwd() -> None:
    """Check if working directory has changed and clear cache if needed."""
    global _last_cwd, _last_check
    current_time = time.time()
    current = os.getcwd()

    # Always check on first run
    if _last_cwd is None:
        _last_check = current_time
        _last_cwd = current
        clear_path_cache()
        return

    # Check if enough time has passed
    if current_time - _last_check >= CHECK_INTERVAL:
        _last_check = current_time
        if _last_cwd != current:
            logger.debug(f"Working directory changed from {_last_cwd} to {current}")
            clear_path_cache()
            _last_cwd = current


@lru_cache(maxsize=1024)
def is_valid_path(path_str: str) -> bool:
    """Check if a string represents a valid path.

    Args:
        path_str: The string to check

    Returns:
        bool: True if the string represents a valid path that exists

    The function checks if:
    - The path exists directly
    - The path is a valid symlink that resolves to an existing path
    - For new files: parent directory must exist and be writable

    It handles:
    - Absolute paths (/path/to/file)
    - Home directory paths (~/path)
    - Relative paths (./path, ../path, path/to/file)
    - Quoted paths ("path with spaces")
    - Escaped spaces (path\\ with\\ spaces)
    - Windows paths (C:\\path\\to\\file)
    """
    try:
        # Skip strings that are clearly not paths
        if len(path_str) < 2:
            return False

        # Basic sanity check for valid path characters
        # Allow spaces and more characters in paths
        if not re.match(r"^[\w./\-\\ ~'\"\[\](){},@:]+$", path_str):
            return False

        # For simple filenames without path separators, check if file or directory exists
        if "/" not in path_str and "\\" not in path_str:
            try:
                # Check pwd cache for files
                if path_str in _get_pwd_files() and Path(path_str).resolve().exists():
                    logger.debug(f"File exists in current directory: {path_str}")
                    return True
                # Also check if it's a directory
                if Path(path_str).is_dir():
                    logger.debug(f"Directory exists: {path_str}")
                    return True
                return False
            except Exception as e:
                logger.debug(f"Error checking current directory: {e}")
                return False

        # Handle escaped spaces and quotes
        if r"\ " in path_str:
            path_str = path_str.replace(r"\ ", " ")
        if path_str.startswith('"') and path_str.endswith('"'):
            path_str = path_str[1:-1]
        elif path_str.startswith("'") and path_str.endswith("'"):
            path_str = path_str[1:-1]

        # Handle home directory expansion
        if path_str.startswith("~"):
            path_str = os.path.expanduser(path_str)

        # Convert to Path object
        path = Path(path_str)

        # Handle relative paths
        if not path.is_absolute():
            path = Path.cwd() / path

        # Check if path exists directly
        if path.exists():
            logger.debug(f"Path exists directly: {path_str}")
            return True

        # Check if it's a symlink and resolves to an existing file
        if path.is_symlink():
            try:
                resolved = path.resolve(strict=True)
                exists = resolved.exists()
                logger.debug(f"Symlink {path_str} -> {resolved} exists: {exists}")
                return exists
            except Exception:
                logger.debug(f"Invalid symlink: {path_str}")
                return False

        # Path doesn't exist and isn't a valid symlink
        return False

    except Exception as e:
        logger.debug(f"Path validation failed for '{path_str}': {e}")
        return False


@dataclass
class PathMatch:
    """Represents a matched path in text."""

    start: int
    end: int
    path: str
    quoted: bool = False
    escaped: bool = False


class PathLexer(RegexLexer):
    """Lexer that highlights valid file paths."""

    name = "Path"
    tokens = {
        "root": [
            # Match paths with various patterns
            (
                (
                    r"(?:"
                    r'(?:/(?:[^/\s"\'\\]|\\[ ])+(?:/(?:[^/\s"\'\\]|\\[ ])+)*/?)|'  # Absolute paths
                    r'(?:~/(?:[^/\s"\'\\]|\\[ ])+(?:/(?:[^/\s"\'\\]|\\[ ])+)*/?)|'  # Home paths
                    r'(?:\.\.?/(?:[^/\s"\'\\]|\\[ ])+(?:/(?:[^/\s"\'\\]|\\[ ])+)*/?)|'  # ./ and ../
                    r'(?:"[^"\n]*")|'  # Double-quoted paths
                    r"(?:'[^'\n]*')|"  # Single-quoted paths
                    r'(?:[^/\s"\'\\](?:[^/\s"\'\\]|\\[ ])*(?:/(?:[^/\s"\'\\]|\\[ ])+)*/?)|'  # Simple names and paths
                    r'(?:[a-zA-Z]:\\(?:[^\\\/\s"\'\\]|\\[ ])+(?:\\(?:[^\\\/\s"\'\\]|\\[ ])+)*\\?)'  # Windows paths
                    r")"
                ),
                Name.Variable,
            ),
            (r"[^\s]+", Text),  # Non-whitespace text
            (r"\s+", Text),  # Whitespace
        ]
    }

    def get_tokens_unprocessed(
        self, text: str, stack=("root",)
    ) -> Iterator[tuple[int, str, str]]:
        """Generate tokens with path validation."""
        for index, token, value in RegexLexer.get_tokens_unprocessed(self, text, stack):
            if token is Name.Variable:
                # Extract path from value (handle quotes and escapes)
                path = value
                if path.startswith(("'", '"')) and path.endswith(path[0]):
                    path = path[1:-1]
                path = path.replace(r"\ ", " ")

                # Validate path
                if is_valid_path(path):
                    yield index, token, value
                else:
                    yield index, Text, value
            else:
                yield index, token, value

    def find_paths(self, text: str) -> Iterator[PathMatch]:
        """Find potential paths in text."""
        # Pattern for various path formats
        patterns = [
            # Absolute paths
            r'/(?:[^/\s"\'\\]|\\[ "])+(?:/(?:[^/\s"\'\\]|\\[ "])+)*/?',
            # Home paths
            r'~/(?:[^/\s"\'\\]|\\[ "])+(?:/(?:[^/\s"\'\\]|\\[ "])+)*/?',
            # Relative paths with ./ or ../
            r'\.\.?/(?:[^/\s"\'\\]|\\[ "])+(?:/(?:[^/\s"\'\\]|\\[ "])+)*/?',
            # Quoted paths
            r'"([^"\\]|\\.)+"|\'([^\'\\]|\\.)+\'',
            # Relative paths without ./
            r'(?:[^/\s"\'\\]|\\[ "])+(?:/(?:[^/\s"\'\\]|\\[ "])+)+/?',
            # Windows paths
            r'[a-zA-Z]:\\(?:[^\\\/\s"\'\\]|\\[ "])+(?:\\(?:[^\\\/\s"\'\\]|\\[ "])+)*\\?',
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, text):
                path = match.group(0)
                quoted = path.startswith(("'", '"'))
                escaped = bool(re.search(r"\\\s", path))

                if quoted:
                    path = path[1:-1]
                if escaped:
                    path = path.replace("\\ ", " ")

                yield PathMatch(
                    start=match.start(),
                    end=match.end(),
                    path=path,
                    quoted=quoted,
                    escaped=escaped,
                )


class PathCompleter2(PathCompleter):
    """PathCompleter which adds slash to directories."""

    def get_completions(self, document, complete_event):
        """Completed paths and ends directories with a slash."""
        for c in super().get_completions(document, complete_event):
            # ideally do this on the first tab, not sure why we have to tab twice
            if Path(document.text_before_cursor + c.text).is_dir():
                yield Completion(c.text + "/", c.start_position, display=c.display)
            else:
                yield c


class GptmeCompleter(Completer):
    """Completer that combines command, path and LLM suggestions."""

    def __init__(self):
        self.path_completer = PathCompleter2(expanduser=True)
        self._open_directory_completions: set[str] = set()

    def reset_submission(self) -> None:
        """Discard completion authorization when starting an independent prompt."""
        self._open_directory_completions.clear()

    def finish_submission(self, text: str) -> str:
        """Close only an unchanged open directory reference we just completed.

        Keep the editing buffer open for child completion, without teaching the
        attachment parser to interpret arbitrary unclosed backtick prose.
        """
        completed_directory = text in self._open_directory_completions
        self._open_directory_completions.clear()
        return text + "`" if completed_directory else text

    def get_completions(self, document, complete_event):
        from ..commands import get_command_completer, get_user_commands  # fmt: skip

        # Automatic completion may run again after Tab inserts the directory.
        # Retain that exact buffer as a submit candidate while offering children.
        self._open_directory_completions.intersection_update({document.text})
        document.get_word_before_cursor()
        text = document.text_before_cursor
        quoted = text.count("`") % 2 == 1
        path_seg = text[text.rindex("`") + 1 :] if quoted else text.split(" ")[-1]
        # Explicit attachments keep the @ in the buffer; complete the path
        # after it so `@REA` matches README.md the same way `REA` does.
        complete_seg = path_seg.removeprefix("@")

        completions = get_user_commands()  # Already includes "/" prefix

        # Command completion
        if text.startswith("/"):
            # Check if we're completing the command name or its arguments
            parts = text.split(None, 1)  # Split on first whitespace
            cmd_name = parts[0][1:]  # Remove leading /

            if len(parts) == 1 and not text.endswith(" "):
                # Completing command name
                for option in completions:
                    if option.startswith(text):
                        # make the already typed part bold and underlined
                        html = f"<teal><u><b>{text}</b></u>{option[len(text) :]}</teal>"
                        yield Completion(
                            option,
                            start_position=-len(text),
                            display=HTML(html),
                        )
            else:
                # Completing command arguments
                completer = get_command_completer(cmd_name)
                if completer:
                    # Parse arguments
                    arg_text = parts[1] if len(parts) > 1 else ""
                    args = arg_text.split()
                    partial = args[-1] if args and not arg_text.endswith(" ") else ""
                    prev_args = (
                        args[:-1] if args and not arg_text.endswith(" ") else args
                    )

                    try:
                        for completion_text, description in completer(
                            partial, prev_args
                        ):
                            if completion_text.startswith(partial):
                                # Highlight matched portion
                                matched = partial
                                rest = completion_text[len(partial) :]
                                html = f"<teal><u><b>{matched}</b></u>{rest}</teal>"
                                yield Completion(
                                    completion_text,
                                    start_position=-len(partial),
                                    display=HTML(html),
                                    display_meta=description or None,
                                )
                    except Exception as e:
                        logger.debug(f"Command completer error: {e}")

        # Path completion
        elif (
            # Handle absolute/home/parent paths
            any(complete_seg.startswith(prefix) for prefix in ["../", "~/", "./", "/"])
            or
            # Handle simple files in pwd using cache
            (
                "/" not in complete_seg
                and "\\" not in complete_seg
                and any(f.startswith(complete_seg) for f in _get_pwd_files())
            )
            or
            # Handle partial paths that might match files in subdirectories
            any(Path.cwd().glob(f"{complete_seg}*"))
        ):
            for completion in self.path_completer.get_completions(
                Document(complete_seg), complete_event
            ):
                completed = (
                    complete_seg[: len(complete_seg) + completion.start_position]
                    + completion.text
                )
                # Nested ticks would close the wrapper early and expose an
                # inner `@path` token. Skip those names; the user can type them.
                if "`" in completed:
                    continue
                if (
                    path_seg.startswith("@")
                    and completed.endswith("/")
                    and document.is_cursor_at_the_end
                    and (quoted or any(ch.isspace() for ch in completed))
                ):
                    prefix = text[: -len(path_seg)]
                    reference = f"@{completed}" if quoted else f"`@{completed}"
                    self._open_directory_completions.add(prefix + reference)
                if quoted:
                    if (
                        path_seg.startswith("@")
                        and (
                            not completed.endswith("/")
                            or not document.is_cursor_at_the_end
                        )
                        and not document.text_after_cursor.startswith("`")
                    ):
                        yield Completion(
                            completion.text + "`",
                            start_position=completion.start_position,
                            display=completion.display,
                            display_meta=completion.display_meta,
                        )
                    else:
                        yield completion
                    continue
                if not path_seg.startswith("@"):
                    yield completion
                    continue
                if not any(ch.isspace() for ch in completed):
                    yield completion
                    continue
                # Only end-of-input directories stay open for child completion.
                # Before trailing prose, close now (or reuse an existing close).
                close_reference = (
                    not completed.endswith("/") or not document.is_cursor_at_the_end
                ) and not document.text_after_cursor.startswith("`")
                wrapped = f"`@{completed}" + ("`" if close_reference else "")
                yield Completion(
                    wrapped,
                    start_position=-len(path_seg),
                    display=completion.display,
                    display_meta=completion.display_meta,
                )

        # LLM suggestions
        elif len(text) > 2:
            try:
                suggestions = llm_suggest(text)
                if suggestions:
                    for suggestion in suggestions:
                        if suggestion.startswith(text):
                            yield Completion(
                                suggestion,
                                start_position=-len(text),
                                display_meta="AI suggestion",
                            )
            except Exception:
                # Fail silently if LLM suggestions timeout/fail
                pass


@lru_cache
def llm_suggest(text: str) -> list[str]:
    # TODO: Improve LLM suggestions
    from gptme.config import get_config

    from ..llm import _chat_complete  # fmt: skip
    from ..llm.models import get_default_model  # fmt: skip
    from ..message import Message  # fmt: skip

    model = get_default_model()
    assert model, "No model loaded"

    enabled = get_config().get_env_bool("GPTME_SUGGEST_LLM")
    if enabled:
        content, _metadata = _chat_complete(
            messages=[
                Message(
                    "system",
                    """You are to tab-complete the user prompt with a relevant query.
Respond with one entry per line.
No preambles or greetings, or postamble.
Only 10 lines.""",
                ),
                Message("user", text),
            ],
            model=model.full,
            tools=[],
        )
        return content.split("\n")
    return []


_prompt_session: PromptSession | None = None

# Idle-prompt wake: a distinct internal result, not Enter/EOF/Ctrl-C.
# Callbacks only set a pending flag and ask the prompt_toolkit loop to
# snapshot+exit; they never drain inboxes or start generation.
_idle_lock = threading.Lock()
_idle_armed = False
_pending_wake = False


class NotificationWake:
    """Sentinel: the idle prompt exited to deliver a child/watch event."""


NOTIFICATION_WAKE = NotificationWake()


@dataclass
class IdleDraft:
    """Unsent main-prompt buffer restored after a notification wake."""

    text: str
    cursor: int
    selection: object | None = None
    completed_directory: bool = False


_saved_draft: IdleDraft | None = None


def arm_idle_prompt() -> None:
    """Allow a readiness callback to wake the main chat prompt."""
    global _idle_armed, _pending_wake
    with _idle_lock:
        _idle_armed = True
        _pending_wake = False


def disarm_idle_prompt() -> None:
    """Ignore further wake requests; keep any unsent draft for the next prompt."""
    global _idle_armed
    with _idle_lock:
        _idle_armed = False


def reset_idle_prompt_state() -> None:
    """Test helper: drop arming, pending wakes, and the saved draft."""
    global _idle_armed, _pending_wake, _saved_draft
    with _idle_lock:
        _idle_armed = False
        _pending_wake = False
        _saved_draft = None


@contextmanager
def idle_prompt_scope() -> Iterator[None]:
    """Keep unsent input and wake state local to one (possibly nested) chat."""
    global _idle_armed, _pending_wake, _saved_draft
    with _idle_lock:
        previous = (_idle_armed, _pending_wake, _saved_draft)
        _idle_armed, _pending_wake, _saved_draft = False, False, None
    try:
        yield
    finally:
        with _idle_lock:
            _idle_armed, _pending_wake, _saved_draft = previous


def get_saved_draft() -> IdleDraft | None:
    """Return the unsent draft captured by the last idle wake, if any."""
    with _idle_lock:
        return _saved_draft


def request_idle_wake() -> None:
    """Thread-safe readiness callback: snapshot and exit the armed main prompt.

    Confirmation prompts share the PromptSession but never arm this path, so a
    child completion cannot steal y/n/edit input.
    """
    global _pending_wake
    with _idle_lock:
        if not _idle_armed:
            return
        _pending_wake = True
    session = _prompt_session
    if session is None:
        return
    app = session.app
    loop = getattr(app, "loop", None)
    if loop is None or not getattr(app, "is_running", False):
        return

    def _on_loop() -> None:
        _snapshot_and_exit(app)

    try:
        loop.call_soon_threadsafe(_on_loop)
    except Exception:
        logger.debug("Could not wake idle prompt", exc_info=True)


def _copy_selection(selection: object | None) -> object | None:
    if selection is None:
        return None
    try:
        from prompt_toolkit.selection import SelectionState

        return SelectionState(
            getattr(selection, "original_cursor_position", 0),
            selection.type,  # type: ignore[attr-defined]
        )
    except Exception:
        return selection


def _snapshot_and_exit(app: object) -> None:
    """Capture buffer state on the prompt_toolkit thread, then exit with WAKE."""
    global _pending_wake, _saved_draft
    if not getattr(app, "is_running", False) or getattr(app, "is_done", False):
        return
    # History search can own focus; restore into the same main buffer we save.
    session = _prompt_session
    buf = session.default_buffer if session is not None else None
    with _idle_lock:
        if not _idle_armed:
            return
        _pending_wake = False
        if buf is not None:
            _saved_draft = IdleDraft(
                text=getattr(buf, "text", "") or "",
                cursor=int(getattr(buf, "cursor_position", 0) or 0),
                selection=_copy_selection(getattr(buf, "selection_state", None)),
                completed_directory=(
                    _prompt_session is not None
                    and isinstance(_prompt_session.completer, GptmeCompleter)
                    and buf.text
                    in _prompt_session.completer._open_directory_completions
                ),
            )
    exit_fn = getattr(app, "exit", None)
    if exit_fn is not None:
        exit_fn(result=NOTIFICATION_WAKE)


# Alert style for confirmation prompts (yellow text on red background)
STYLE_ALERT = "bold fg:ansiyellow bg:ansired"


def prompt_alert(prompt: str) -> str:
    """Display an alert-style prompt with yellow text on red background.

    Used for confirmation prompts that need to catch the user's attention,
    like tool execution confirmation and URL reading confirmation.

    Args:
        prompt: The prompt text to display

    Returns:
        The user's response, lowercased and stripped
    """
    session = get_prompt_session()
    while True:
        response = session.prompt(
            [
                (STYLE_ALERT, " " + prompt + " "),
                ("", " "),
            ]
        )
        if isinstance(response, str):
            return response.lower().strip()


def get_prompt_session() -> PromptSession:
    """Create a PromptSession with history and completion support."""
    global _prompt_session
    if not _prompt_session:
        history_path = get_pt_history_file()
        if not history_path.parent.exists():
            history_path.parent.mkdir(parents=True, exist_ok=True)
        history = LockedFileHistory(history_path)
        completer = GptmeCompleter()

        kb = KeyBindings()

        @kb.add("c-j")  # Add Ctrl+J support for newline
        def _(event):
            """Insert newline on Ctrl+J"""
            event.current_buffer.insert_text("\n")

        @kb.add("escape", "enter")  # Meta-ENTER for newline (Esc followed by Enter)
        def _(event):
            """Insert newline on Meta-ENTER (Esc+Enter)."""
            event.current_buffer.insert_text("\n")

        def _clipboard_image_reference(path: str | Path) -> str:
            """Reject names that cannot safely fit the attachment delimiter.

            Return a nonempty notice so rejected image paths never fall through
            to raw text paste, which could expose an inner attachment token.
            """
            if any(char in str(path) for char in ("`", "\n", "\r")):
                return "[Image paste rejected: rename the file without backticks or line breaks.]"
            return f"`@{path}`"

        def _is_image_file(path: str) -> bool:
            suffixes = ".png .jpg .jpeg .gif .bmp .webp .svg .heic .heif".split()
            try:
                return path.lower().endswith(tuple(suffixes)) and Path(path).is_file()
            except OSError:  # e.g. a name that is too long
                return False

        def _check_clipboard_for_image(text: str | None) -> str | None:
            """Check if text looks like an image URL or existing image path.

            For image URLs: returns 'View this image: <url>' to prompt the model to view it.
            For local image paths: returns an explicit attachment reference so
            include_paths() attaches binary data for the model's vision input.
            """
            if not text:
                return None
            text_stripped = text.strip()
            if re.match(r"https?://", text_stripped):
                is_likely_image = any(
                    ext in text_stripped.lower()
                    for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
                )
                if is_likely_image:
                    return f"View this image: {text_stripped}"
                return None
            # A file dropped on the terminal arrives as the shell would need it:
            # `Screenshot\ 2026.png` on macOS, `'Screenshot 2026.png'` on Linux.
            candidates = [[text_stripped]]
            try:
                candidates.append(shlex.split(text_stripped))
            except ValueError:  # unbalanced quotes: ordinary text
                pass
            for paths in candidates:
                if paths and all(_is_image_file(path) for path in paths):
                    return " ".join(_clipboard_image_reference(path) for path in paths)
            return None

        @kb.add("c-v")  # Ctrl+V for pasting images or text
        def _(event):
            """Paste image from clipboard on Ctrl+V, fallback to text paste."""
            from ..util.clipboard import paste_image, paste_text

            logger.debug("Ctrl+V handler triggered")

            # First, try to get an image from clipboard
            image_result = paste_image()
            if image_result:
                logger.debug(f"Pasted image from clipboard: {image_result}")
                event.current_buffer.insert_text(
                    _clipboard_image_reference(image_result)
                )
                return

            # No image - check if clipboard text is an image URL or path
            text = paste_text()
            if text:
                note_paste(text)
                image_text = _check_clipboard_for_image(text)
                if image_text:
                    logger.debug(
                        f"Clipboard text matched image pattern: {text.strip()}"
                    )
                    event.current_buffer.insert_text(image_text)
                    return

                # Default: paste text as-is
                logger.debug(f"Pasting text from clipboard ({len(text)} chars)")
                event.current_buffer.insert_text(text)
            else:
                logger.debug("Ctrl+V: no image or text found in clipboard")

        @kb.add(Keys.BracketedPaste)
        def _(event):
            """Handle bracketed paste (e.g. Cmd+V on macOS, middle-click, etc.).

            When the terminal emulator pastes text (via Cmd+V on macOS or
            Ctrl+Shift+V on many Linux terminals), it sends a bracketed paste
            sequence. A paste without text can be an image: check the OS clipboard
            for one. Otherwise check if the pasted text looks like an image
            URL/path, and insert it as-is if not.
            """
            from ..util.clipboard import paste_image

            data = event.data
            logger.debug(f"BracketedPaste handler triggered ({len(data)} chars)")
            note_paste(data)

            # Text wins: Excel, Numbers and Word put a picture of the copied cells
            # next to the text, and a file dropped on the terminal arrives as a
            # paste while the clipboard may still hold an unrelated image.
            image_path = None if data else paste_image()
            if image_path:
                logger.debug(f"BracketedPaste: found image in clipboard: {image_path}")
                event.current_buffer.insert_text(_clipboard_image_reference(image_path))
                return

            # Check the original filesystem identity before CR normalization can
            # turn an existing unsafe image path into a nonexistent LF alias.
            # URLs and ordinary text retain their existing normalization below.
            if "\r" in data and not re.match(r"https?://", data.strip()):
                original_image = _check_clipboard_for_image(data)
                if original_image:
                    event.current_buffer.insert_text(original_image)
                    return

            # Normalize line endings (iTerm2 sends \r\n in bracketed paste).
            data = data.replace("\r\n", "\n").replace("\r", "\n")

            # Check if pasted text is an image URL or path
            image_text = _check_clipboard_for_image(data)
            if image_text:
                logger.debug(
                    f"Bracketed paste: text matched image pattern: {data.strip()}"
                )
                event.current_buffer.insert_text(image_text)
                return

            # Default: insert pasted text as-is
            event.current_buffer.insert_text(data)

        @kb.add("enter")
        def _(event):
            """Submit on Enter, unless in bracket-delimited multiline mode.

            If the input starts with '{' alone on the first line,
            we're in multiline mode and won't submit until there's
            a matching '}' alone on the last line.
            """
            text = event.current_buffer.text
            lines = text.split("\n")

            # Check if we're in bracket-delimited multiline mode
            if lines and lines[0].strip() == "{":
                # In multiline mode - check for closing bracket
                if len(lines) > 1 and lines[-1].strip() == "}":
                    # Found closing bracket - strip delimiters and submit
                    # Remove first line ({) and last line (})
                    content = "\n".join(lines[1:-1])
                    event.current_buffer.text = content
                    event.current_buffer.validate_and_handle()
                else:
                    # No closing bracket yet - insert newline
                    event.current_buffer.insert_text("\n")
            else:
                # Finalize only unchanged directory completions, not arbitrary
                # open backticks typed as prose or an unfinished child path.
                event.current_buffer.text = completer.finish_submission(text)
                event.current_buffer.validate_and_handle()

        _prompt_session = PromptSession(
            history=history,
            completer=completer,
            complete_while_typing=True,
            auto_suggest=AutoSuggestFromHistory(),
            enable_history_search=True,
            complete_style=CompleteStyle.READLINE_LIKE,
            multiline=True,
            key_bindings=kb,
        )
        # PromptSession reuses its completer across reads, including Ctrl-C.
        # Application reset runs for each new prompt, not for child suggestions.
        _prompt_session.app.on_reset += lambda app: completer.reset_submission()
    return _prompt_session


def get_input(prompt: str, default: str = "") -> str | NotificationWake:
    """Get input from user with completion support, starting from ``default``."""
    global _saved_draft, _pending_wake
    # Check working directory and clear cache if needed
    check_cwd()

    session = get_prompt_session()
    with _idle_lock:
        draft = _saved_draft
    default = draft.text if draft is not None else default

    def pre_run() -> None:
        buf = session.default_buffer
        with _idle_lock:
            current = _saved_draft
            should_wake = _pending_wake
        if current is not None:
            # Application reset clears authorization for independent prompts.
            # This read resumes the exact draft instead, including its Tab state.
            if current.completed_directory and isinstance(
                session.completer, GptmeCompleter
            ):
                session.completer._open_directory_completions.add(current.text)
            buf.cursor_position = min(current.cursor, len(buf.text))
            if current.selection is not None:
                buf.selection_state = current.selection  # type: ignore[assignment]
        if should_wake:
            _snapshot_and_exit(session.app)

    try:
        with patch_stdout(raw=True):
            result = session.prompt(
                to_formatted_text(
                    ANSI(rich_to_str(prompt.rstrip() + " ", color_system="256"))
                ),
                lexer=PygmentsLexer(PathLexer),
                style=Style.from_dict(
                    {
                        "pygments.name.variable": "#87afff underline",  # bright blue, bold for paths
                    }
                ),
                include_default_pygments_style=False,
                enable_suspend=True,
                enable_open_in_editor=True,
                pre_run=pre_run,
                default=default,
            )
        if result is NOTIFICATION_WAKE:
            return NOTIFICATION_WAKE
        # A real submission consumes the unsent draft.
        with _idle_lock:
            _saved_draft = None
            _pending_wake = False
        return result
    except (EOFError, KeyboardInterrupt):
        # Cancellation discards the draft. Propagate Ctrl-C to prompt_user so
        # it can pause automatic continuation, rather than treating it as Enter.
        with _idle_lock:
            _saved_draft = None
        raise


def add_history(line: str) -> None:
    """Add a line to the prompt_toolkit history."""
    session = get_prompt_session()
    session.history.append_string(line)
