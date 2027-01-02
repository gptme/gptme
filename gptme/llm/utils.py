"""
Shared utilities for LLM implementations.
"""

import base64
import io
import logging
import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from ..constants import IMAGE_EXTS
from ..message import Message
from ..tools import ToolUse
from ..tools.base import (
    Parameter,
    ToolFormat,
    bounded_parameter_enum,
    find_json_end,
    toolcall_re,
    truncate_parameter_description,
)
from ..util.heif import is_heif, register_heif
from ..util.uri import is_uri


def encodable(text: str) -> str:
    """``text`` in a form that can be sent as UTF-8.

    A byte that is not UTF-8 in a command-line argument or a file name becomes a lone
    surrogate in Python. It survives in the log, and the file name must keep it to be
    opened, but no request can carry it: every turn of that conversation would fail.
    It is sent as U+FFFD. The two halves of a split emoji are joined again.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return text


def encodable_messages(messages: list[Message]) -> list[Message]:
    """The messages with text that can be sent; see ``encodable``."""
    return [
        msg
        if (content := encodable(msg.content)) == msg.content
        else msg.replace(content=content)
        for msg in messages
    ]


def extract_tool_uses_from_assistant_message(
    message_content: str | list[dict[str, str]],
    tool_format_override: ToolFormat | None = None,
    *,
    tool_use_to_content: Callable[[ToolUse], dict] | None = None,
) -> tuple[list[dict], list[ToolUse]]:
    """Extract tool uses from assistant message content.

    This shared utility processes message content to extract tool uses,
    handling both list and string content types. It processes text line by line
    to detect tool calls and separates text before tool calls.

    Args:
        message_content: The message content (string or list of content parts)
        tool_format_override: Override the global tool format for parsing
        tool_use_to_content: If set, insert formatted tool blocks into
            content_parts in their original order relative to text and images.

    Returns:
        tuple: (content_parts, tool_uses) where:
            - content_parts: List of content parts (text and non-text)
            - tool_uses: List of extracted ToolUse objects with call_id
    """
    text = ""
    carry = ""  # same-line text after a tool call, kept out of the parser
    content_parts = []
    tool_uses = []

    # Some content are text, some are list
    if isinstance(message_content, list):
        message_parts = message_content
    else:
        message_parts = [{"type": "text", "text": message_content}]

    for message_part in message_parts:
        if message_part["type"] != "text":
            # Flush pending text before the non-text part so the original
            # order is preserved: text that followed a tool call must come
            # before an attached image, not after it.
            pending = carry + text
            if pending.strip():
                content_parts.append({"type": "text", "text": pending})
            carry = ""
            text = ""
            content_parts.append(message_part)
            continue

        # For a message part of type `text`` we try to extract the tool_uses
        # We search line by line to stop as soon as we have a tool call
        # It makes it easier to split in multiple parts.
        for line in message_part["text"].split("\n"):
            text += line + "\n"

            # Keep every structured tool call (it has a call_id: the API
            # actually emitted it as a tool_call), even when the tool is not
            # loaded. The executor answers such calls with a paired error
            # tool_result; dropping the call here would leave that result an
            # orphan and strict providers (DeepSeek) then 400 every later
            # request: "Messages with role 'tool' must be a response to a
            # preceding message with 'tool_calls'". Markdown blocks (no
            # call_id) still require a runnable tool.
            tooluses = [
                tooluse
                for tooluse in ToolUse.iter_from_content(text, tool_format_override)
                if tooluse.is_runnable or tooluse.call_id
            ]
            if not tooluses:
                continue

            # At that point we should always have exactly one tooluse
            # Because we remove the previous ones as soon as we encounter
            # them so we can't have more.
            assert len(tooluses) == 1
            tooluse = tooluses[0]
            # We only want to add a tool call if we have a call_id which
            # means it is a tool response
            if tooluse.call_id:
                before_tool = carry + text[: tooluse.start]

                if before_tool.strip():
                    content_parts.append({"type": "text", "text": before_tool})

                tool_uses.append(tooluse)
                if tool_use_to_content is not None:
                    content_parts.append(tool_use_to_content(tooluse))
                # Streamed text can follow the closing brace on the same
                # line. Put back in the buffer it would start a line and
                # could parse as another call, so carry it unparsed and
                # prepend it to the next part: a separate part would be
                # joined with blank lines by some providers.
                carry = _text_after_tool_call(text, tooluse)
            else:
                content_parts.append({"type": "text", "text": carry + text})
                carry = ""
            # The text is emptied to start over with the next lines if any.
            text = ""

    # Keep text after the last tool call. A message without any tool call still
    # returns no parts, so callers fall back to the raw content.
    text = carry + text
    if text.strip() and (content_parts or tool_uses):
        content_parts.append({"type": "text", "text": text})

    return content_parts, tool_uses


def _text_after_tool_call(text: str, tooluse: ToolUse) -> str:
    """Return the text after a native tool call's JSON, or "" if unknown."""
    if tooluse._format != "tool" or tooluse.start is None:
        return ""
    match = toolcall_re.match(text, tooluse.start)
    if not match:
        return ""
    json_end = find_json_end(text, match.start(3))
    return text[json_end:] if json_end is not None else ""


def parameters2dict(parameters: list[Parameter]) -> dict[str, object]:
    """Convert Parameter objects to JSON Schema dictionary format.

    This utility converts a list of Parameter objects into the JSON Schema
    format expected by both OpenAI and Anthropic APIs for tool definitions.

    Args:
        parameters: List of Parameter objects to convert

    Returns:
        JSON Schema dictionary with type, properties, required, and additionalProperties
    """
    required = []
    properties: dict[str, dict[str, object]] = {}

    for param in parameters:
        if param.required:
            required.append(param.name)
        prop: dict[str, object] = {}
        if param.type is not None:
            prop["type"] = param.type
        prop["description"] = truncate_parameter_description(
            param.description, param.name
        )
        if (enum := bounded_parameter_enum(param.enum, param.name)) is not None:
            prop["enum"] = enum
        properties[param.name] = prop

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


# No current model sees more detail than this: Anthropic scales larger images
# down to it (or to less, for older models).
_SHRUNK_IMAGE_EDGE = 2576


# About 1 MB each. A chat with more pictures than this converts them all again
# for every request, at a second or more per phone photo.
@lru_cache(maxsize=64)
def _shrink_image(
    path: Path, mtime_ns: int, size: int, max_bytes: int
) -> tuple[bytes, str]:
    """Return the image as a JPEG of at most ``max_bytes``, and its dimensions.

    Cached because every request of a conversation sends its images again;
    ``mtime_ns`` and ``size`` are only there to notice that the file changed.
    """
    from PIL import Image, ImageOps  # deferred: slow to import

    register_heif()
    with Image.open(path) as img:
        # Lets a JPEG decode at a reduced size, which is much faster.
        img.draft("RGB", (_SHRUNK_IMAGE_EDGE, _SHRUNK_IMAGE_EDGE))
        # JPEG output drops the orientation metadata, so apply it first.
        out = ImageOps.exif_transpose(img)
        if out.mode.startswith("I"):
            # 16-bit greyscale (scans): convert() would clip it to plain white.
            out = out.point(lambda value: value * (1 / 256)).convert("L")
        transparent = out.has_transparency_data
        # Before scaling: Pillow scales palette images coarsely.
        out = out.convert("RGBA" if transparent else "RGB")

    edge = _SHRUNK_IMAGE_EDGE
    out.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    if transparent:
        rgba = out
        out = Image.new("RGB", rgba.size, "white")
        out.paste(rgba, mask=rgba.getchannel("A"))
    while True:
        out.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        out.save(buffer, "JPEG", quality=85)
        if buffer.tell() <= max_bytes:
            break
        edge = max(out.size) * 3 // 4
        if not edge:
            raise ValueError(f"cannot shrink the image to {max_bytes} bytes")
    return buffer.getvalue(), f"{out.width}x{out.height}"


def _image_media_type(data: bytes) -> str | None:
    """The type a picture really has, whatever its name says; None if it is none."""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def process_image_file(
    file_path,
    content_parts,
    max_size_mb=5,
    expand_user=False,
    check_vision_support=None,
):
    """Process an image file and add appropriate content parts.

    This shared utility handles the common image processing logic used by both
    Anthropic and OpenAI LLM implementations, including file validation,
    base64 encoding, and scaling down images above the size limit.

    Args:
        file_path: Path to the image file (or URI - URIs are skipped)
        content_parts: List to append content parts to
        max_size_mb: Maximum file size in MB
        expand_user: Whether to expand user path (~)
        check_vision_support: Optional callable to check if vision is supported

    Returns:
        tuple: (data, media_type) if successful processing, None if skipped
    """

    # Skip URIs - they're not local files
    # TODO: In future, could fetch HTTP URLs and process them
    if is_uri(str(file_path)):
        return None

    logger = logging.getLogger(__name__)

    f = Path(file_path)
    if expand_user:
        f = f.expanduser()
    name = encodable(f.name)

    ext = f.suffix[1:].lower()
    if ext not in IMAGE_EXTS:
        logger.warning("Unsupported file type: %s", ext)
        return None

    if check_vision_support and not check_vision_support():
        logger.warning("Model does not support vision")
        return None

    content_parts.append(
        {
            "type": "text",
            "text": f"![{name}]({name}):",
        }
    )

    # read file
    try:
        data_bytes = f.read_bytes()
    except Exception as e:
        logger.error("Error reading file %s: %s", file_path, e)
        content_parts.append(
            {
                "type": "text",
                "text": f"Error reading file {name}. Please check the file path.",
            }
        )
        return None

    # check that the file is not too large (check raw bytes before encoding)
    max_size_bytes = max_size_mb * 1_024 * 1_024
    heif = is_heif(data_bytes)  # no provider takes it, whatever its size
    if heif or len(data_bytes) > max_size_bytes:
        try:
            data_bytes, dimensions = _shrink_image(
                f.absolute(), f.stat().st_mtime_ns, len(data_bytes), max_size_bytes
            )
        except Exception as e:
            if not heif:
                logger.warning(
                    "%s was not sent: it is larger than %sMB and could not be scaled down (%s)",
                    f.name,
                    max_size_mb,
                    e,
                )
                content_parts.append(
                    {
                        "type": "text",
                        "text": f"Image size exceeds {max_size_mb}MB. Please upload a smaller image.",
                    }
                )
                return None
            why = (
                "could not be converted. The file may be damaged or incomplete"
                if register_heif()
                else "this installation of gptme can't convert"  # no wheel for it
            )
            logger.warning("%s was not sent: can't convert it (%s)", name, e)
            content_parts.append(
                {
                    "type": "text",
                    "text": f"{name} can't be shown: it is a HEIC/HEIF picture that {why}. "
                    "Convert it to PNG or JPEG first.",
                }
            )
            return None
        else:
            why = "" if heif else " to fit"
            content_parts.append(
                {"type": "text", "text": f"(re-encoded as a {dimensions} JPEG{why})"}
            )

    # Providers refuse the whole request for an empty file or a web page saved as
    # .png, and again on every later turn, because the file stays in the chat.
    media_type = _image_media_type(data_bytes)
    if media_type is None:
        logger.warning(
            "%s was not sent: it is empty or not really a PNG, JPEG, GIF or WebP picture",
            name,
        )
        content_parts.append(
            {
                "type": "text",
                "text": f"{name} can't be shown: it is empty or, whatever its name says, "
                "no PNG, JPEG, GIF or WebP picture. Convert other pictures to PNG or JPEG.",
            }
        )
        return None

    data = base64.b64encode(data_bytes).decode("utf-8")
    return data, media_type


def apply_cache_control(
    messages: list[dict],
    system_messages: list[dict] | None = None,
    ephemeral_boundary_idx: int | None = None,
) -> tuple[list[dict], list[dict] | None]:
    """Apply cache_control breakpoints for Anthropic-style caching.

    Anthropic requires explicit cache_control markers, unlike providers with
    automatic caching. This applies cache control to:
    1. The system message (either in system_messages or first message)
    2. Optionally, the stable message just before the first ephemeral block
       (so the prefix stays cached as ephemeral messages expire each turn)
    3. The last two user messages (for the current request)

    Works with both OpenAI-style (system in messages) and Anthropic-style
    (system_messages as separate list) message formats.

    See: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching
    See: https://openrouter.ai/docs/guides/best-practices/prompt-caching

    Args:
        messages: List of message dicts with role and content
        system_messages: Optional separate list of system message content parts
                        (Anthropic-style)
        ephemeral_boundary_idx: Index in ``messages`` of the last stable message
                                before the first ephemeral message.  When set, a
                                cache breakpoint is placed there in addition to
                                the standard system + last-user breakpoints,
                                keeping the stable prefix cached as ephemeral
                                messages expire.

    Returns:
        Tuple of (modified messages, modified system_messages)
    """
    # Deep copy to avoid mutating originals
    messages = [dict(m) for m in messages]
    if system_messages is not None:
        system_messages = [dict(s) for s in system_messages]

    def _set_cache_control_on_last_part(content: list[dict]) -> list[dict]:
        """Add cache_control to the last non-empty content part."""
        if not content:
            return content

        content = [dict(p) if isinstance(p, dict) else p for p in content]

        # Find the last non-empty part and add cache_control
        for i in range(len(content) - 1, -1, -1):
            part = content[i]
            if not isinstance(part, dict):
                continue

            if part.get("type") == "text":
                text = part.get("text", "")
                if isinstance(text, str) and text.strip():
                    content[i] = {**part, "cache_control": {"type": "ephemeral"}}
                    break
            else:
                # Non-text parts (images, tool results, etc.)
                content[i] = {**part, "cache_control": {"type": "ephemeral"}}
                break

        return content

    def _apply_cache_to_message(idx: int) -> None:
        content = messages[idx].get("content")
        if content:
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            elif isinstance(content, list):
                content = list(content)
            messages[idx]["content"] = _set_cache_control_on_last_part(content)

    # Handle system messages (Anthropic-style separate list)
    if system_messages:
        text = system_messages[0].get("text")
        if text and isinstance(text, str) and text.strip():
            system_messages[0] = {
                **system_messages[0],
                "cache_control": {"type": "ephemeral"},
            }

    # Handle system message in messages array (OpenAI-style)
    if messages and messages[0].get("role") == "system" and system_messages is None:
        content = messages[0].get("content")
        if content:
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            messages[0]["content"] = _set_cache_control_on_last_part(content)

    # Place a cache breakpoint at the stable boundary before the ephemeral block.
    # This keeps the non-ephemeral prefix cached across turns as thinking blocks expire.
    if ephemeral_boundary_idx is not None:
        _apply_cache_to_message(ephemeral_boundary_idx)

    # Set cache points on the last two user messages (multi-turn caching pattern).
    # Skips any index already marked as the ephemeral boundary to avoid redundancy.
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    for idx in user_indices[-2:]:
        if idx != ephemeral_boundary_idx:
            _apply_cache_to_message(idx)

    return messages, system_messages


_THINK_TAG_RE = re.compile(r"</?think(?:ing)?(?:\s+redacted)?>", re.IGNORECASE)


def sanitize_think_delimiters(content: str) -> str:
    """Strip think delimiters from provider reasoning text.

    Reasoning content is wrapped in gptme's synthetic ``...``
    block. A literal delimiter emitted by the model inside that reasoning
    would close or nest the block and leak the rest into the visible reply.
    """
    if "think" not in content.lower():
        return content
    return _THINK_TAG_RE.sub("", content)


class ThinkDelimiterSanitizer:
    """Streaming-safe ``sanitize_think_delimiters`` for token chunks.

    Holds a trailing partial tag (e.g. ``</`` then ``think`` then ``>``) until
    the next chunk shows whether it forms a think delimiter.
    """

    def __init__(self) -> None:
        self._buf = ""

    @staticmethod
    def _could_be_think_tag(tail: str) -> bool:
        if not tail.startswith("<"):
            return False
        rest = tail[1:].removeprefix("/")
        parts = rest.lower().split(None, 1)
        word = parts[0] if parts else ""
        if not ("think".startswith(word) or "thinking".startswith(word)):
            return False
        if word not in ("think", "thinking"):
            return len(parts) <= 1
        if len(parts) == 1:
            return True
        return "redacted".startswith(parts[1].lstrip())

    def feed(self, chunk: str) -> str:
        data = self._buf + chunk
        self._buf = ""
        out: list[str] = []
        i = 0
        while i < len(data):
            if data[i] == "<":
                j = data.find(">", i + 1)
                if j == -1:
                    tail = data[i:]
                    if self._could_be_think_tag(tail):
                        self._buf = tail
                        break
                    out.append("<")
                    i += 1
                    continue
                tag = data[i : j + 1]
                if _THINK_TAG_RE.fullmatch(tag):
                    i = j + 1
                else:
                    out.append("<")
                    i += 1
            else:
                k = data.find("<", i)
                if k == -1:
                    out.append(data[i:])
                    break
                out.append(data[i:k])
                i = k
        return "".join(out)

    def flush(self) -> str:
        rest, self._buf = self._buf, ""
        return rest
