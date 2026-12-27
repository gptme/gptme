"""File-specific implementation of context selector."""

from pathlib import Path
from typing import Any

from ...util.context import read_text_prefix
from .base import ContextItem

_PREVIEW_THRESHOLD = 2000
_PREVIEW_CHARS = 1000


class FileItem(ContextItem):
    """Wrapper for files to work with context selector."""

    def __init__(
        self,
        path: Path,
        mention_count: int = 0,
        mtime: float = 0.0,
    ):
        self.path = path
        self.mention_count = mention_count
        self.mtime = mtime

    @property
    def content(self) -> str:
        """Return file content for LLM evaluation."""
        try:
            if self.path.is_file():
                # Read only the preview cap so large files don't load entirely
                # into memory, while rejecting binary MIME types and NUL bytes.
                head, size, truncated = read_text_prefix(self.path, _PREVIEW_THRESHOLD)
                if truncated:
                    return f"{head[:_PREVIEW_CHARS]}...\n\n[File size: {size} bytes]"
                return head
        except (OSError, UnicodeDecodeError):
            pass
        return f"<{self.path.suffix} file>"

    @property
    def metadata(self) -> dict[str, Any]:
        """Return file metadata."""
        file_size = 0
        try:
            if self.path.exists():
                file_size = self.path.stat().st_size
        except OSError:
            pass

        # Generate keywords from path parts and stem
        keywords = list(self.path.parts)
        if self.path.stem not in keywords:
            keywords.append(self.path.stem)

        # Split compound keywords (e.g. context_selector -> context, selector)
        extra_keywords = []
        for kw in keywords:
            if "_" in kw:
                extra_keywords.extend(kw.split("_"))
            if "-" in kw:
                extra_keywords.extend(kw.split("-"))

        # Filter out empty strings and very short keywords from splits
        keywords = [k for k in keywords + extra_keywords if k and len(k) > 2]

        return {
            "mention_count": self.mention_count,
            "mtime": self.mtime,
            "file_type": self.path.suffix[1:] if self.path.suffix else "unknown",
            "file_size": file_size,
            "path": str(self.path),
            "keywords": keywords,
        }

    @property
    def identifier(self) -> str:
        """Return unique identifier for this file."""
        return str(self.path)

    def __repr__(self) -> str:
        return f"FileItem({self.path})"
