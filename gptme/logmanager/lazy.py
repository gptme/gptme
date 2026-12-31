"""Stored transcripts that are read at once but parsed on first use."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from .manager import Log


@dataclass(frozen=True)
class RawTranscript:
    """The bytes of a transcript, and the stat of the file they came from."""

    path: Path
    data: bytes
    info: os.stat_result

    @classmethod
    def read(cls, path: Path) -> RawTranscript:
        path = path.resolve()
        with path.open("rb") as file:
            # Stat the descriptor: the path may be replaced after the read.
            info = os.fstat(file.fileno())
            return cls(path, file.read(), info)

    def intact(self, path: Path) -> bool:
        """Whether ``path`` is still our file, or a newer writer's version of it.

        False when it is missing, or was cut short in place (damage, unlike an
        undo or edit, which replaces the file).
        """
        try:
            now = path.stat()
        except FileNotFoundError:
            return False
        same_file = (now.st_dev, now.st_ino) == (self.info.st_dev, self.info.st_ino)
        return path.resolve() == self.path and not (
            same_file and now.st_size < len(self.data)
        )


class LazyLogs(MutableMapping[str, "Log"]):
    """Logs by name, where an entry can be a transcript that is not parsed yet.

    Names, membership and length never parse. Looking up a value does, and
    keeps the result.
    """

    def __init__(self, parse: Callable[[str, RawTranscript], Log]) -> None:
        self._parse = parse
        self._entries: dict[str, Log | RawTranscript] = {}

    def add_file(self, name: str, path: Path) -> None:
        self._entries[name] = RawTranscript.read(path)

    def entries(self) -> dict[str, Log | RawTranscript]:
        """The logs as they are now, for :meth:`restore`."""
        return dict(self._entries)

    def restore(self, entries: dict[str, Log | RawTranscript]) -> None:
        self._entries = dict(entries)

    def nothing_to_write(self, name: str, path: Path) -> bool:
        """Whether ``name`` was never looked up and ``path`` still holds it."""
        entry = self._entries.get(name)
        return isinstance(entry, RawTranscript) and entry.intact(path)

    def __getitem__(self, name: str) -> Log:
        entry = self._entries[name]
        if not isinstance(entry, RawTranscript):
            return entry
        log = self._parse(name, entry)
        # Another thread may have parsed, and then changed, this entry.
        current = self._entries[name]
        if not isinstance(current, RawTranscript):
            return current
        self._entries[name] = log
        return log

    def __setitem__(self, name: str, log: Log) -> None:
        self._entries[name] = log

    def __delitem__(self, name: str) -> None:
        del self._entries[name]

    def __contains__(self, name: object) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)
