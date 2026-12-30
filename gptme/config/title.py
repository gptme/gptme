"""Who chose a conversation's display name, and whether it may be replaced.

The name itself stays in ``[chat] name``. A separate ``[title]`` table in the same
``config.toml`` describes it, so settings saves (also by older releases, which keep
tables they don't know) leave it alone. The table repeats the name it describes: if
the two differ, something that doesn't know the table wrote the name.
"""

import hashlib
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

import tomlkit

TitleOrigin = Literal["auto", "manual", "unknown"]


class TitleConflictError(ValueError):
    """The title changed since the caller read it."""


@dataclass(frozen=True)
class ChatTitle:
    """A conversation's saved title. A name nobody vouched for counts as pinned."""

    name: str | None = None
    origin: TitleOrigin = "unknown"
    pinned: bool = False
    count: int = 0

    @property
    def revision(self) -> str:
        """Opaque token that differs after every title change, also A -> B -> A.

        Except when a writer that doesn't know the ``[title]`` table (an older
        release, a hand edit) goes away and back: that leaves no trace, and the
        name is again the one the token was read with.
        """
        digest = hashlib.sha256((self.name or "").encode("utf-8", "replace"))
        return f"{self.count}-{digest.hexdigest()[:8]}"

    def require(self, revision: str | None) -> None:
        """Raise unless this is still the title that *revision* was read from."""
        if revision is not None and revision != self.revision:
            raise TitleConflictError(
                f"the title changed in the meantime (now {self.name!r}, "
                f"revision {self.revision})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "origin": self.origin,
            "pinned": self.pinned,
            "revision": self.revision,
        }


def read_title(config: Mapping[str, Any]) -> ChatTitle:
    """Read the title from a parsed config.toml, tolerating hand-edited values."""
    chat = config.get("chat")
    name = chat.get("name") if isinstance(chat, Mapping) else None
    name = str(name) if isinstance(name, str) and name else None

    record = config.get("title")
    if not isinstance(record, Mapping):
        record = {}
    count = record.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        count = 0
    if (record.get("name") or None) != name:
        # Named by an older release, by hand or before titles were recorded.
        return ChatTitle(name, "unknown", name is not None, int(count) + 1)
    origin: TitleOrigin = next(
        (o for o in get_args(TitleOrigin) if o == record.get("origin")), "unknown"
    )
    pinned = record.get("pinned")
    return ChatTitle(
        name,
        origin,
        pinned if isinstance(pinned, bool) else name is not None,
        int(count),
    )


def write_title(
    config: MutableMapping[str, Any],
    current: ChatTitle,
    name: str | None,
    origin: TitleOrigin,
    pinned: bool,
) -> ChatTitle:
    """Put a new title, following *current*, into a parsed config.toml."""
    title = ChatTitle(name or None, origin, pinned, current.count + 1)
    if title.name is None:
        config["chat"].pop("name", None)
    else:
        config["chat"]["name"] = title.name
    if not isinstance(config.get("title"), MutableMapping):
        config["title"] = tomlkit.table()
    record = config["title"]
    record["name"] = title.name or ""
    record["origin"] = title.origin
    record["pinned"] = title.pinned
    record["count"] = title.count
    return title
