"""Probe for whole-file reads on server-side multipart upload streams.

The upload routes must never load a whole part into memory: werkzeug spools
parts over 500 kB to a temp file, and a 256 MiB request would otherwise be held
in server RSS. Guarding ``FileStorage.read`` only catches calls whose immediate
caller is the route module, so a read inside a helper (``uploaded_file_size``)
or a direct ``file.stream.read()`` would slip through.

Wrapping the stream that werkzeug's multipart parser hands to each
``FileStorage`` catches every ``read`` regardless of the caller, and records
how much was requested.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import IO

    import pytest

#: Largest read a streaming copy may request. ``shutil.copyfileobj`` uses
#: 64 KiB chunks; anything approaching the 50 MB per-file limit is a whole-file
#: read in disguise.
MAX_STREAM_READ = 1024 * 1024


class RecordingStream:
    """Proxy around a part's stream that records every ``read(size)``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.read_sizes: list[int] = []

    def read(self, size: int = -1, *args: Any, **kwargs: Any) -> Any:
        self.read_sizes.append(size)
        return self._inner.read(size, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@contextlib.contextmanager
def record_server_stream_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[RecordingStream]]:
    """Record reads on every part parsed by the server.

    Only the server-side parser is patched: the test client builds its own
    ``FileStorage`` objects from ``werkzeug.datastructures``, so client-side
    encoding reads are not recorded.
    """
    import werkzeug.formparser as formparser
    from werkzeug.datastructures import FileStorage

    streams: list[RecordingStream] = []

    class RecordingFileStorage(FileStorage):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            stream = RecordingStream(self.stream)
            self.stream = cast("IO[bytes]", stream)
            streams.append(stream)

    monkeypatch.setattr(formparser, "FileStorage", RecordingFileStorage)
    yield streams
