import sys
from pathlib import Path
from unittest.mock import patch

from gptme.util.processes import list_processes


def test_list_processes_skips_malformed_proc_stat():
    stat_map = {
        "/proc/100/stat": b"100 (my) proc) S 1 100 100\n",
        "/proc/101/stat": b"101 (truncated) S 1\n",
        "/proc/102/stat": b"no closing paren\n",
        "/proc/103/stat": b"103 (badint) S x y\n",
    }

    def fake_read_bytes(self: Path) -> bytes:
        return stat_map[str(self)]

    with (
        patch.object(sys, "platform", "linux"),
        patch("os.listdir", return_value=["100", "101", "102", "103"]),
        patch.object(Path, "read_bytes", fake_read_bytes),
    ):
        assert list_processes() == [(100, 1, 100)]
