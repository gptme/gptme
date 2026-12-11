"""The project-config cache must see edits that keep mtime and size unchanged.

Coarse-mtime filesystems (and two writes inside one timestamp tick) leave
st_mtime equal across a rewrite; an equal-size edit also keeps st_size. Pin
both to model that and check the cache still returns the new contents.
"""

import os
from pathlib import Path

import pytest

from gptme.config.project import _get_project_config_cached, get_project_config

_T = 1_800_000_000_000_000_000  # fixed mtime_ns for both writes


@pytest.fixture(autouse=True)
def _clear_cache():
    _get_project_config_cached.cache_clear()
    yield
    _get_project_config_cached.cache_clear()


def _write_pinned(path: Path, text: str) -> None:
    path.write_text(text)
    os.utime(path, ns=(_T, _T))


@pytest.mark.parametrize(
    "name", ["gptme.toml", ".github/gptme.toml", "gptme.local.toml"]
)
def test_same_tick_same_size_edit_is_seen(tmp_path: Path, name: str):
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if name == "gptme.local.toml":
        (tmp_path / "gptme.toml").write_text('files = ["base.md"]\n')

    _write_pinned(target, 'files = ["old.md"]\n')
    first = get_project_config(tmp_path, quiet=True)
    assert first is not None and first.files == ["old.md"]

    before = target.stat()
    _write_pinned(target, 'files = ["new.md"]\n')
    after = target.stat()
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)

    second = get_project_config(tmp_path, quiet=True)
    assert second is not None and second.files == ["new.md"]


def test_unchanged_config_is_served_from_cache(tmp_path: Path):
    (tmp_path / "gptme.toml").write_text('files = ["a.md"]\n')
    get_project_config(tmp_path, quiet=True)
    get_project_config(tmp_path, quiet=True)
    info = _get_project_config_cached.cache_info()
    assert (info.hits, info.misses) == (1, 1)
