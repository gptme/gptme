"""Local file-URI spellings retain the filesystem path's literal characters."""

from pathlib import Path

import pytest

from gptme.guards.secret_path import _normalize_path_token


@pytest.mark.parametrize(
    "name", ["notes.txt", "two words.txt", "hash#name.txt", "100%.txt"]
)
def test_local_file_uri_normalizes_to_literal_path(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    assert _normalize_path_token(path.as_uri()) == str(path)


def test_localhost_file_uri_is_local(tmp_path: Path) -> None:
    path = tmp_path / "two words.txt"
    uri = path.as_uri().replace("file:///", "file://localhost/", 1)
    assert _normalize_path_token(uri) == str(path)


def test_file_uri_decodes_once_and_preserves_literal_environment_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH_TOKEN_EXAMPLE", "not-the-filename")
    path = tmp_path / "$PATH_TOKEN_EXAMPLE%20.txt"
    assert _normalize_path_token(path.as_uri()) == str(path)


@pytest.mark.parametrize("token", ["notes.txt", "notes/./today.txt"])
def test_plain_paths_keep_existing_normalization(token: str) -> None:
    assert _normalize_path_token(token) == token.replace("/./", "/")


def test_plain_paths_still_expand_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH_TOKEN_EXAMPLE", str(tmp_path))
    assert _normalize_path_token("$PATH_TOKEN_EXAMPLE/notes.txt") == str(
        tmp_path / "notes.txt"
    )
