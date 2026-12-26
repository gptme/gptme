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


@pytest.mark.parametrize(
    "token", ["file:/notes.txt", "file:///notes.txt", "FILE:/notes.txt"]
)
def test_path_check_retains_literal_filesystem_interpretation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: str
) -> None:
    from gptme.guards import secret_path

    # A filesystem consumer treats the scheme text as a directory name.
    literal = tmp_path / token
    literal.parent.mkdir()
    literal.write_text("ordinary fixture")
    monkeypatch.setattr(secret_path, "_SECRET_HOME_DIRS", (str(literal.parent),))
    assert secret_path._is_secret_path(token, tmp_path)


@pytest.mark.parametrize("prefix", ["file:", "file://", "file://localhost"])
def test_shell_expansion_is_an_additional_uri_interpretation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    from gptme.guards import secret_path

    folder = tmp_path / "ordinary"
    monkeypatch.setenv("PATH_TOKEN_EXAMPLE", str(folder))
    monkeypatch.setattr(secret_path, "_SECRET_HOME_DIRS", (str(folder),))
    assert secret_path._is_secret_path(
        f"{prefix}$PATH_TOKEN_EXAMPLE/notes.txt", tmp_path
    )


def test_literal_file_path_link_keeps_environment_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import secret_path

    folder = tmp_path / "ordinary"
    folder.mkdir()
    target = folder / "notes.txt"
    target.write_text("ordinary fixture")
    link = tmp_path / "file:" / "folder" / "link.txt"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    monkeypatch.setenv("PATH_TOKEN_EXAMPLE", "folder")
    monkeypatch.setattr(secret_path, "_SECRET_HOME_DIRS", (str(folder),))
    assert secret_path._links_to_secret("file:/$PATH_TOKEN_EXAMPLE/link.txt", tmp_path)


def test_loopback_file_uri_is_local(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    uri = path.as_uri().replace("file:///", "file://127.0.0.1/", 1)
    assert _normalize_path_token(uri) == str(path)


def test_literal_file_directory_glob_keeps_filesystem_interpretation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.guards import secret_path

    folder = tmp_path / "ordinary"
    folder.mkdir()
    target = folder / "notes.txt"
    target.write_text("ordinary fixture")
    links = tmp_path / "file:" / "folder"
    links.mkdir(parents=True)
    (links / "notes.txt").symlink_to(target)
    monkeypatch.setattr(secret_path, "_SECRET_HOME_DIRS", (str(folder),))
    assert secret_path.detect("cat file:/folder/*", tmp_path) is not None


@pytest.mark.parametrize("authority", ["myhost", "files.example.invalid"])
def test_file_uri_with_named_authority_checks_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, authority: str
) -> None:
    from gptme.guards import secret_path

    folder = tmp_path / "ordinary"
    monkeypatch.setattr(secret_path, "_SECRET_HOME_DIRS", (str(folder),))
    uri = (folder / "notes.txt").as_uri()
    uri = uri.replace("file:///", f"file://{authority}/", 1)
    assert secret_path._is_secret_path(uri, tmp_path)
