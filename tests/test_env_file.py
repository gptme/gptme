"""Tests for loading the user's own ``.env`` file."""

import os
import sys

import pytest

from gptme.util import env_file

MARKER = "GPTME_DOTENV_MARKER"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    # Would turn every load into a no-op and the negative tests into passes.
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv(MARKER, "")  # restored after the test
    monkeypatch.delenv(MARKER)
    return home


def _repo_with_dotenv(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text(f"{MARKER}=repo\n")
    return repo


def _install_at(monkeypatch, package_root):
    module = package_root / "gptme" / "util" / "env_file.py"
    monkeypatch.setattr(env_file, "__file__", str(module))


@pytest.mark.parametrize("frozen", [True, False])
def test_working_directory_dotenv_is_not_loaded(tmp_path, monkeypatch, home, frozen):
    repo = _repo_with_dotenv(tmp_path)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    _install_at(monkeypatch, tmp_path / "install")

    env_file.load_user_dotenv()

    assert MARKER not in os.environ


def test_dotenv_of_the_project_holding_the_virtualenv_is_not_loaded(
    tmp_path, monkeypatch, home
):
    repo = _repo_with_dotenv(tmp_path)
    _install_at(monkeypatch, repo / ".venv" / "lib" / "python" / "site-packages")

    env_file.load_user_dotenv()

    assert MARKER not in os.environ


def test_source_checkout_dotenv_is_loaded(tmp_path, monkeypatch, home):
    checkout = _repo_with_dotenv(tmp_path)
    _install_at(monkeypatch, checkout)

    env_file.load_user_dotenv()

    assert os.environ[MARKER] == "repo"


@pytest.mark.parametrize("frozen", [True, False])
def test_home_dotenv_is_loaded(monkeypatch, home, frozen):
    (home / ".env").write_text(f"{MARKER}=home\n")
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    _install_at(monkeypatch, home / "tools" / "site-packages")

    env_file.load_user_dotenv()

    assert os.environ[MARKER] == "home"


@pytest.mark.parametrize("frozen", [True, False])
def test_home_dotenv_is_loaded_for_system_install(tmp_path, monkeypatch, home, frozen):
    (home / ".env").write_text(f"{MARKER}=home\n")
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    _install_at(
        monkeypatch, tmp_path / "usr" / "local" / "lib" / "python" / "site-packages"
    )

    env_file.load_user_dotenv()

    assert os.environ[MARKER] == "home"


def test_config_dotenv_is_loaded_when_home_dotenv_is_missing(
    tmp_path, monkeypatch, home
):
    config_dir = home / ".config" / "gptme"
    config_dir.mkdir(parents=True)
    (config_dir / ".env").write_text(f"{MARKER}=config\n")
    _install_at(
        monkeypatch, tmp_path / "usr" / "local" / "lib" / "python" / "site-packages"
    )

    env_file.load_user_dotenv()

    assert os.environ[MARKER] == "config"


def test_later_dotenv_fills_keys_the_first_file_left_unset(tmp_path, monkeypatch, home):
    """Each existing candidate is loaded; earlier files win on collisions."""
    checkout = _repo_with_dotenv(tmp_path)
    _install_at(monkeypatch, checkout)
    (home / ".env").write_text(f"{MARKER}=home\nOTHER=home\n")
    config_dir = home / ".config" / "gptme"
    config_dir.mkdir(parents=True)
    (config_dir / ".env").write_text("THIRD=config\n")

    env_file.load_user_dotenv()

    assert os.environ[MARKER] == "repo"
    assert os.environ["OTHER"] == "home"
    assert os.environ["THIRD"] == "config"


def test_unreadable_file_is_skipped_with_its_name(tmp_path, monkeypatch, caplog):
    bad, good = tmp_path / "bad.env", tmp_path / "good.env"
    bad.write_bytes(b"# cl\xe9 perso\nFOO_BAD=1\n")  # Latin-1 comment
    good.write_text("FOO_GOOD=1\n", encoding="utf-8")
    monkeypatch.setattr(env_file, "_candidates", lambda: [bad, good])
    monkeypatch.delenv("FOO_GOOD", raising=False)

    env_file.load_user_dotenv()

    assert os.environ.pop("FOO_GOOD") == "1"
    assert str(bad) in caplog.text
