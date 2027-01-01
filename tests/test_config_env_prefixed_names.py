"""``[env]`` in a config file accepts a variable's ``GPTME_`` name too.

The docs and error messages name most settings ``GPTME_X``. Written that way in
``[env]``, they used to be ignored without a warning.
"""

from pathlib import Path

import pytest

from gptme.config import ChatConfig, Config, ProjectConfig
from gptme.config.core import resolve_model_source
from gptme.config.project import _get_project_config_cached
from gptme.config.trust import compute_project_hash
from gptme.config.user import get_user_config_env_source, load_user_config


@pytest.fixture
def user_files(tmp_path, monkeypatch):
    for name in ("CHECK", "MODEL"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(f"GPTME_{name}", raising=False)

    def write(main: str, local: str | None = None) -> str:
        path = tmp_path / "config.toml"
        path.write_text(f"[env]\n{main}\n", encoding="utf-8")
        if local is not None:
            (tmp_path / "config.local.toml").write_text(
                f"[env]\n{local}\n", encoding="utf-8"
            )
        return str(path)

    return write


def test_user_config(user_files):
    config = Config(user=load_user_config(user_files('GPTME_CHECK = "from-file"')))
    assert config.get_env("GPTME_CHECK") == "from-file"
    assert config.get_env("CHECK") == "from-file"


def test_project_and_chat_config(user_files, tmp_path):
    config = Config(user=load_user_config(user_files('CHECK = "user"')))
    config.project = ProjectConfig.from_dict({"env": {"GPTME_CHECK": "project"}})
    assert config.get_env("GPTME_CHECK") == "project"
    (tmp_path / "chat").mkdir()
    (tmp_path / "chat" / "config.toml").write_text(
        '[env]\nGPTME_CHECK = "chat"\n', encoding="utf-8"
    )
    config.chat = ChatConfig.from_logdir(tmp_path / "chat")
    assert config.get_env("GPTME_CHECK") == "chat"


def test_shell_still_wins(user_files, monkeypatch):
    config = Config(user=load_user_config(user_files('GPTME_CHECK = "file"')))
    monkeypatch.setenv("CHECK", "shell")
    assert config.get_env("GPTME_CHECK") == "shell"


def test_bare_name_wins_in_one_table(user_files):
    """It was the only one read, so files that have both keep their meaning."""
    path = user_files('GPTME_CHECK = "prefixed"\nCHECK = "bare"')
    assert Config(user=load_user_config(path)).get_env("GPTME_CHECK") == "bare"


def test_empty_bare_name_still_wins_in_one_table(user_files):
    path = user_files('CHECK = ""\nGPTME_CHECK = "1"')
    assert Config(user=load_user_config(path)).get_env("GPTME_CHECK") is None


@pytest.mark.parametrize(
    ("main", "local"), [("CHECK", "GPTME_CHECK"), ("GPTME_CHECK", "CHECK")]
)
def test_local_file_wins_whichever_name_it_uses(user_files, main, local, tmp_path):
    main_line, local_line = f'{main} = "main"', f'{local} = "local"'
    path = user_files(main_line, local_line)
    assert Config(user=load_user_config(path)).get_env("GPTME_CHECK") == "local"
    assert get_user_config_env_source("GPTME_CHECK", path) == "config.local.toml"

    project, _ = _get_project_config_cached(
        tmp_path,
        f"[env]\n{main_line}\n",
        f"[env]\n{local_line}\n",
        tmp_path / "gptme.toml",
    )
    config = Config(user=load_user_config(user_files("")), project=project)
    assert config.get_env("GPTME_CHECK") == "local"


def test_source_of_a_prefixed_name(user_files):
    path = user_files('GPTME_CHECK = "1"')
    assert get_user_config_env_source("CHECK", path) == "config.toml"


@pytest.mark.parametrize("value", ["false", "0", '""'])
def test_falsy_local_value_is_still_the_source(user_files, value):
    path = user_files('GPTME_CHECK = "1"', f"CHECK = {value}")
    assert get_user_config_env_source("CHECK", path) == "config.local.toml"


def test_project_model_beats_the_user_default(user_files):
    path = Path(user_files('OTHER = "x"'))
    path.write_text('[models]\ndefault = "openai/gpt-4o"\n', encoding="utf-8")
    config = Config(user=load_user_config(str(path)))
    config.project = ProjectConfig(env={"GPTME_MODEL": "openai/gpt-5"})
    assert resolve_model_source(config) == ("openai/gpt-5", "project")


def test_trust_approvals_stay_valid():
    """The approval covers the names as written: renaming them would revoke it."""
    env = {"GPTME_CHECK": "true"}
    project = ProjectConfig.from_dict({"env": dict(env)})
    assert project.env == env
    assert compute_project_hash(project) != compute_project_hash(
        ProjectConfig.from_dict({"env": {"CHECK": "true"}})
    )
