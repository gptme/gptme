"""An empty GPTME_ALLOW_HOSTS blocks every host, like ``--allow-hosts ""``."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gptme.cli.main import main


class _Stop(Exception):
    """Ends the command once the host list has been handed to the config."""


@pytest.mark.parametrize(
    ("env", "args", "expected"),
    [
        (None, [], None),
        ("", [], []),
        ("docs.example.com", [], ["docs.example.com"]),
        (None, ["--allow-hosts", ""], []),
        ("", ["--allow-hosts", "docs.example.com"], ["docs.example.com"]),
        # A resolved value always wins over the environment.
        ("docs.example.com", ["--allow-hosts", ""], []),
        (
            "other.example.com",
            ["--allow-hosts", "docs.example.com"],
            ["docs.example.com"],
        ),
    ],
)
def test_allow_hosts_from_env(
    env: str | None,
    args: list[str],
    expected: list[str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The command reads every option from GPTME_<OPTION> (auto_envvar_prefix), so an
    # ambient GPTME_WORKSPACE, GPTME_RESUME or GPTME_AGENT_PROFILE could stop it
    # before it reaches the config call.
    for name in [n for n in os.environ if n.startswith("GPTME_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.chdir(tmp_path)
    with patch("gptme.config.setup_config_from_cli", side_effect=_Stop) as setup:
        result = CliRunner().invoke(
            main, ["-n", *args, "hello"], env={"GPTME_ALLOW_HOSTS": env}
        )
    # Only _Stop is expected; any other exception is the real cause of a missing call.
    assert isinstance(result.exception, _Stop), result.output
    setup.assert_called_once()
    assert setup.call_args.kwargs["allow_hosts"] == expected
