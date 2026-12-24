"""An empty GPTME_ALLOW_HOSTS blocks every host, like ``--allow-hosts ""``."""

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
    ],
)
def test_allow_hosts_from_env(
    env: str | None,
    args: list[str],
    expected: list[str] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    monkeypatch.chdir(tmp_path)
    with patch("gptme.config.setup_config_from_cli", side_effect=_Stop) as setup:
        CliRunner().invoke(main, ["-n", *args, "hello"], env={"GPTME_ALLOW_HOSTS": env})
    setup.assert_called_once()
    assert setup.call_args.kwargs["allow_hosts"] == expected
