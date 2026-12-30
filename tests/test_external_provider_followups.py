"""Regressions for retained provider diagnostics and scan semantics (#5700)."""

from unittest.mock import patch

import pytest

from gptme.server import external_sessions as ext


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("missing transcript", name="gptme_sessions.transcript"),
        ImportError("missing discovery symbol", name="gptme_sessions.discovery"),
    ],
)
def test_installed_incompatible_package_is_import_failed(error: ImportError) -> None:
    with (
        patch.object(ext, "ExternalSessionProvider", side_effect=error),
        patch.object(ext.shutil, "which", return_value=None),
    ):
        status = ext._detect_external_session_provider()
    assert status.reason == "import_failed"
    assert "Reinstall" in status.unavailable_error()["hint"]


def test_pathless_cli_records_are_not_counted_as_transcript_read_attempts() -> None:
    provider = ext.CLIExternalSessionProvider()
    with (
        patch.object(provider, "_discover_paths", return_value=[{}, {"path": ""}]),
        patch.object(provider, "_read_transcript_cli") as read,
        pytest.raises(ext.ExternalSessionScanError, match="no transcript paths"),
    ):
        provider.list_sessions()
    read.assert_not_called()


def test_pathless_records_do_not_inflate_failed_read_count() -> None:
    provider = ext.CLIExternalSessionProvider()
    with (
        patch.object(provider, "_discover_paths", return_value=[{}, {"path": "/bad"}]),
        patch.object(provider, "_read_transcript_cli", return_value=None),
        pytest.raises(ext.ExternalSessionScanError, match="1 external session"),
    ):
        provider.list_sessions()


def test_single_corrupt_transcript_is_reported_without_claiming_shared_failure() -> (
    None
):
    provider = ext.CLIExternalSessionProvider()
    with (
        patch.object(provider, "_discover_paths", return_value=[{"path": "/bad"}]),
        patch.object(provider, "_read_transcript_cli", return_value=None),
        pytest.raises(ext.ExternalSessionScanError, match="1 external session"),
    ):
        provider.list_sessions()


@pytest.mark.parametrize("executable", ["", None])
def test_tied_to_server_without_interpreter_runs_the_command_unwrapped(
    executable: str | None,
) -> None:
    """sys.executable can be empty or None in embedded hosts: don't wrap with it."""
    cmd = ["gptme-sessions", "--version"]
    with (
        patch.object(ext.sys, "platform", "linux"),
        patch.object(ext.sys, "executable", executable),
        patch.object(ext.shutil, "which", return_value="/usr/bin/gptme-sessions"),
    ):
        assert ext._tied_to_server(cmd) == cmd
