"""Native pane targeting must retain the gptme session namespace."""

import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from gptme.tools import tmux


@pytest.fixture
def panes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[dict[str, str]]:
    if not shutil.which("tmux"):
        pytest.skip("tmux not installed")
    # Developer configuration must not change the fixture's zero-based targets.
    (tmp_path / ".tmux.conf").write_text(
        "set -g base-index 1\nset -g pane-base-index 1\n"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    socket = f"gptme-panes-{uuid.uuid4().hex}"
    run = subprocess.run

    def isolated_run(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess:
        if cmd[0] == "tmux":
            cmd = ["tmux", "-L", socket, "-f", "/dev/null", *cmd[1:]]
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(tmux.subprocess, "run", isolated_run)
    monkeypatch.setattr(tmux, "sleep", lambda _: None)

    def query(args: list[str]) -> str:
        return isolated_run(
            ["tmux", *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        first = query(
            [
                "new-session",
                "-d",
                "-s",
                "gptme_1",
                "-P",
                "-F",
                "#{pane_id}",
                "stty -echo; cat",
            ]
        )
        second = query(
            [
                "split-window",
                "-h",
                "-t",
                "gptme_1",
                "-P",
                "-F",
                "#{pane_id}",
                "stty -echo; cat",
            ]
        )
        outside = query(
            [
                "new-session",
                "-d",
                "-s",
                "unrelated",
                "-P",
                "-F",
                "#{pane_id}",
                "stty -echo; cat",
            ]
        )
        yield {"first": first, "second": second, "outside": outside}
    finally:
        # tmux 3.4 leaves the socket file behind on kill-server; unlink it so
        # each run does not leak one into $TMUX_TMPDIR/tmux-$UID.
        try:
            socket_path = isolated_run(
                ["tmux", "display-message", "-p", "#{socket_path}"],
                capture_output=True,
            ).stdout.removesuffix(b"\n")
        finally:
            isolated_run(["tmux", "kill-server"], capture_output=True)
        if socket_path:
            Path(os.fsdecode(socket_path)).unlink(missing_ok=True)


def wait_for(pane: str, marker: str) -> str:
    deadline = time.monotonic() + 3
    output = ""
    while time.monotonic() < deadline:
        output = tmux._capture_pane(pane)
        if marker in output:
            return output
        time.sleep(0.01)
    pytest.fail(f"Missing {marker!r} in {pane}: {output!r}")


def test_native_pane_sends_only_to_selected_pane(panes: dict[str, str]) -> None:
    message = tmux.send_keys(panes["first"], '"NATIVE_MARKER" Enter')
    assert message.content.startswith("Sent "), message.content
    wait_for(panes["first"], "NATIVE_MARKER")
    assert "NATIVE_MARKER" not in tmux._capture_pane(panes["second"])
    assert "NATIVE_MARKER" not in tmux._capture_pane(panes["outside"])


@pytest.mark.parametrize("target", ["1", "gptme_1", "gptme_1:0.0", "1:0.0"])
def test_session_shorthand_and_qualified_controls(
    panes: dict[str, str], target: str
) -> None:
    message = tmux.send_keys(target, "CONTROL_MARKER Enter")
    assert message.content.startswith("Sent "), message.content
    expected = panes["first"] if ":" in target else panes["second"]
    wait_for(expected, "CONTROL_MARKER")
    assert "CONTROL_MARKER" not in tmux._capture_pane(panes["outside"])


def test_native_pane_outside_namespace_is_rejected(panes: dict[str, str]) -> None:
    message = tmux.send_keys(panes["outside"], "FORBIDDEN_MARKER Enter")
    assert "outside the gptme_ session namespace" in message.content
    assert "FORBIDDEN_MARKER" not in tmux._capture_pane(panes["outside"])


def test_missing_native_pane_reports_original_target(panes: dict[str, str]) -> None:
    message = tmux.send_keys("%999999", "MISSING_MARKER Enter")
    assert "Failed" in message.content
    assert "`%999999`" in message.content
    assert "gptme_%999999" not in message.content


def test_native_pane_lookup_timeout_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(cmd, 10)

    monkeypatch.setattr(tmux.subprocess, "run", timeout)
    message = tmux.send_keys("%7", "never sent Enter")
    assert "timed out" in message.content
    assert "`%7`" in message.content


def test_ended_session_does_not_resolve_to_a_longer_name(
    panes: dict[str, str],
) -> None:
    """tmux matches ``-t`` by prefix: a gone gptme_2 must not reach gptme_20."""
    subprocess_run = tmux.subprocess.run
    subprocess_run(
        ["tmux", "new-session", "-d", "-s", "gptme_20", "echo OTHER_PANE; cat"],
        check=True,
    )
    wait_for("gptme_20", "OTHER_PANE")

    sent = tmux.send_keys("gptme_2", '"STRAY_MARKER" Enter')
    assert sent.content.startswith("Failed to send keys"), sent.content
    assert "OTHER_PANE" not in tmux.inspect_pane("gptme_2").content
    assert tmux.get_tmux_pane_cwd("gptme_2") is None

    killed = tmux.kill_session("2")
    assert killed.content.startswith("Failed to kill"), killed.content
    assert "gptme_20" in tmux.get_sessions()
    assert "STRAY_MARKER" not in tmux._capture_pane("gptme_20")

    assert tmux.kill_session("20").content.startswith("Killed")
    assert "gptme_20" not in tmux.get_sessions()


def test_inspect_pane_shorthand_stays_in_the_gptme_namespace(
    panes: dict[str, str],
) -> None:
    """``inspect-pane 2`` means gptme_2, not a session whose name starts with 2."""
    tmux.subprocess.run(
        ["tmux", "new-session", "-d", "-s", "20", "echo FOREIGN_PANE; cat"],
        check=True,
    )
    wait_for("20:", "FOREIGN_PANE")

    assert "FOREIGN_PANE" not in tmux.inspect_pane("2").content
    assert tmux.inspect_pane("1").content == tmux.inspect_pane("gptme_1").content


def test_new_session_does_not_target_a_longer_name(
    panes: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ID scan skips gptme_2_worker, so the new gptme_2 must be named exactly."""
    tmux.subprocess.run(
        ["tmux", "new-session", "-d", "-s", "gptme_2_worker", "stty -echo; cat"],
        check=True,
    )
    run_with_retry = tmux._run_tmux_command_with_retry
    targets = {}

    def record(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        targets[cmd[1]] = cmd[cmd.index("-t") + 1]
        return run_with_retry(cmd, *args, **kwargs)

    monkeypatch.setattr(tmux, "_run_tmux_command_with_retry", record)

    message = tmux.new_session("echo NEW_SESSION_MARKER")
    assert "in session gptme_2." in message.content
    assert targets == {"resize-window": "=gptme_2:", "send-keys": "=gptme_2:"}
    wait_for("gptme_2", "NEW_SESSION_MARKER")
    assert "NEW_SESSION_MARKER" not in tmux._capture_pane("gptme_2_worker")


@pytest.mark.parametrize("target", ["1", "gptme_1", "gptme_1:0", "gptme_1:0.0"])
def test_session_window_and_pane_targets_still_resolve(
    panes: dict[str, str], target: str
) -> None:
    tmux.subprocess.run(["tmux", "select-pane", "-t", panes["first"]], check=True)
    message = tmux.send_keys(target, '"TARGET_MARKER" Enter')
    assert message.content.startswith("Sent "), message.content
    wait_for(panes["first"], "TARGET_MARKER")


def test_missing_session_is_an_error_not_an_empty_pane(panes: dict[str, str]) -> None:
    """gptme/gptme#7675: a gone session read as an empty pane."""
    inspected = tmux.inspect_pane("gptme_2").content
    assert inspected.startswith("Failed to inspect tmux pane `gptme_2`"), inspected
    assert "can't find" in inspected

    waited = tmux.wait_for_output("gptme_2", timeout=5, stable_time=0).content
    assert waited.startswith("Failed to read tmux session `gptme_2`"), waited


def test_session_that_ends_while_waiting_keeps_its_last_output(
    panes: dict[str, str],
) -> None:
    tmux.subprocess.run(
        ["tmux", "new-session", "-d", "-s", "gptme_2", "echo LAST_WORDS; cat"],
        check=True,
    )
    wait_for("gptme_2", "LAST_WORDS")

    ending = threading.Timer(1, tmux.kill_session, ["gptme_2"])
    ending.start()
    try:
        waited = tmux.wait_for_output("gptme_2", timeout=30, stable_time=25).content
    finally:
        ending.join()
    assert "can no longer be read" in waited, waited
    assert "LAST_WORDS" in waited


def test_keys_that_close_the_pane_are_reported_as_sent(
    panes: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmux.subprocess.run(
        ["tmux", "new-session", "-d", "-s", "gptme_2", "read _"], check=True
    )

    def until_closed(_: float) -> None:
        deadline = time.monotonic() + 10
        while "gptme_2" in tmux.get_sessions() and time.monotonic() < deadline:
            time.sleep(0.05)

    monkeypatch.setattr(tmux, "sleep", until_closed)
    sent = tmux.send_keys("gptme_2", "Enter").content
    assert sent.startswith("Sent 'Enter' to pane `gptme_2`, but"), sent


def test_slow_tmux_does_not_replace_the_output_already_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timed_out() -> Exception:
        return subprocess.TimeoutExpired("tmux", 10)

    def answer(code: int, out: str = "", err: str = "") -> Any:
        return subprocess.CompletedProcess([], code, out, err)

    monkeypatch.setattr(tmux, "sleep", lambda _: None)

    def replies(*items: Any) -> None:
        queue = iter(items)

        def run(*_args: Any, **_kwargs: Any) -> Any:
            item = next(queue)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(tmux.subprocess, "run", run)

    replies(answer(0, "LAST_WORDS"), timed_out(), answer(1, err="can't find pane"))
    ended = tmux.wait_for_output("gptme_1", timeout=60, stable_time=30).content
    assert "can no longer be read" in ended, ended
    assert "LAST_WORDS" in ended

    replies(timed_out())
    inspected = tmux.inspect_pane("gptme_1").content
    assert inspected == "Failed to inspect tmux pane `gptme_1`: tmux timed out"

    replies(timed_out())
    unread = tmux.wait_for_output("gptme_1", timeout=0, stable_time=0).content
    assert unread.endswith("(tmux timed out); nothing was read"), unread
