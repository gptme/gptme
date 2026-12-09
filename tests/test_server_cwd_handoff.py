"""Server requests inherit completed cwd changes, never a shared Bash object."""

from __future__ import annotations

import contextvars
import shlex
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.server import session_step
from gptme.server.session_models import SessionManager, ToolExecution
from gptme.tools import ToolUse
from gptme.tools.save import execute_save_impl
from gptme.tools.shell import get_shell
from gptme.util.workspace import current_workspace, get_sandbox_root


@pytest.mark.slow
@pytest.mark.parametrize("failed_first", [False, True])
def test_separate_requests_keep_completed_cd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_first: bool
) -> None:
    root = tmp_path / "workspace"
    sub = root / "sub"
    sub.mkdir(parents=True)
    conversation = "cwd-handoff-test"
    session = SessionManager.create_session(conversation)
    config = ChatConfig(model="mock/model", workspace=root)
    manager = MagicMock()
    manager.workspace = root
    manager.log.messages = []
    manager.master_log.messages = []
    manager.current_branch = "main"
    shells = []
    seen = []

    def execute(self: ToolUse, **kwargs: object) -> list:
        seen.append((current_workspace(), get_sandbox_root()))
        if self.content == "cd":
            shell = get_shell()
            shells.append(shell)
            status, _, error = shell.run("cd -- " + shlex.quote(str(sub)))
            assert status == 0, error
            if failed_first:
                raise RuntimeError("tool failed after cd")
        else:
            list(execute_save_impl("saved in the second request", Path("rel.txt")))
        return []

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setattr(
        session_step, "prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *a, **kw: manager)
    monkeypatch.setattr(session_step, "_append_and_notify", lambda *a, **kw: None)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: True)
    monkeypatch.setattr(ToolUse, "execute", execute)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    try:
        if failed_first:
            # Both calls execute serially in the same worker after the failure.
            session.pending_tools["save"] = ToolExecution(
                "save", ToolUse("shell", [], "save"), auto_confirm=True
            )
        for name in ("cd",) if failed_first else ("cd", "save"):
            session.pending_tools[name] = ToolExecution(
                name, ToolUse("shell", [], name)
            )
            thread = contextvars.Context().run(
                session_step.start_tool_execution,
                conversation,
                session,
                name,
                None,
                "mock/model",
                config,
            )
            thread.join(timeout=10)
            assert not thread.is_alive()
        expected = root if failed_first else sub
        other = sub if failed_first else root
        assert (expected / "rel.txt").is_file()
        assert not (other / "rel.txt").exists()
        assert seen == [(root, root), (expected, root)]
    finally:
        for shell in shells:
            shell.close()
        SessionManager.remove_session(session.id)


@pytest.mark.slow
@pytest.mark.parametrize("target", ["filesystem-root", "parent"])
def test_cd_outside_workspace_keeps_sandbox_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    destination = Path("/") if target == "filesystem-root" else tmp_path
    conversation = "cwd-sandbox-root-" + target
    session = SessionManager.create_session(conversation)
    config = ChatConfig(model="mock/model", workspace=root)
    manager = MagicMock()
    manager.workspace = root
    manager.log.messages = []
    manager.master_log.messages = []
    manager.current_branch = "main"
    shells = []
    seen = []

    def execute(self: ToolUse, **kwargs: object) -> list:
        seen.append((current_workspace(), get_sandbox_root()))
        if self.content == "cd":
            shell = get_shell()
            shells.append(shell)
            status, _, error = shell.run("cd -- " + shlex.quote(str(destination)))
            assert status == 0, error
        return []

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setattr(
        session_step, "prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *a, **kw: manager)
    monkeypatch.setattr(session_step, "_append_and_notify", lambda *a, **kw: None)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: True)
    monkeypatch.setattr(ToolUse, "execute", execute)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    try:
        for name in ("cd", "next"):
            session.pending_tools[name] = ToolExecution(
                name, ToolUse("shell", [], name)
            )
            thread = contextvars.Context().run(
                session_step.start_tool_execution,
                conversation,
                session,
                name,
                None,
                "mock/model",
                config,
            )
            thread.join(timeout=10)
            assert not thread.is_alive()
        # The completed cd is handed off, but the sandbox root stays pinned to
        # the configured workspace even when the new cwd is / or its parent.
        assert seen == [(root, root), (destination.resolve(), root)]
    finally:
        for shell in shells:
            shell.close()
        SessionManager.remove_session(session.id)


def test_nonzero_shell_does_not_report_tool_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.tools.shell import execute_shell_impl

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    try:
        outputs = list(execute_shell_impl("false", logdir=None))
    finally:
        get_shell().close()
    assert outputs
    metadata = outputs[-1].metadata or {}
    # Nonzero grep/diff exits are not tool failures; they only suppress the
    # server cwd handoff.
    assert "tool_status" not in metadata
    assert metadata.get("cwd_handoff_failed") is True


@pytest.mark.slow
@pytest.mark.parametrize("serial", [False, True])
def test_nonzero_shell_does_not_move_later_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, serial: bool
) -> None:
    from gptme.server.session_models import ToolStatus

    (tmp_path / "sub").mkdir()
    conversation = "cwd-nonzero"
    session = SessionManager.create_session(conversation)
    config = ChatConfig(model="mock/model", workspace=tmp_path)
    manager = MagicMock()
    manager.workspace = tmp_path
    manager.log.messages = []
    manager.master_log.messages = []
    manager.current_branch = "main"
    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    from gptme.tools import init_tools

    monkeypatch.setattr(
        session_step,
        "prepare_execution_environment",
        lambda **kw: init_tools(allowlist=["shell", "save"]),
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *a, **kw: manager)
    monkeypatch.setattr(session_step, "_append_and_notify", lambda *a, **kw: None)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: True)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    cd = ToolExecution("cd", ToolUse("shell", [], "cd sub; false"), auto_confirm=True)
    save = ToolExecution(
        "save", ToolUse("save", ["rel.txt"], "saved"), auto_confirm=True
    )

    def launch(name: str) -> None:
        thread = contextvars.Context().run(
            session_step.start_tool_execution,
            conversation,
            session,
            name,
            None,
            "mock/model",
            config,
        )
        thread.join(timeout=10)
        assert not thread.is_alive()

    try:
        session.pending_tools["cd"] = cd
        if serial:
            session.pending_tools["save"] = save
        launch("cd")
        if not serial:
            session.pending_tools["save"] = save
            launch("save")
        assert (tmp_path / "rel.txt").is_file()
        assert not (tmp_path / "sub" / "rel.txt").exists()
        # A nonzero exit is not a tool failure; it only suppresses the cwd
        # handoff, so CLI/ACP users do not see grep/diff as FAILED.
        assert cd.status == ToolStatus.COMPLETED
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.slow
def test_failed_rollback_still_completes_serial_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.tools import init_tools
    from gptme.tools.shell import ShellSession

    (tmp_path / "sub").mkdir()
    conversation = "cwd-rollback-error"
    session = SessionManager.create_session(conversation)
    config = ChatConfig(model="mock/model", workspace=tmp_path)
    manager = MagicMock()
    manager.workspace = tmp_path
    manager.log.messages = []
    manager.master_log.messages = []
    manager.current_branch = "main"
    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setattr(
        session_step,
        "prepare_execution_environment",
        lambda **kw: init_tools(allowlist=["shell", "save"]),
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *a, **kw: manager)
    monkeypatch.setattr(session_step, "_append_and_notify", lambda *a, **kw: None)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: True)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    original_run = ShellSession.run

    def run(self, code: str, *args: Any, **kwargs: Any) -> Any:
        if code.startswith("builtin cd -- ") and "cd sub; false" not in code:
            raise RuntimeError("rollback wedge")
        return original_run(self, code, *args, **kwargs)

    monkeypatch.setattr(ShellSession, "run", run)
    session.pending_tools["cd"] = ToolExecution(
        "cd", ToolUse("shell", [], "cd sub; false"), auto_confirm=True
    )
    session.pending_tools["save"] = ToolExecution(
        "save",
        ToolUse("save", [str(tmp_path / "continued.txt")], "saved"),
        auto_confirm=True,
    )
    try:
        thread = contextvars.Context().run(
            session_step.start_tool_execution,
            conversation,
            session,
            "cd",
            None,
            "mock/model",
            config,
        )
        thread.join(timeout=10)
        assert not thread.is_alive()
        # A failed rollback must not skip tool_complete or the serial save.
        assert (tmp_path / "continued.txt").is_file()
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.slow
@pytest.mark.parametrize("failed_tool", ["save", "shell"])
def test_failure_keeps_successful_shell_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_tool: str
) -> None:
    from gptme.tools.shell import execute_shell_impl

    session = SessionManager.create_session("cwd-file-failure")
    config = ChatConfig(model="mock/model", workspace=tmp_path)
    manager = MagicMock()
    manager.workspace = tmp_path
    manager.log.messages = []
    manager.master_log.messages = []
    manager.current_branch = "main"
    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setattr(
        session_step, "prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *a, **kw: manager)
    monkeypatch.setattr(session_step, "_append_and_notify", lambda *a, **kw: None)
    monkeypatch.setattr(session_step, "_start_step_thread", lambda *a, **kw: True)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])

    def execute(self: ToolUse, **kwargs: Any) -> Any:
        if self.tool == "save":
            raise PermissionError("write failed")
        else:
            assert self.content is not None
            for message in execute_shell_impl(self.content, logdir=None):
                kwargs["on_result_message"](message)
                yield message

    monkeypatch.setattr(ToolUse, "execute", execute)
    (tmp_path / "sub").mkdir()
    for name, tool, content in (
        ("export", "shell", "export KEEP_ME=kept; kept_function() { echo kept; }"),
        ("fail", failed_tool, "cd sub; false"),
        (
            "check",
            "shell",
            'printf "%s" "$KEEP_ME" > result; kept_function > alias-result',
        ),
    ):
        session.pending_tools[name] = ToolExecution(
            name, ToolUse(tool, [], content), auto_confirm=True
        )
    try:
        thread = contextvars.Context().run(
            session_step.start_tool_execution,
            "cwd-file-failure",
            session,
            "export",
            None,
            "mock/model",
            config,
        )
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert (tmp_path / "result").read_text() == "kept"
        assert (tmp_path / "alias-result").read_text().strip() == "kept"
        assert not (tmp_path / "sub" / "result").exists()
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.slow
@pytest.mark.parametrize("disown", [False, True])
@pytest.mark.parametrize("redirect", [False, True])
def test_plain_background_job_survives_worker_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disown: bool, redirect: bool
) -> None:
    import threading
    import time

    from gptme.tools.shell import independent_shell_context, reset_background_jobs
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")

    def run() -> None:
        before = set(threading.enumerate())
        with independent_shell_context():
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            command = (
                "(sleep 0.6; echo progress; echo warning >&2; echo survived > result)"
            )
            if redirect:
                command += " > job.log 2>&1"
            command += " &"
            if disown:
                command += " disown"
            assert shell.run(command)[0] == 0
        deadline = time.monotonic() + 5
        while not (tmp_path / "result").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (tmp_path / "result").read_text().strip() == "survived"
        deadline = time.monotonic() + 5
        while shell.process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert shell.process.poll() is not None
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=5)
            assert not thread.is_alive()

    try:
        contextvars.Context().run(run)
    finally:
        reset_background_jobs()


@pytest.mark.slow
def test_transferred_background_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from gptme.tools.shell import (
        independent_shell_context,
        list_background_jobs,
        reset_background_jobs,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")

    def run() -> None:
        before = set(threading.enumerate())
        with independent_shell_context():
            start_workspace_context(tmp_path, tmp_path)
            assert get_shell().run("(sleep 0.6; exit 7) &")[0] == 0
        job = list_background_jobs()[-1]
        assert job.process.wait(timeout=5) == 7
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=5)
            assert not thread.is_alive()

    try:
        contextvars.Context().run(run)
    finally:
        reset_background_jobs()


@pytest.mark.slow
@pytest.mark.parametrize("noise", ["tick", "999999"])
@pytest.mark.parametrize("has_job", [False, True])
@pytest.mark.parametrize("noclobber", [False, True])
def test_background_output_cannot_become_job_pids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    noise: str,
    has_job: bool,
    noclobber: bool,
) -> None:
    import threading

    from gptme.tools.shell import (
        independent_shell_context,
        list_background_jobs,
        reset_background_jobs,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")

    def run() -> None:
        before = set(threading.enumerate())
        with independent_shell_context():
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            if noclobber:
                assert shell.run("set -C")[0] == 0
            if has_job:
                assert (
                    shell.run("(sleep 0.6; echo finished > result; exit 7) &")[0] == 0
                )
            original_run = shell.run

            def noisy_run(command: str, **kwargs: Any) -> Any:
                if "builtin jobs -pr" in command:
                    # Deterministically put descendant-like output on the shared
                    # stdout during enumeration, including numeric false PIDs.
                    command += (
                        f"; printf '%s\\n' {shlex.quote(noise)}; "
                        "printf 'diagnostic\\n' >&2"
                    )
                return original_run(command, **kwargs)

            monkeypatch.setattr(shell, "run", noisy_run)
        jobs = list_background_jobs()
        if has_job:
            assert len(jobs) == 1
            assert jobs[0].process.wait(timeout=5) == 7
            assert (tmp_path / "result").read_text().strip() == "finished"
            assert noise in "".join(jobs[0].stdout_buffer)
            assert "diagnostic" in "".join(jobs[0].stderr_buffer)
        else:
            assert not jobs
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=5)
            assert not thread.is_alive()

    try:
        contextvars.Context().run(run)
    finally:
        reset_background_jobs()


@pytest.mark.slow
@pytest.mark.parametrize("enumeration_fails", [False, True])
def test_job_handoff_needs_no_writable_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enumeration_fails: bool
) -> None:
    import threading

    from gptme.tools.shell import (
        independent_shell_context,
        list_background_jobs,
        reset_background_jobs,
    )
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")

    def run() -> None:
        before = set(threading.enumerate())
        with independent_shell_context():
            # Bash can write its result but the configured root is not writable.
            # Deny the state-snapshot temp file explicitly, also when tests run
            # as root. Shell creation must still succeed with no snapshot file.
            monkeypatch.setattr(
                "gptme.tools.shell.tempfile.mkstemp",
                lambda **kw: (_ for _ in ()).throw(PermissionError("read-only root")),
            )
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            assert shell._state_path is None
            assert shell.run("(sleep 0.6; echo survived > result; exit 7) &")[0] == 0
            original_run = shell.run

            def enumerate_jobs(command: str, **kwargs: Any) -> Any:
                if enumeration_fails and "builtin jobs -pr" in command:
                    raise OSError("job enumeration unavailable")
                return original_run(command, **kwargs)

            monkeypatch.setattr(shell, "run", enumerate_jobs)
        jobs = list_background_jobs()
        assert len(jobs) == 1
        status = jobs[0].process.wait(timeout=5)
        assert status == (-1 if enumeration_fails else 7)
        assert (tmp_path / "result").read_text().strip() == "survived"
        if enumeration_fails:
            assert "enumeration" in "".join(jobs[0].stderr_buffer)
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=5)
            assert not thread.is_alive()

    try:
        contextvars.Context().run(run)
    finally:
        reset_background_jobs()


@pytest.mark.slow
def test_closed_worker_shell_can_be_collected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import weakref

    from gptme.tools.shell import independent_shell_context
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")

    def run() -> Any:
        with independent_shell_context():
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            assert shell.run("echo retained output")[0] == 0
            reference = weakref.ref(shell)
        return reference

    reference = contextvars.Context().run(run)
    gc.collect()
    assert reference() is None


@pytest.mark.slow
def test_disowned_binary_output_survives_worker_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import threading
    import time

    from gptme.tools.shell import independent_shell_context
    from gptme.util.workspace import start_workspace_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    failures: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", failures.append)
    script = (
        "import os, time; from pathlib import Path; time.sleep(0.5); "
        "[(os.write(fd, b'\\xff' * 4096), time.sleep(0.01)) "
        "for _ in range(32) for fd in (1, 2)]; "
        "Path('result').write_text('finished')"
    )

    def run() -> None:
        before = set(threading.enumerate())
        with independent_shell_context():
            start_workspace_context(tmp_path, tmp_path)
            shell = get_shell()
            assert (
                shell.run(
                    f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} & disown"
                )[0]
                == 0
            )
        deadline = time.monotonic() + 5
        while not (tmp_path / "result").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        for thread in set(threading.enumerate()) - before:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert not failures
        assert (tmp_path / "result").read_text() == "finished"

    contextvars.Context().run(run)


def test_symlink_noop_does_not_consume_publish_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import session_cwd
    from gptme.util.workspace import _shell_var

    workspace = tmp_path / "link"
    workspace.symlink_to(tmp_path, target_is_directory=True)
    sub = tmp_path / "sub"
    sub.mkdir()
    conversation = "cwd-symlink"
    session = SessionManager.create_session(conversation)
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])

    def run() -> None:
        noop = session_cwd.start_cwd(conversation, "main", workspace)
        changed = session_cwd.start_cwd(conversation, "main", workspace)
        shell = MagicMock()
        shell._cwd = str(tmp_path)
        shell.get_cwd.return_value = tmp_path
        _shell_var.set(shell)
        session_cwd.publish_cwd(conversation, "main", session, 0, noop, "noop")
        assert noop[0].revision == noop[1]
        shell._cwd = str(sub)
        shell.get_cwd.return_value = sub
        session_cwd.publish_cwd(conversation, "main", session, 0, changed, "cd")
        assert changed[0].cwd == sub

    try:
        contextvars.Context().run(run)
    finally:
        SessionManager.remove_session(session.id)


def test_continuation_does_not_inherit_worker_shell_ownership() -> None:
    import threading

    from gptme.hooks import current_conversation_id
    from gptme.tools.shell import (
        _register_conversation_shell,
        close_conversation_shell,
        independent_shell_context,
    )
    from gptme.util.workspace import _shell_var

    shell = MagicMock()
    conversation = "cwd-continuation-owner"

    def run() -> None:
        with independent_shell_context():
            current_conversation_id.set(conversation)
            ctx = contextvars.copy_context()
            thread = threading.Thread(
                target=ctx.run, args=(_register_conversation_shell, shell)
            )
            thread.start()
            thread.join(timeout=5)
            assert not thread.is_alive()
            _shell_var.set(None)
        close_conversation_shell(conversation)
        shell.close.assert_called_once()

    contextvars.Context().run(run)


@pytest.mark.parametrize(
    "revoke", ["epoch", "interrupt", "tool", "removed", "superseded"]
)
def test_stale_worker_cannot_publish(
    tmp_path: Path, revoke: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import session_cwd
    from gptme.util.workspace import _shell_var

    sub = tmp_path / "sub"
    sub.mkdir()
    conversation = "cwd-stale-" + revoke
    session = SessionManager.create_session(conversation)
    snapshot = session_cwd.start_cwd(conversation, "main", tmp_path, bind=False)
    shell = MagicMock()
    shell._cwd = str(sub)
    shell.get_cwd.return_value = sub
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])

    def run() -> None:
        _shell_var.set(shell)
        if revoke == "epoch":
            session.step_seq += 1
        elif revoke == "interrupt":
            session.interrupted = True
        elif revoke == "tool":
            session._revoked_tools.add("tool")
        elif revoke == "removed":
            SessionManager.remove_session(session.id)
        else:
            snapshot[0].revision += 1
        session_cwd.publish_cwd(conversation, "main", session, 0, snapshot, "tool")
        assert snapshot[0].cwd == tmp_path

    try:
        contextvars.Context().run(run)
    finally:
        SessionManager.remove_session(session.id)
        session_cwd.clear_cwd(conversation)


def test_cwd_is_branch_and_conversation_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import session_cwd
    from gptme.util.workspace import _shell_var

    sub = tmp_path / "sub"
    sub.mkdir()
    session = SessionManager.create_session("cwd-scoped")
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])

    def run() -> None:
        snapshot = session_cwd.start_cwd("cwd-scoped", "main", tmp_path)
        shell = MagicMock()
        shell._cwd = str(sub)
        shell.get_cwd.return_value = sub
        _shell_var.set(shell)
        session_cwd.publish_cwd("cwd-scoped", "main", session, 0, snapshot, "tool")
        assert session_cwd.start_cwd("cwd-scoped", "main", tmp_path)[2] == sub
        assert session_cwd.start_cwd("cwd-scoped", "other", tmp_path)[2] == tmp_path
        assert session_cwd.start_cwd("cwd-other", "main", tmp_path)[2] == tmp_path
        # A reconfigured workspace invalidates the old handoff.
        assert session_cwd.start_cwd("cwd-scoped", "main", sub)[2] == sub
        assert session_cwd.start_cwd("cwd-scoped", "main", tmp_path)[2] == tmp_path

    try:
        contextvars.Context().run(run)
    finally:
        SessionManager.remove_session(session.id)
        session_cwd.clear_cwd("cwd-other")


def test_deleted_cwd_falls_back_to_fixed_workspace(tmp_path: Path) -> None:
    from gptme.server import session_cwd

    sub = tmp_path / "sub"
    sub.mkdir()
    try:
        snapshot = session_cwd.start_cwd("cwd-deleted", "main", tmp_path, bind=False)
        snapshot[0].cwd = sub
        sub.rmdir()
        fresh = session_cwd.start_cwd("cwd-deleted", "main", tmp_path, bind=False)
        assert fresh[2] == tmp_path
        assert fresh[1] > snapshot[1]
    finally:
        session_cwd.clear_cwd("cwd-deleted")


def test_new_worker_drops_inherited_shell_and_promoted_cwd(tmp_path: Path) -> None:
    from gptme.server import session_cwd
    from gptme.util.workspace import (
        _promoted_next_cwd,
        _promoted_next_state,
        _shell_var,
        _workspace_override,
    )

    def run() -> None:
        _shell_var.set(MagicMock())
        _promoted_next_cwd.set("/not-this-workspace")
        _workspace_override.set("/not-this-workspace")
        _promoted_next_state.set("cd /not-this-workspace; export BAD_INHERIT=1")
        session_cwd.start_cwd("cwd-inherited", "main", tmp_path)
        assert _shell_var.get() is None
        assert _promoted_next_cwd.get() is None
        assert _promoted_next_state.get() is None
        assert current_workspace() == tmp_path
        assert get_sandbox_root() == tmp_path

    try:
        contextvars.Context().run(run)
    finally:
        session_cwd.clear_cwd("cwd-inherited")


@pytest.mark.slow
def test_overlapping_shells_are_private_and_first_publish_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from gptme.server import session_cwd
    from gptme.tools.shell import independent_shell_context

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    session = SessionManager.create_session("cwd-overlap")
    ready = threading.Barrier(2)
    published = threading.Event()
    shells = []
    failures = []

    def run(name: str) -> None:
        try:
            with independent_shell_context():
                snapshot = session_cwd.start_cwd("cwd-overlap", "main", tmp_path)
                shell = get_shell()
                shells.append(shell)
                dest = tmp_path / name
                dest.mkdir()
                ready.wait(timeout=5)
                assert shell.run("cd -- " + shlex.quote(str(dest)))[0] == 0
                if name == "late":
                    assert published.wait(timeout=5)
                session_cwd.publish_cwd(
                    "cwd-overlap", "main", session, 0, snapshot, name
                )
                if name == "first":
                    published.set()
                assert shell.get_cwd() == dest
        except BaseException as exc:
            failures.append(exc)

    threads = [
        threading.Thread(target=contextvars.Context().run, args=(run, name))
        for name in ("first", "late")
    ]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()
        assert not failures
        assert len(shells) == 2 and shells[0] is not shells[1]
        assert all(shell.process.poll() is not None for shell in shells)
        assert (
            session_cwd.start_cwd("cwd-overlap", "main", tmp_path, bind=False)[2]
            == tmp_path / "first"
        )
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.slow
def test_promotion_never_publishes_background_cd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from gptme.server import session_cwd
    from gptme.tools.shell import (
        execute_shell_impl,
        independent_shell_context,
        list_background_jobs,
        reset_background_jobs,
    )

    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.05")
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    session = SessionManager.create_session("cwd-promotion")
    sub = tmp_path / "sub"
    sub.mkdir()

    def run() -> None:
        with independent_shell_context():
            snapshot = session_cwd.start_cwd("cwd-promotion", "main", tmp_path)
            before = set(threading.enumerate())
            outputs = list(
                execute_shell_impl(
                    "cd -- " + shlex.quote(str(sub)) + "; sleep 0.5",
                    logdir=None,
                    timeout=3,
                )
            )
            assert "Promoted to background shell job" in outputs[-1].content
            session_cwd.publish_cwd(
                "cwd-promotion", "main", session, 0, snapshot, "tool"
            )
            assert current_workspace() == tmp_path
            # A serial follow-on must not launder a promoted prefix cd.
            shell = get_shell()
            assert shell.run("pwd")[1] == str(tmp_path)
            session_cwd.publish_cwd(
                "cwd-promotion", "main", session, 0, snapshot, "next"
            )
            jobs = list_background_jobs()
            assert jobs
            jobs[-1].process.wait(timeout=5)
            for thread in set(threading.enumerate()) - before:
                if thread.name.endswith("(publish)"):
                    thread.join(timeout=5)
                    assert not thread.is_alive()
            from gptme.util.workspace import _shell_var

            # Check while the worker is still alive: cleanup must not mask
            # accidental adoption of the now-completed promoted shell.
            assert _shell_var.get() is shell
            session_cwd.publish_cwd(
                "cwd-promotion", "main", session, 0, snapshot, "tool"
            )
            assert snapshot[0].cwd == tmp_path

    try:
        contextvars.Context().run(run)
    finally:
        reset_background_jobs()
        SessionManager.remove_session(session.id)


@pytest.mark.slow
@pytest.mark.timeout(40)
def test_http_turns_save_relative_to_completed_cd(
    setup_conversation,
    event_listener,
    wait_for_event,
    mock_generation,
    auth_headers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import requests

    from gptme.logmanager import LogManager

    port, conversation, session_id = setup_conversation
    root = LogManager.load(conversation, lock=False).workspace
    sub = root / "sub"
    sub.mkdir()
    monkeypatch.setenv("GPTME_SANDBOX", "none")
    monkeypatch.setenv("GPTME_SHELL_MEMORY_GUARD", "0")
    url = f"http://localhost:{port}/api/v2/conversations/{conversation}"
    cd = ToolUse("shell", [], "cd -- " + shlex.quote(str(sub)))
    save = ToolUse("save", ["rel.txt"], "saved by the second HTTP turn")
    stream = mock_generation(
        [
            cd.to_output("markdown"),
            "Directory changed.",
            save.to_output("markdown"),
            "File saved.",
        ]
    )
    monkeypatch.setattr(session_step, "_stream", stream)
    for prompt in ("Enter sub", "Save rel.txt"):
        response = requests.post(
            url, headers=auth_headers, json={"role": "user", "content": prompt}
        )
        assert response.status_code == 200
        response = requests.post(
            url + "/step",
            headers=auth_headers,
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "auto_confirm": 1,
            },
        )
        assert response.status_code == 200
        assert wait_for_event(event_listener, "tool_complete")
        assert wait_for_event(event_listener, "step_complete")
    assert (sub / "rel.txt").read_text().strip() == "saved by the second HTTP turn"
    assert not (root / "rel.txt").exists()


def test_last_owner_cleanup_does_not_survive_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import session_cwd
    from gptme.util.workspace import _shell_var

    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    first = SessionManager.create_session("cwd-lifecycle")
    second = SessionManager.create_session("cwd-lifecycle")
    sub = tmp_path / "sub"
    sub.mkdir()
    snapshot = session_cwd.start_cwd("cwd-lifecycle", "main", tmp_path, bind=False)
    snapshot[0].cwd = sub
    SessionManager.remove_session(first.id)
    assert (
        session_cwd.start_cwd("cwd-lifecycle", "main", tmp_path, bind=False)[2] == sub
    )
    SessionManager.remove_session(second.id)
    replacement = SessionManager.create_session("cwd-lifecycle")
    try:
        fresh = session_cwd.start_cwd("cwd-lifecycle", "main", tmp_path, bind=False)
        assert fresh[2] == tmp_path
        assert fresh[0] is not snapshot[0]

        late_cwd = tmp_path / "late"
        late_cwd.mkdir()
        stale_cwd, stale_revision = snapshot[0].cwd, snapshot[0].revision

        def late_publish() -> None:
            shell = MagicMock()
            shell._cwd = str(late_cwd)
            shell.get_cwd.return_value = late_cwd
            _shell_var.set(shell)
            session_cwd.publish_cwd(
                "cwd-lifecycle", "main", second, 0, snapshot, "late"
            )

        contextvars.Context().run(late_publish)
        assert snapshot[0].cwd == stale_cwd
        assert snapshot[0].revision == stale_revision
        assert fresh[0].cwd == tmp_path
    finally:
        SessionManager.remove_session(replacement.id)
