"""Project-configured shell hooks for lifecycle events."""

import logging
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

from ..config import ChatConfig, ScriptHookConfig
from ..llm.models import get_default_model
from ..logmanager import LogManager
from ..message import Message
from ..util.win_pipe import taskkill_path
from .registry import register_hook
from .types import HookType

logger = logging.getLogger(__name__)

_WINDOWS_CREATE_NEW_PROCESS_GROUP = 0x00000200
_MAX_OUTPUT_LOG_BYTES = 4096
_PROCESS_REAP_TIMEOUT = 5
_SCRIPT_HOOK_EVENTS = {
    HookType.SESSION_START.value: HookType.SESSION_START,
    HookType.SESSION_END.value: HookType.SESSION_END,
    HookType.TURN_BLOCKED.value: HookType.TURN_BLOCKED,
}
_TURN_BLOCKED_ENV_KEYS = (
    "GPTME_TURN_BLOCKED_KIND",
    "GPTME_TURN_BLOCKED_SUMMARY",
    "GPTME_TURN_BLOCKED_TOOL",
)
# Elicitation summaries embed the full request prompt, which can be arbitrarily
# large. Bound what we export so Popen never fails on the OS environment limit.
_MAX_TURN_BLOCKED_ENV_VALUE = 4096


def _env_safe(value: str, limit: int = _MAX_TURN_BLOCKED_ENV_VALUE) -> str:
    """Make a value safe to place in a subprocess environment.

    Environment entries cannot contain NUL bytes, and an unbounded prompt can
    exceed the OS limit and make ``Popen`` fail before the hook command starts.
    """
    value = value.replace("\x00", "")
    if len(value) > limit:
        value = value[: limit - 3] + "..."
    return value


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    """Terminate a timed-out shell and its descendants."""
    if sys.platform == "win32":
        try:
            result = subprocess.run(
                [
                    taskkill_path(),
                    "/F",
                    "/T",
                    "/PID",
                    str(process.pid),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(
                f"failed to launch taskkill for process tree {process.pid}"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"taskkill failed for process tree {process.pid} "
                f"with exit code {result.returncode}"
            )
        return

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        process.kill()


def _run_script_hook(
    hook: ScriptHookConfig,
    workspace: Path,
    *,
    logdir: Path | None = None,
    model: str | None = None,
    extra_env: dict[str, str] | None = None,
    disconnect_stdin: bool = False,
    conversation_workspace: Path | None = None,
) -> None:
    env = {
        **os.environ,
        "GPTME_HOOK_EVENT": hook.event,
        "GPTME_WORKSPACE": str(conversation_workspace or workspace),
    }
    # Session events carry a logdir/model; observation events such as
    # turn.blocked have neither, so only export them when known and never
    # inherit a stale value from the parent process environment.
    if logdir is not None:
        env["GPTME_LOGDIR"] = str(logdir)
    else:
        env.pop("GPTME_LOGDIR", None)
    if model is not None:
        env["GPTME_MODEL"] = model
    else:
        env.pop("GPTME_MODEL", None)
    # Drop event-specific values inherited from a parent process (e.g. a hook
    # that launches a nested gptme) before adding the current payload.
    for key in _TURN_BLOCKED_ENV_KEYS:
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    with tempfile.TemporaryFile(
        encoding="utf-8", errors="replace", mode="w+t"
    ) as output:
        process = subprocess.Popen(
            hook.command,
            shell=True,
            cwd=workspace,
            env=env,
            stdout=output,
            stderr=output,
            # Observation hooks fire alongside the human confirmation or
            # elicitation prompt. If the command read the inherited stdin it
            # could consume the answer meant for that prompt, so give it an
            # empty stdin instead.
            stdin=subprocess.DEVNULL if disconnect_stdin else None,
            text=True,
            start_new_session=sys.platform != "win32",
            creationflags=(
                _WINDOWS_CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
            ),
        )
        try:
            process.wait(timeout=hook.timeout)
        except subprocess.TimeoutExpired:
            try:
                _terminate_process_tree(process)
            except Exception:
                logger.exception(
                    "Script hook %s timed out after %ds and its process tree "
                    "could not be terminated: %s",
                    hook.event,
                    hook.timeout,
                    hook.command,
                )
                # Tree termination is the only operation that can account for
                # descendants. If that OS primitive fails, still stop and reap
                # the tracked shell before surfacing the incomplete cleanup.
                try:
                    process.kill()
                except OSError:
                    logger.exception(
                        "Failed to terminate tracked script hook process %d",
                        process.pid,
                    )
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    logger.error(
                        "Tracked script hook process %d did not exit after kill",
                        process.pid,
                    )
                raise
            try:
                process.wait(timeout=_PROCESS_REAP_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.error(
                    "Script hook process %d did not exit within %ds after process-tree kill",
                    process.pid,
                    _PROCESS_REAP_TIMEOUT,
                )
            logger.warning(
                "Script hook %s timed out after %ds: %s",
                hook.event,
                hook.timeout,
                hook.command,
            )
            return
        except Exception as exc:
            _terminate_process_tree(process)
            process.wait()
            logger.warning("Script hook %s failed: %s", hook.event, exc)
            return
        except BaseException:
            # Ctrl-C: the hook runs in its own session, so SIGINT never reached
            # it. Stop it before the interrupt propagates, or it keeps running
            # unwatched after trigger_hook swallows the KeyboardInterrupt.
            try:
                _terminate_process_tree(process)
            except Exception:
                # e.g. taskkill missing or failing on Windows. Do not let that
                # replace the interrupt: kill the tracked shell directly.
                logger.exception(
                    "Failed to terminate script hook process tree %d after interrupt",
                    process.pid,
                )
                try:
                    process.kill()
                except OSError:
                    logger.exception(
                        "Failed to kill script hook process %d after interrupt",
                        process.pid,
                    )
            try:
                process.wait(timeout=_PROCESS_REAP_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.error(
                    "Script hook process %d did not exit after interrupt",
                    process.pid,
                )
            raise

        if process.returncode != 0:
            output.seek(0)
            logger.warning(
                "Script hook %s failed (exit %d): %s",
                hook.event,
                process.returncode,
                output.read(_MAX_OUTPUT_LOG_BYTES).strip(),
            )


def _current_model(logdir: Path) -> str:
    """Resolve the effective model at trigger time, including `/model` changes."""
    chat_model = ChatConfig.from_logdir(logdir).model
    if chat_model:
        return chat_model
    default_model = get_default_model()
    return default_model.full if default_model else ""


def _register_script_hook(
    hook: ScriptHookConfig,
    workspace: Path,
    order: int,
    *,
    project: bool,
) -> None:
    hook_type = _SCRIPT_HOOK_EVENTS[hook.event]
    hook_name = f"script.{order:06d}.{hook.event}"

    if hook_type is HookType.SESSION_START:

        def _on_session_start(
            logdir: Path,
            workspace: Path | None,
            initial_msgs: list[Message],
        ) -> Generator:
            del initial_msgs
            from ..util.workspace import current_workspace

            hook_workspace = workspace or current_workspace()
            _run_script_hook(
                hook,
                hook_workspace,
                logdir=logdir,
                model=_current_model(logdir),
            )
            yield

        register_hook(
            hook_name,
            hook_type,
            _on_session_start,
            priority=hook.priority,
        )
        return

    if hook_type is HookType.TURN_BLOCKED:
        from .types import TurnBlockedData

        def _on_turn_blocked(data: TurnBlockedData) -> None:
            extra_env = {
                "GPTME_TURN_BLOCKED_KIND": _env_safe(data.kind),
                "GPTME_TURN_BLOCKED_SUMMARY": _env_safe(data.summary),
            }
            if data.tool is not None:
                extra_env["GPTME_TURN_BLOCKED_TOOL"] = _env_safe(data.tool)
            # Use the registered workspace rather than the shell's current
            # directory: the agent may have ``cd``-ed elsewhere, which would
            # otherwise make a relative hook command unfindable.
            _run_script_hook(
                hook,
                workspace,
                extra_env=extra_env,
                # Runs concurrently with the human prompt; it must not read the
                # answer meant for that prompt.
                disconnect_stdin=True,
            )

        register_hook(
            hook_name,
            hook_type,
            _on_turn_blocked,
            priority=hook.priority,
            # Fire-and-forget: a slow notification sink must never delay the
            # human confirmation/elicitation prompt.
            async_mode=True,
        )
        return

    def _on_session_end(manager: LogManager) -> Generator:
        # Keep cwd fixed for user and project hooks alike: changing it can
        # select a different executable (./save.sh) or script (python save.py).
        # User hooks receive the ended conversation's workspace separately and
        # can explicitly choose to operate there, without redirecting commands.
        conversation_workspace = None
        if not project and manager.workspace.is_dir():
            conversation_workspace = manager.workspace
        _run_script_hook(
            hook,
            workspace,
            logdir=manager.logdir,
            model=_current_model(manager.logdir),
            conversation_workspace=conversation_workspace,
        )
        yield

    register_hook(
        hook_name,
        hook_type,
        _on_session_end,
        priority=hook.priority,
    )


def register_script_hooks(
    user_hooks: list[ScriptHookConfig],
    workspace: Path,
    project_hooks: list[ScriptHookConfig] | None = None,
) -> None:
    """Register configured script hooks against the core hook registry."""
    hooks = [(hook, False) for hook in user_hooks]
    hooks += [(hook, True) for hook in project_hooks or []]
    for index, (hook, project) in enumerate(hooks):
        # Hook names sort descending, so reverse the index to preserve config order.
        _register_script_hook(hook, workspace, len(hooks) - index, project=project)
