"""Entry point for the gptme TUI (``gptme-tui``)."""

import atexit
import logging
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

if TYPE_CHECKING:
    from .app import GptmeApp

from ..cli.completion import complete_model
from ..cli.fatal_error import ReportLogsDirError
from ..commands.resume_prompt import (
    ResumePromptArgs,
    append_cli_resume_prompt,
    undo_unfinished_model_switch,
)
from ..config import get_config, require_workspace_exists, setup_config_from_cli
from ..config.trust import sanitize_for_prompt
from ..dirs import create_logs_dir, get_logs_dir
from ..init import init, init_logging
from ..logmanager import LogManager
from ..logmanager.manager import UnreadableConversationError
from ..message import set_output_format
from ..prompts import get_prompt
from ..tools import get_tools
from ..util.auto_naming import generate_conversation_id
from ..util.conversation_ids import (
    conversation_id_error,
    conversation_id_lookup_error,
)
from ..util.install import get_extras_install_command
from ..util.interrupt import TERMINATION_CLEANUP_S, handle_termination_signals
from ..util.multiprompt import group_prompt_args, parse_args_keeping_dash_text
from ..util.useredit import split_command

logger = logging.getLogger(__name__)


def _get_logdir(name: str) -> Path:
    logs_dir = get_logs_dir()
    if name == "random":
        name = generate_conversation_id(name="random", logs_dir=logs_dir)
    elif conversation_id_lookup_error(name) is None and (logs_dir / name).is_dir():
        # An existing chat opens under the looser lookup rule: older TUI
        # versions created names (joined emoji, ``draft..notes``) that the
        # naming rule below rejects.
        return logs_dir / name
    elif error := conversation_id_error(name):
        # Same rule as ``gptme --name``; without it ``--name ../x`` created a
        # directory outside the logs dir.
        raise click.UsageError(f"Invalid --name {name!r}: {error}")
    logdir = logs_dir / name
    create_logs_dir(logdir)
    return logdir


def _get_logdir_resume(name: str) -> Path:
    """Get the named conversation, which must exist."""
    if error := conversation_id_lookup_error(name):
        raise click.UsageError(f"Invalid conversation name {name!r}: {error}")
    logdir = get_logs_dir() / name
    if not (logdir / "conversation.jsonl").exists():
        raise click.UsageError(f"No conversation named '{name}' to resume.")
    return logdir


def _select_logdir(name: str, resume: str | None) -> Path:
    """Resolve the conversation from --name / --resume [NAME]."""
    if resume is None:
        return _get_logdir(name)
    # `--resume --name X` (the CLI spelling) works too
    if target := resume or (name if name != "random" else None):
        return _get_logdir_resume(target)
    if not sys.stdin.isatty():
        raise click.UsageError(
            "--resume without a name needs a terminal to pick from; "
            "pass the conversation name: --resume <name>"
        )
    from ..cli.main import pick_log

    return pick_log()


def _print_history(manager: LogManager, limit: int = 50) -> None:
    """Print past messages to the terminal before an inline session starts."""
    from rich.console import Console

    from ..util.rich_text import WithoutControls
    from .app import (
        _highlight_default,
        _show_hidden_default,
        _show_thinking_default,
        renderables_for_message,
    )

    console = Console()
    show_hidden = _show_hidden_default()
    msgs = [m for m in manager.log if show_hidden or not m.hide]
    if len(msgs) > limit:
        console.print(f"[dim]… {len(msgs) - limit} earlier messages not shown[/dim]")
        msgs = msgs[-limit:]
    show_thinking = _show_thinking_default()
    highlight = _highlight_default()
    for msg in msgs:
        for renderable in renderables_for_message(
            msg, show_thinking=show_thinking, highlight=highlight
        ):
            console.print(WithoutControls(renderable))


# Ctrl+C presses this soon after the TUI quits are treated as reflexive and
# ignored; a later press means shutdown is stuck and ends the process.
SHUTDOWN_SIGINT_GRACE_S = 2.0

_exit_handler_registered = False
# When session-end cleanup last finished, and whether Python's atexit phase
# has begun. The shutdown hook acts only if the interpreter starts exiting
# within _EXIT_HOOK_WINDOW_S of cleanup (the standalone command); a host
# that called main() in-process and kept running owns its own exit.
_session_cleanup_ended: float | None = None
_atexit_started = False
_EXIT_HOOK_WINDOW_S = 5.0


def _mark_atexit_started() -> None:
    global _atexit_started
    _atexit_started = True


def _note_interrupted() -> None:
    """Tell the user, best effort: stderr may be a broken pipe or closed, and
    the exit that follows must happen regardless."""
    try:
        print("\nInterrupted during shutdown.", file=sys.stderr, flush=True)
    except Exception:
        pass


def _shutdown_sigint_handler(*, hard: bool) -> Callable[[int, object], None]:
    """A SIGINT handler that ignores presses within the grace period.

    A later press during session-end cleanup raises ``SystemExit(130)``, so
    ``finally`` blocks and atexit cleanup still run. During interpreter
    shutdown (``hard``: installed before Python joins leftover threads, when
    atexit callbacks have *not* run yet) an exception would only print
    "Exception ignored in ...". There a late press runs the atexit callbacks
    itself, flushes stdio and exits; a further press while that cleanup is
    stuck exits at once, without touching stdio.
    """
    start = time.monotonic()
    exiting = False

    def handler(signum: int, frame: object) -> None:
        nonlocal exiting
        if time.monotonic() - start < SHUTDOWN_SIGINT_GRACE_S:
            return
        if not hard:
            _note_interrupted()
            raise SystemExit(130)
        if not exiting:
            exiting = True
            _note_interrupted()
            # Run atexit cleanup (locks, child processes, log flushes) only if
            # Python has not started it: re-entering would rerun callbacks
            # that already finished and the one that is stuck.
            if not _atexit_started:
                try:
                    atexit._run_exitfuncs()
                except BaseException:
                    pass
            # Flushing can block (a worker holding stdout's lock on a stuck
            # pipe); only this first press does it. Any further press skips
            # straight to the exit below, so there is always a way out.
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:
                    pass
        os._exit(130)

    return handler


def _quiet_sigint_at_exit() -> None:
    ended = _session_cleanup_ended
    if ended is None or time.monotonic() - ended > _EXIT_HOOK_WINDOW_S:
        return  # a host kept running after main(); leave its handler alone
    if not _atexit_started:
        # atexit runs callbacks last-in first-out, so this marker runs first
        # once the atexit phase begins.
        atexit.register(_mark_atexit_started)
    try:
        signal.signal(signal.SIGINT, _shutdown_sigint_handler(hard=True))
    except ValueError:  # atexit from a non-main thread; leave as is
        pass


def _register_shutdown_hook(fn: Callable[[], None]) -> None:
    """Run ``fn`` when the interpreter starts shutting down.

    Python joins non-daemon threads (a generation thread outliving the app,
    subagent workers) *before* running atexit callbacks, so an atexit hook
    would leave that wait unprotected. threading's private hook runs before
    the join; concurrent.futures relies on it the same way.
    """
    register = getattr(threading, "_register_atexit", None)
    if register is not None:
        try:
            register(fn)
            return
        except RuntimeError:  # interpreter already shutting down
            pass
    atexit.register(fn)
    # Registered after fn, so it runs before fn (last-in first-out): by the
    # time fn installs its handler, the atexit phase is known to be running.
    atexit.register(_mark_atexit_started)


def _handing_back_sigint(previous: Any, start: float) -> Callable[[int, Any], None]:
    """A handler that finishes the grace period, then hands Ctrl+C back.

    Installed when session-end cleanup is over. Restoring ``previous``
    outright would leave the rest of a normal exit (``sys.exit`` unwinding up
    to the interpreter's shutdown hook) unprotected; this keeps ignoring
    reflexive presses until the grace period ends, then reinstalls
    ``previous`` and lets it handle the press, so in-process callers of
    ``main()`` get their own Ctrl+C behavior back.
    """

    if previous is None:
        # Installed outside Python (a C extension, an embedding host): it
        # can't be reinstalled from here, so fall back to the default action.
        previous = signal.SIG_DFL

    def handler(signum: int, frame: Any) -> None:
        if time.monotonic() - start < SHUTDOWN_SIGINT_GRACE_S:
            return
        signal.signal(signal.SIGINT, previous)
        if callable(previous):
            previous(signum, frame)
        elif previous != signal.SIG_IGN:  # SIG_DFL or unknown: default action
            os.kill(os.getpid(), signal.SIGINT)

    return handler


@contextmanager
def _quiet_sigint_during_shutdown() -> Iterator[None]:
    """Keep extra Ctrl+C presses from breaking gptme-tui's shutdown.

    While the app runs, Textual reads Ctrl+C as a key. Once ``app.run()``
    returns the terminal is back in cooked mode, so the extra presses people
    make while quitting raise KeyboardInterrupt in teardown: session-end hooks
    get cut short, and during interpreter shutdown Python prints an
    "Exception ignored in WeakSet._remove" traceback.

    Inside the block (session-end cleanup) presses in the grace period are
    ignored and a later one unwinds with ``SystemExit(130)``. After the block,
    presses are still ignored until the grace period ends and then go to the
    previous handler, so in-process callers of ``main()`` get their own Ctrl+C
    handling back. A shutdown hook installs a quiet handler for interpreter
    shutdown (thread joins and finalization). All are Python-level handlers
    (unlike SIG_IGN), so they reset on exec and /restart starts normally.
    """
    global _exit_handler_registered, _session_cleanup_ended
    start = time.monotonic()
    try:
        previous = signal.signal(signal.SIGINT, _shutdown_sigint_handler(hard=False))
    except ValueError:  # not the main thread (e.g. embedded); leave as is
        yield
        return
    if not _exit_handler_registered:
        _register_shutdown_hook(_quiet_sigint_at_exit)
        _exit_handler_registered = True
    try:
        yield
    finally:
        _session_cleanup_ended = time.monotonic()
        signal.signal(signal.SIGINT, _handing_back_sigint(previous, start))


# How long a running turn may take to stop once the terminal is closed.
TERMINATION_GRACE_S = 2.0


@contextmanager
def _ending_on_termination(app: "GptmeApp") -> Iterator[None]:
    """End gptme-tui on SIGTERM and SIGHUP (a closed window), also mid-turn.

    ``app.run()`` waits for the turn's thread before it lets the exception from
    the signal handler through, and a model request or a tool can keep that
    thread for minutes. After that Python waits for all other non-daemon threads
    before it runs the atexit cleanup (background jobs, watches, shells). So stop
    the turn, and if either wait takes too long, run that cleanup from here and
    exit. Only one of the two threads does it, and here it has a time limit.
    """
    codes: queue.SimpleQueue[int | None] = queue.SimpleQueue()
    unwound = threading.Event()
    exiting = threading.Event()
    cleanup = threading.Lock()  # never released: whoever gets it ends the process

    def end() -> None:
        code = codes.get()
        if code is None:
            return
        app.stop_turn()
        if unwound.wait(TERMINATION_GRACE_S):
            if not exiting.wait(TERMINATION_CLEANUP_S):
                return  # a host caught the exception and goes on
            time.sleep(TERMINATION_GRACE_S)
        if not cleanup.acquire(blocking=False):
            return
        # A callback may wait for a lock that the stuck turn holds.
        callbacks = threading.Thread(target=atexit._run_exitfuncs, daemon=True)
        callbacks.start()
        callbacks.join(TERMINATION_CLEANUP_S)
        os._exit(code)

    def claim_cleanup() -> None:
        if threading.current_thread() is not threading.main_thread():
            return  # called from end(), which has claimed it
        if not cleanup.acquire(blocking=False):
            ending.join()  # It is cleaning up and then ends the process.

    # Started now: a signal handler must not start a thread, because the signal may
    # have interrupted a holder of threading's locks. SimpleQueue.put is reentrant.
    ending = threading.Thread(target=end, daemon=True)
    ending.start()
    signalled = False

    def on_signal(code: int) -> None:
        nonlocal signalled
        signalled = True
        codes.put(code)

    restore = handle_termination_signals(on_signal)
    try:
        yield
    finally:
        restore()
        if signalled:
            atexit.register(claim_cleanup)  # last in, so it runs first
            _register_shutdown_hook(exiting.set)
            unwound.set()
            if cleanup.locked():
                ending.join()
        else:
            codes.put(None)


def _finish_session(app: "GptmeApp", conversation_name: str) -> None:
    """Run SESSION_END hooks, then act on a requested /restart.

    ``_do_restart`` replaces the process and never returns, so session-end
    cleanup (persistent shell, orphaned subagents, cost summary) has to run
    first. ``/restart web`` doesn't exec: it releases the conversation, opens
    the browser and returns so main() exits normally.
    """
    app.end_session()
    if app.restart_requested:
        from ..tools.restart import RestartError, _do_restart, open_web

        if app.restart_web_url:
            open_web(app.restart_web_url)
            return
        # The new process takes its workspace from our cwd. If the workspace
        # directory was moved or replaced during the session, that cwd is
        # stale (getcwd() fails): re-enter it by path. If it's gone, don't
        # restart somewhere else.
        try:
            os.chdir(app.workspace)
        except OSError as e:
            print(f"Not restarting: workspace {app.workspace} is unavailable ({e}).")
            return
        program = "gptme" if app.restart_target == "cli" else "gptme-tui"
        print(f"Restarting {program} with conversation: {conversation_name}")
        try:
            _do_restart(conversation_name, target=app.restart_target, source="tui")
        except RestartError as e:
            print(f"Not restarting: {e}")


def _current_dir() -> Path:
    """The working directory, re-resolved by path if it went stale.

    ``getcwd()`` fails when the directory was deleted or replaced (e.g. moved
    and recreated) under the process, even if the same path exists again.
    """
    try:
        return Path.cwd()
    except FileNotFoundError:
        pwd = os.environ.get("PWD")
        if pwd and Path(pwd).is_dir():
            os.chdir(pwd)
            return Path(pwd)
        raise click.ClickException(
            "The current directory no longer exists; cd to the workspace "
            "(or pass --workspace) and try again."
        ) from None


class _TuiCommand(ReportLogsDirError):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        return parse_args_keeping_dash_text(self, ctx, args, self._parse_args)

    def _parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Reject unknown options before the first prompt, like ``gptme`` does.

        Option-like text after the first prompt (or ``--``) stays prompt text.
        """
        parser = self.make_parser(ctx)
        parser.ignore_unknown_options = False
        parser.allow_interspersed_args = False
        parser.parse_args(args=list(args))
        return super().parse_args(ctx, args)


def _run_acp(
    acp: str, workspace: str | None, resume: str | None, prompts: tuple[str, ...]
) -> None:
    # The agent owns model selection, tools, execution and persistence.
    # Do not initialize a second gptme session in the client.
    ctx = click.get_current_context()
    for option in ctx.command.params:
        if not isinstance(option, click.Option) or option.name in {
            "acp",
            "workspace",
            "resume",
        }:
            continue
        if (
            option.name
            and ctx.get_parameter_source(option.name)
            == click.core.ParameterSource.COMMANDLINE
        ):
            raise click.UsageError(f"{option.opts[-1]} is unavailable with --acp")
    if resume == "":
        raise click.UsageError("--acp requires a session ID after --resume")
    try:
        command = split_command(acp)
    except ValueError as e:
        raise click.UsageError(f"Invalid --acp command: {e}") from e
    if not command or not command[0]:
        raise click.UsageError("Empty --acp command")
    # Resolve explicit executables in the caller's directory before changing
    # workspace. Preserve symlinks (e.g. a virtualenv's Python) and PATH names.
    if os.path.dirname(command[0]):
        try:
            command[0] = str(Path(command[0]).expanduser().absolute())
        except (OSError, RuntimeError) as e:
            raise click.ClickException(f"Cannot resolve ACP agent: {e}") from e
    if (
        command == ["gptme-acp"]
        and resume
        and (error := conversation_id_lookup_error(resume))
    ):
        raise click.UsageError(f"Invalid --resume session ID: {error}")
    try:
        directory = (
            Path(workspace).expanduser().resolve() if workspace else _current_dir()
        )
    except OSError as e:
        raise click.ClickException(f"Cannot resolve workspace: {e}") from e
    if not directory.is_dir():
        raise click.UsageError(f"Workspace is not a directory: {directory}")
    try:
        from .acp import AcpApp
    except ImportError as e:
        raise click.ClickException(
            "ACP mode requires both extras: " + get_extras_install_command("tui", "acp")
        ) from e

    # ChatInput resolves file completions relative to the process cwd.
    # The original directory can disappear before startup or during the session.
    previous = None
    with suppress(OSError):
        previous = Path.cwd()
    try:
        os.chdir(directory)
    except OSError as e:
        raise click.ClickException(f"Cannot enter workspace: {e}") from e
    try:
        client_app = AcpApp(command, directory, resume, group_prompt_args(prompts))
        client_app.run()
    finally:
        if previous is not None:
            with suppress(OSError):
                os.chdir(previous)
    if client_app.session_id:
        click.echo(f"ACP session: {sanitize_for_prompt(client_app.session_id)}")
    if client_app.error:
        raise click.ClickException(client_app.error)


@click.command(
    "gptme-tui",
    cls=_TuiCommand,
    context_settings={"ignore_unknown_options": True},
)
@click.argument("prompts", nargs=-1)
@click.option(
    "-n", "--name", default="random", help="Conversation name to open or create."
)
@click.option(
    "-r",
    "--resume",
    is_flag=False,
    flag_value="",
    default=None,
    metavar="[NAME]",
    help="Resume a conversation: NAME if given, else pick one from a list.",
)
@click.option(
    "--acp",
    is_flag=False,
    flag_value="gptme-acp",
    default=None,
    metavar="[COMMAND]",
    help="Run an ACP agent (default: gptme-acp). Quote commands with args. "
    "Use --acp -- PROMPT for a startup prompt.",
)
@click.option(
    "-m",
    "--model",
    default=None,
    help="Model to use (e.g. anthropic/claude-sonnet-4-6).",
    shell_complete=complete_model,
)
@click.option(
    "-w",
    "--workspace",
    default=None,
    help="Workspace directory (default: current directory, or the saved "
    "workspace when resuming).",
)
@click.option(
    "-t",
    "--tools",
    "tool_allowlist",
    default=None,
    help="Comma-separated list of tools to allow.",
)
@click.option(
    "--tool-format",
    "tool_format",
    default=None,
    type=click.Choice(["markdown", "xml", "tool"]),
)
@click.option("--no-confirm", is_flag=True, help="Skip tool confirmation prompts.")
@click.option(
    "--inline",
    is_flag=True,
    help="Experimental: render inline without the alternate screen, printing "
    "messages into the terminal's native scrollback (tmux/terminal scrolling "
    "works normally, like Claude Code).",
)
@click.option(
    "--experimental-jelly-errors",
    is_flag=True,
    help="Animate TUI error messages and show recovery hints.",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging.")
def main(
    prompts: tuple[str, ...],
    name: str,
    resume: str | None,
    acp: str | None,
    model: str | None,
    workspace: str | None,
    tool_allowlist: str | None,
    tool_format: str | None,
    no_confirm: bool,
    inline: bool,
    experimental_jelly_errors: bool,
    verbose: bool,
) -> None:
    """gptme TUI — interactive terminal UI for gptme.

    Complementary to the plain `gptme` CLI: supports queueing prompts while
    the agent works, collapsible tool output, and a live status bar.

    PROMPTS are submitted on start, like with `gptme`; chain several with
    '-' (e.g. `gptme-tui "write a script" - "now test it"`).
    """
    if acp is not None:
        _run_acp(acp, workspace, resume, prompts)
        return

    try:
        from .app import GptmeApp
    except ImportError as e:
        raise click.ClickException(
            "The TUI requires the 'textual' package. Install with: "
            + get_extras_install_command("tui")
        ) from e

    from ..tools.mcp_adapter import close_mcp_clients

    click.get_current_context().call_on_close(close_mcp_clients)
    init_logging(verbose)
    # quiet: suppress terminal printing from core machinery; the TUI renders
    # messages itself (streaming via on_token, results via step() yields)
    set_output_format("quiet")

    # Check before _select_logdir creates the conversation's directory.
    workspace_path = (
        Path(workspace).expanduser().resolve() if workspace else _current_dir()
    )
    if not workspace_path.is_dir():
        raise click.UsageError(f"Workspace is not a directory: {workspace_path}")
    logdir = _select_logdir(name, resume)

    parsed_tool_allowlist = tool_allowlist
    if tool_allowlist:
        from ..config.cli_setup import parse_tool_specs

        try:
            parsed_tool_allowlist = parse_tool_specs([tool_allowlist])
            # A separator-only value (",", " , ") means "no tools". Bare "+"/
            # "-" also parses to None but means "keep the defaults", so leave
            # those as None instead of disabling every tool.
            if parsed_tool_allowlist is None and not any(
                ch in tool_allowlist for ch in "+-"
            ):
                parsed_tool_allowlist = ""
        except ValueError as e:
            raise click.UsageError(str(e)) from e

    click.get_current_context().call_on_close(undo_unfinished_model_switch)
    try:
        config = setup_config_from_cli(
            workspace=workspace_path,
            logdir=logdir,
            model=model,
            tool_allowlist=parsed_tool_allowlist,
            tool_format=tool_format,  # type: ignore[arg-type]
            # The TUI renders streamed output; never inherit a saved --no-stream.
            stream=True,
            interactive=True,
            workspace_explicit=bool(workspace),
        )
    except ValueError as e:  # e.g. a config file with a syntax error, as in the CLI
        raise click.UsageError(str(e)) from e
    assert config.chat and config.chat.tool_format
    # A resume without -w returns to the conversation's own workspace, as in the CLI.
    workspace_path = config.chat.workspace
    try:
        require_workspace_exists(workspace_path)
    except OSError as e:
        raise click.ClickException(
            f"{e}\nOr pass -w DIR to continue the conversation in another directory."
        ) from e

    # The TUI is always interactive: never load the `complete` tool, which is
    # meant for autonomous sessions (matches CLI behavior, where it is only
    # added in --non-interactive mode). Saved conversation configs from
    # autonomous runs may still list it, so filter defensively.
    if config.chat.tools and "complete" in config.chat.tools:
        config.chat.tools = [t for t in config.chat.tools if t != "complete"]
        config.chat._relative_tools = tuple(
            t for t in config.chat._relative_tools if t != "complete"
        )

    try:
        init(
            config.chat.model,
            interactive=True,
            tool_allowlist=config.chat.tools,
            tool_format=config.chat.tool_format,
            no_confirm=no_confirm,
        )
    except (ValueError, Exception) as e:
        raise click.ClickException(str(e)) from e

    # only generate the (expensive) initial system prompt for new conversations
    log_file = logdir / "conversation.jsonl"
    is_existing = log_file.exists() and log_file.stat().st_size > 0
    initial_msgs = (
        []
        if is_existing
        else get_prompt(
            get_tools(),
            tool_format=config.chat.tool_format,
            interactive=True,
            model=config.chat.model,
            workspace=workspace_path,
        )
    )

    try:
        manager = LogManager.load(logdir, initial_msgs=initial_msgs, create=True)
    except (RuntimeError, UnreadableConversationError) as e:
        # RuntimeError: e.g. the conversation is open in another process.
        # UnreadableConversationError (a ValueError): the transcript has bytes
        # but no readable rows; it was left untouched.
        raise click.ClickException(str(e)) from e
    # A resume keeps the persisted system prompt. When -m switched the model,
    # append a replacement prompt for the new model/tool format, as /model does.
    if is_existing:
        # init() may have reloaded the config after API key entry.
        get_config()._cli_resume_prompt = ResumePromptArgs()
        append_cli_resume_prompt(
            manager, model=config.chat.model, tool_format=config.chat.tool_format
        )

    os.chdir(workspace_path)

    app = GptmeApp(
        manager,
        tool_format=config.chat.tool_format,
        workspace=workspace_path,
        auto_confirm=no_confirm,
        inline=inline,
        experimental_jelly_errors=experimental_jelly_errors,
        initial_prompts=group_prompt_args(prompts),
    )
    with _ending_on_termination(app):
        if inline:
            _print_history(manager)
            # mouse=False leaves wheel scrolling to the terminal (native scrollback)
            app.run(inline=True, inline_no_clear=True, mouse=False)
        else:
            app.run()
        with _quiet_sigint_during_shutdown():
            # SESSION_END before re-exec: _do_restart never returns
            _finish_session(app, logdir.name)
            print(f"Conversation saved: {logdir.name}")
            print(f"Resume with: gptme-tui -n {logdir.name}  (or gptme -r in the CLI)")
    sys.exit(0)


if __name__ == "__main__":
    main()
