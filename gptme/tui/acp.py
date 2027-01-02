"""Interactive ACP client. The subprocess owns the conversation and tools."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from typing import TYPE_CHECKING, Any

from acp import RequestError
from acp.schema import AllowedOutcome, DeniedOutcome, RequestPermissionResponse
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Static

from ..acp.client import GptmeAcpClient
from ..config.trust import sanitize_for_prompt
from ..util.conversation_ids import conversation_id_lookup_error
from .app import ChatInput, ChatScroll, _join_queued_prompts, _restore_input_text

if TYPE_CHECKING:
    from pathlib import Path

    from acp.schema import PermissionOption, ToolCallUpdate


def _merge_call(prior: Any, update: Any) -> Any:
    """A partial ACP update leaves omitted tool fields unchanged."""
    return update.model_copy(
        update={
            name: getattr(prior, name)
            for name in (
                "title",
                "status",
                "raw_input",
                "raw_output",
                "locations",
                "content",
            )
            if getattr(update, name) is None
        }
    )


def _details(call: Any) -> str:
    """Render agent-provided input, locations, text and diffs as plain text."""
    parts = [
        json.dumps(value, ensure_ascii=False, indent=2)
        for value in (call.raw_input, call.raw_output)
        if value is not None
    ]
    parts.extend(location.path for location in call.locations or [])
    for block in call.content or []:
        if block.type == "content":
            parts.append(getattr(block.content, "text", f"[{block.content.type}]"))
        else:
            parts.append(
                block.model_dump_json(by_alias=True, exclude_none=True, indent=2)
            )
    return "\n".join(parts)


def _transcript_text(text: str) -> str:
    """Agent output for the transcript, where nothing is approved.

    As strict as a confirmation prompt about what can redraw or reorder the screen,
    but tabs, Windows line ends and joined emoji are ordinary text here.
    """
    text = re.sub(r"\r(?=\n|\Z)", "", text)
    return "".join(
        part
        if part in ("\t", "\u200d")
        else sanitize_for_prompt(part, allow_newlines=True)
        for part in re.split("([\t\u200d])", text)
    )


def _show_call(row: Static, call: Any, status: str) -> None:
    row.update(
        _transcript_text(
            f"{call.title or call.tool_call_id} • {status}\n{_details(call)}"
        )
    )


class PermissionScreen(ModalScreen[bool]):
    """Only explicit one-shot approval. Typing into chat must never grant it."""

    BINDINGS = [
        ("ctrl+y", "allow", "Allow once"),
        ("escape,enter,ctrl+n", "reject", "Reject"),
        ("ctrl+c", "app.interrupt", "Cancel turn"),
        ("ctrl+q", "app.quit", "Quit"),
    ]
    DEFAULT_CSS = """
    PermissionScreen { align: center middle; }
    PermissionScreen > Vertical {
        width: 90%; height: auto; max-height: 85%;
        background: $surface; border: round $warning; padding: 0 1;
    }
    PermissionScreen VerticalScroll { height: auto; max-height: 55vh; }
    #decision { color: $warning; text-style: bold; }
    """

    def __init__(self, call_id: str, preview: str) -> None:
        super().__init__()
        self.call_id = call_id
        self.preview = sanitize_for_prompt(preview, allow_newlines=True)

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("Allow this tool call?", id="decision")
            with VerticalScroll():
                yield Static(self.preview, markup=False)
            yield Static("Ctrl+Y allow once   Enter / Esc reject   Ctrl+C cancel turn")

    def action_allow(self) -> None:
        self.dismiss(True)

    def action_reject(self) -> None:
        self.dismiss(False)


class AcpApp(App[None]):
    """One ACP session, with the same composer and scrollback as the native TUI."""

    BINDINGS = [
        Binding("ctrl+c", "interrupt", "Cancel turn / quit", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
    ]
    CSS = """
    #status { background: $boost; padding: 0 1; }
    ChatScroll { height: 1fr; padding: 0 1; }
    ChatScroll > Static { padding: 0 1; margin-top: 1; border-left: tall $primary; }
    ChatScroll > .user { border-left: tall $success; }
    ChatScroll > .tool { border-left: tall $warning; color: $text-muted; }
    ChatInput { height: auto; min-height: 3; max-height: 8; }
    """

    def __init__(
        self,
        command: list[str],
        workspace: Path,
        resume: str | None,
        prompts: list[str],
    ) -> None:
        super().__init__()
        self.agent = command[0]
        builtin = command == ["gptme-acp"]
        # Use the same installation, including pipx environments. Only our own
        # agent inherits the full environment (MODEL, provider keys, etc.).
        self.client = GptmeAcpClient(
            command=sys.executable if builtin else command[0],
            extra_args=["-P", "-m", "gptme.acp"] if builtin else command[1:],
            workspace=workspace,
            env=dict(os.environ) if builtin else None,
            client_factory=lambda: self,
        )
        self.session_id = resume
        self.error: str | None = None
        self.busy = False
        self.cancelling = False
        self._reloading = False
        self._hide_resume_banner = False
        self._prompts: asyncio.Queue[str] = asyncio.Queue()
        for prompt in prompts:
            self._prompts.put_nowait(prompt)
        self._permission_lock = asyncio.Lock()
        self._dialog: PermissionScreen | None = None
        self._calls: dict[str, tuple[Static, Any]] = {}
        self._message: Static | None = None
        self._held_cr = ""
        self._chat = ChatScroll()
        self._composer = ChatInput()
        self._status = Static(markup=False, id="status")

    def compose(self) -> ComposeResult:
        yield self._chat
        yield self._composer
        yield self._status

    def _state(self, state: str) -> None:
        self._current_state = state
        queued = f" • {self._prompts.qsize()} queued" if self._prompts.qsize() else ""
        cancel = " • Ctrl+C cancel" if self.busy and not self.cancelling else ""
        self._status.update(
            f"ACP • {self.agent} • {state}{queued}{cancel} • Ctrl+Q quit"
            f" • {sanitize_for_prompt(self.session_id or '')}"
        )

    def on_mount(self) -> None:
        self._chat.anchor()
        self._composer.focus()
        self._state("Connecting")
        self._session = asyncio.create_task(self._run_session())

    async def on_unmount(self) -> None:
        self._session.cancel()
        await asyncio.gather(self._session, return_exceptions=True)

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        if event.value.strip():
            self._composer._push_history(event.value)
            self._prompts.put_nowait(event.value)
            self._state(self._current_state)

    async def _load(self, session_id: str) -> None:
        if not self.client.can_load_session:
            raise RuntimeError(f"{self.agent} does not support session/load")
        # Recognize gptme through wrappers too. The reported name only affects
        # session handling, never which environment we pass to the process.
        gptme = self.client.agent_name == "gptme"
        if gptme and (error := conversation_id_lookup_error(session_id)):
            raise ValueError(f"Invalid session ID: {error}")
        delay = 0.1
        while True:
            response = await self.client.load_session(
                session_id, report_busy=self._reloading
            )
            # gptme returns its mode list on success, null (decoded by the SDK
            # as an empty response) for a missing or unavailable conversation.
            if not gptme or response.modes is not None:
                return
            if not self._reloading or not (response.field_meta or {}).get(
                "gptme_session_busy"
            ):
                raise RuntimeError(f"Unable to load session {session_id!r}")
            # A cancelled tool may still be writing to the log. Keep prompts
            # queued until the worker releases it. Ctrl+Q remains available.
            self._state("Waiting for cancelled tool")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 2.0)

    async def _run_session(self) -> None:
        try:
            async with self.client:
                if self.session_id:
                    await self._load(self.session_id)
                else:
                    self.session_id = await self.client.new_session()
                self._state("Ready")
                while True:
                    prompt = await self._prompts.get()
                    self._message = None
                    self._append("user", prompt)
                    self.busy = True
                    self._state("Working")
                    try:
                        result = await self.client.prompt(self.session_id, prompt)
                        reason = result.stop_reason
                    except RequestError as exc:
                        # One rejected request does not close the connection.
                        reason = (
                            "cancelled"
                            if self.cancelling or exc.code == -32800
                            else "error"
                        )
                        if reason == "error":
                            self._message = None
                            self._append("info", f"Prompt failed: {exc}")
                    self.busy = False
                    self._dismiss_permission()
                    if self.cancelling or reason in ("cancelled", "error"):
                        # The turn ended, but a running tool may still be draining.
                        status = (
                            "turn failed" if reason == "error" else "turn cancelled"
                        )
                        for row, call in self._calls.values():
                            if call.status not in ("failed", "completed"):
                                _show_call(row, call, status)
                    self._calls = {}
                    if self.cancelling:
                        # gptme releases its session on cancel. Restore it without
                        # printing the same transcript twice.
                        if self.client.agent_name == "gptme":
                            self._reloading = True
                            self._hide_resume_banner = True
                            await self._load(self.session_id)
                            self._reloading = False
                        self.cancelling = False
                    self._state(reason)
        except Exception as exc:
            self.error = sanitize_for_prompt(f"ACP agent {self.agent}: {exc}")
            if tail := self.client.stderr_tail.decode(errors="replace").strip():
                self.error += "\n" + sanitize_for_prompt(tail, allow_newlines=True)
            self.exit()

    def _dismiss_permission(self) -> None:
        # Textual may already have removed every screen during shutdown.
        if self._dialog is not None and self.screen_stack[-1:] == [self._dialog]:
            self._dialog.dismiss(None)

    async def action_interrupt(self) -> None:
        if self.cancelling:
            # Follow-ups queued during recovery belong to the next turn.
            return
        if not self.busy or not self.session_id:
            self.exit()
            return
        self.cancelling = True
        queued = []
        while not self._prompts.empty():
            queued.append(self._prompts.get_nowait())
        if queued:  # hand it back instead of sending it, as without --acp
            draft = self._composer._expand_pastes(self._composer.text)
            self._composer._pastes.clear()
            self._composer._set_text(
                _restore_input_text(draft, _join_queued_prompts(queued))
            )
        self._state("Cancelling")
        try:
            await self.client.cancel(self.session_id)
        except Exception as exc:
            self.error = sanitize_for_prompt(str(exc))
            self.exit()
        finally:
            self._dismiss_permission()

    def _append(self, role: str, text: str) -> None:
        if self._message is None or not self._message.has_class(role):
            self._message = Static(
                {"user": "You\n", "agent": "Agent\n", "info": ""}[role],
                markup=False,
                classes=role,
            )
            self._chat.mount(self._message)
            self._held_cr = ""
        # A chunk can end between the two characters of a line end: what a "\r" is
        # depends on what follows it.
        text = self._held_cr + text
        self._held_cr = "\r" if text.endswith("\r") else ""
        self._message.update(str(self._message.content) + _transcript_text(text))

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if self.session_id and session_id != self.session_id:
            return
        # The agent schedules its banner independently of the load response.
        # Ignore this tagged update even if the next prompt has already started.
        banner = kwargs.get("gptme_session_open")
        if self._hide_resume_banner and banner == "resumed":
            self._hide_resume_banner = False
            return
        if self._reloading:
            return
        kind = update.session_update
        if kind in ("agent_message_chunk", "user_message_chunk"):
            role = "user" if kind == "user_message_chunk" else "agent"
            self._append(
                "info" if banner else role,
                getattr(update.content, "text", f"[{update.content.type}]"),
            )
        elif kind in ("tool_call", "tool_call_update"):
            self._message = None
            key = update.tool_call_id
            # The agent can time out a permission request while the dialog is open.
            if (
                self._dialog
                and self._dialog.call_id == key
                and update.status in ("failed", "completed")
            ):
                self._dismiss_permission()
            if kind == "tool_call_update" and key in self._calls:
                row, prior = self._calls[key]
                update = _merge_call(prior, update)
            else:
                row = Static(markup=False, classes="tool")
                self._chat.mount(row)
            self._calls[key] = row, update
            _show_call(row, update, update.status or "pending")

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        cancelled = RequestPermissionResponse(
            outcome=DeniedOutcome(outcome="cancelled")
        )
        approvals = [o for o in options if o.kind == "allow_once"]
        rejections = [o for o in options if o.kind == "reject_once"]
        # Another dialog can hold the lock until this call or turn has ended.
        turn_calls = self._calls
        async with self._permission_lock:
            if (
                not self.busy
                or self.cancelling
                or session_id != self.session_id
                or turn_calls is not self._calls
            ):
                return cancelled
            prior = turn_calls.get(tool_call.tool_call_id)
            if tool_call.status in ("failed", "completed") or (
                prior and prior[1].status in ("failed", "completed")
            ):
                return cancelled
            if not approvals:
                self._append(
                    "info", "Cancelled tool request with no one-time approval option.\n"
                )
                return cancelled
            # A shortcut must map to exactly one action and a unique option ID.
            if (
                len(approvals) > 1
                or len(rejections) > 1
                or len({o.option_id for o in options}) != len(options)
            ):
                self._append(
                    "info",
                    "Cancelled tool request with ambiguous permission options.\n",
                )
                return cancelled
            approve = approvals[0]
            reject = rejections[0] if rejections else None
            if prior:
                tool_call = _merge_call(prior[1], tool_call)
            title = tool_call.title or ""
            details = _details(tool_call)
            if not title and not details:
                return cancelled
            decision = asyncio.get_running_loop().create_future()

            def respond(answer: bool | None) -> None:
                if not decision.done():
                    decision.set_result(answer)

            self._dialog = PermissionScreen(
                tool_call.tool_call_id,
                f"Ctrl+Y: {sanitize_for_prompt(approve.name)}\n"
                f"Enter / Esc: {sanitize_for_prompt(reject.name) if reject else 'Cancel'}\n\n"
                f"{title}\n{details}",
            )
            self.push_screen(self._dialog, respond)
            try:
                allowed = await decision
            finally:
                self._dismiss_permission()
                self._dialog = None
            if allowed is None or self.cancelling or not self.busy:
                return cancelled
            selected = approve if allowed else reject
            if selected is None:
                return cancelled
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=selected.option_id)
            )
