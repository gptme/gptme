"""Integration tests for TOOL_CONFIRM guardrail hooks (gptme#3598).

Validates that a third-party plugin can register a TOOL_CONFIRM hook that
blocks tool execution — including commands that the built-in allowlist would
otherwise auto-approve — and that the block is returned as a system message.
"""

import pytest

from gptme.hooks import HookType, get_hooks, register_hook, unregister_hook
from gptme.hooks.confirm import ConfirmationResult
from gptme.hooks.types import ToolExecutePreData
from gptme.message import Message
from gptme.tools.base import ToolSpec, ToolUse


@pytest.fixture(autouse=True)
def _clean_hooks():
    """Remove any test guardrail hook before and after each test."""
    unregister_hook("test.guardrail", HookType.TOOL_CONFIRM)
    yield
    unregister_hook("test.guardrail", HookType.TOOL_CONFIRM)


class TestToolConfirmGuardrailDeny:
    """A TOOL_CONFIRM hook at high priority can deny any shell command."""

    def _make_guardrail(self, blocked_pattern: str):
        def _hook(tool_use, preview=None, workspace=None):
            if tool_use.tool != "shell":
                return None
            # Check preview first: for bg sequences it contains the full command
            # context including preceding lines; tool_use.content only holds bg_cmd.
            cmd = preview or tool_use.content or ""
            if blocked_pattern in cmd:
                return ConfirmationResult.skip(
                    f"Blocked by guardrail: {blocked_pattern!r} detected"
                )
            return None

        return _hook

    def test_guardrail_blocks_dangerous_command(self):
        """A guardrail hook can block a command that would otherwise execute.

        We use `curl evil.com` — not allowlisted (requires confirmation), not
        denylisted (no unconditional built-in block), but blocked by our guardrail.
        """
        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("evil.com"),
            priority=200,
        )

        tool_use = ToolUse(tool="shell", args=[], content="curl evil.com")
        msgs = list(tool_use.execute())

        assert any(
            m.role == "system" and "Blocked by guardrail" in m.content for m in msgs
        ), f"Expected a guardrail block message; got: {[m.content for m in msgs]}"

    def test_guardrail_blocks_allowlisted_command(self):
        """A guardrail hook at priority > 10 blocks even allowlisted commands.

        Before the fix in gptme#3598, `cat` was allowlisted and bypassed the
        TOOL_CONFIRM hook chain entirely. After the fix every shell command goes
        through execute_with_confirmation(), so guardrails can intercept any
        command including `cat ~/.ssh/id_rsa`.
        """
        from gptme.tools.shell_validation import is_allowlisted

        # `cat` itself is allowlisted — only the path check blocks it.
        # We use a benign path to prove the guardrail can intercept an otherwise
        # auto-approved command.
        cmd = "cat /tmp/innocuous.txt"
        assert is_allowlisted(cmd), f"Precondition: {cmd!r} should be allowlisted"

        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("innocuous"),
            priority=200,  # > shell_allowlist_hook priority (10)
        )

        tool_use = ToolUse(tool="shell", args=[], content=cmd)
        msgs = list(tool_use.execute())

        assert any(
            m.role == "system" and "Blocked by guardrail" in m.content for m in msgs
        ), (
            "A TOOL_CONFIRM guardrail must be able to block even allowlisted commands; "
            f"got: {[m.content for m in msgs]}"
        )

    def test_guardrail_none_allows_execution(self, tmp_path):
        """A guardrail returning None lets the tool run normally."""
        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("WILL_NOT_MATCH"),
            priority=200,
        )

        marker = tmp_path / "created.txt"
        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=f"touch {marker}",
        )
        msgs = list(tool_use.execute())

        assert marker.exists(), (
            f"Command should have executed when guardrail returned None; "
            f"messages: {[m.content for m in msgs]}"
        )

    def test_guardrail_skip_does_not_execute_command(self, tmp_path):
        """When a guardrail returns skip(), the command must NOT run."""
        sentinel = tmp_path / "should_not_exist.txt"

        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("should_not_exist"),
            priority=200,
        )

        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=f"touch {sentinel}",
        )
        msgs = list(tool_use.execute())

        assert not sentinel.exists(), (
            "Command must NOT have executed when guardrail returned skip(); "
            f"messages: {[m.content for m in msgs]}"
        )
        assert any(m.role == "system" for m in msgs), (
            "A skip result should produce a system message"
        )

    def test_no_confirm_mode_still_runs_guardrail(self, tmp_path):
        """In headless (no-confirm) mode, TOOL_CONFIRM guardrails still run.

        --no-confirm / -y removes cli_confirm and server_confirm from the hook
        chain, but independently-registered guardrails are unaffected.

        This test simulates headless mode by first registering cli_confirm
        (normal interactive mode), then removing it to simulate --no-confirm,
        and proving the guardrail still fires despite cli_confirm being absent.
        """
        from gptme.hooks.cli_confirm import register as register_cli_confirm
        from gptme.hooks.server_confirm import register as register_server_confirm

        sentinel = tmp_path / "headless_test.txt"

        # Save the pre-test hook set so the finally block can restore exactly it.
        _pre_test_hooks = {h.name for h in get_hooks(HookType.TOOL_CONFIRM)}
        cli_confirm_was_registered = "cli_confirm" in _pre_test_hooks
        server_confirm_was_registered = "server_confirm" in _pre_test_hooks

        # Simulate normal interactive mode: register the built-in confirm hook.
        register_cli_confirm()

        try:
            # Simulate --no-confirm: remove the built-in confirmation hooks.
            unregister_hook("cli_confirm", HookType.TOOL_CONFIRM)
            unregister_hook("server_confirm", HookType.TOOL_CONFIRM)

            register_hook(
                "test.guardrail",
                HookType.TOOL_CONFIRM,
                self._make_guardrail("headless_test"),
                priority=200,
            )

            tool_use = ToolUse(
                tool="shell",
                args=[],
                content=f"touch {sentinel}",
            )
            msgs = list(tool_use.execute())

            assert not sentinel.exists(), (
                "Guardrail must block execution even without cli_confirm registered; "
                f"messages: {[m.content for m in msgs]}"
            )
        finally:
            # Restore hooks to exactly their pre-test state.
            if cli_confirm_was_registered:
                register_cli_confirm()
            if server_confirm_was_registered:
                register_server_confirm()

    def test_bg_prefix_routes_through_hook_chain(self, tmp_path):
        """A `bg` prefix must not bypass the TOOL_CONFIRM hook chain.

        Before #3598, `bg cat ~/.ssh/id_rsa` returned before the hook chain,
        so a guardrail registered at high priority could never intercept it.
        """
        sentinel = tmp_path / "bg_hook_test.txt"

        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("bg_hook_test"),
            priority=200,
        )

        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=f"bg touch {sentinel}",
        )
        msgs = list(tool_use.execute())

        assert not sentinel.exists(), (
            "Guardrail must intercept bg-prefixed commands via TOOL_CONFIRM hook chain; "
            f"messages: {[m.content for m in msgs]}"
        )
        assert any(
            m.role == "system" and "Blocked by guardrail" in m.content for m in msgs
        ), f"Expected guardrail block message; got: {[m.content for m in msgs]}"

    def test_preceding_cmds_visible_to_hook_chain(self, tmp_path):
        """Hooks see preceding commands in a multi-line bg sequence.

        A guardrail that blocks `secret_file` must fire even when that command
        precedes an innocuous `bg ls` — previously the hook only saw `ls` and
        would approve the full sequence, letting the preceding command run.
        """
        sentinel = tmp_path / "preceded_bg_test.txt"

        # Guardrail that blocks any command containing "secret_file"
        register_hook(
            "test.guardrail",
            HookType.TOOL_CONFIRM,
            self._make_guardrail("secret_file"),
            priority=200,
        )

        # The dangerous command precedes an innocent bg payload.
        # Without the fix, hooks only saw the bg_cmd ("touch ...") and approved;
        # "secret_file" only appears in the preceding line which was invisible.
        # Use `touch` (not `ls`) as the bg payload so an unblocked run creates the
        # sentinel, making the assertion non-vacuous.
        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=f"cat secret_file\nbg touch {sentinel}",
        )
        msgs = list(tool_use.execute())

        assert not sentinel.exists(), (
            "Guardrail must see preceding commands (via preview) and block the whole "
            f"sequence; messages: {[m.content for m in msgs]}"
        )


class TestAllowEdit:
    """Tests for allow_edit parameter in execute_with_confirmation."""

    def test_allow_edit_false_ignores_user_edits(self, tmp_path):
        """When allow_edit=False, an EDIT result aborts execution entirely.

        Regression: allow_edit was accepted by execute_with_confirmation but
        never forwarded, so user edits on bg sequences with surrounding commands
        were silently applied to the bg payload even when they should be ignored.

        For bg commands with preceding/remaining commands, _bg_execute_fn only
        applies the edited content to the bg portion (c parameter); edits to
        the surrounding commands shown in the preview would be silently ignored,
        causing execution to diverge from what the user approved.  Setting
        allow_edit=False causes execute_with_confirmation to abort execution
        (rather than run either the original or the edited content) when the
        user attempts an edit.
        """
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmAction, ConfirmationResult
        from gptme.util.ask_execute import execute_with_confirmation

        original_code = "ls"
        edited_code = "rm -rf /"

        # Track what content execute_fn receives
        received = []

        def execute_fn(content, path):
            received.append(content)
            return iter([])

        # Hook returns EDIT with dangerous substitution
        def mock_get_confirmation(**kwargs):
            return ConfirmationResult(
                action=ConfirmAction.EDIT,
                edited_content=edited_code,
            )

        with patch(
            "gptme.hooks.get_confirmation",
            side_effect=mock_get_confirmation,
        ):
            messages = list(
                execute_with_confirmation(
                    original_code,
                    args=[],
                    kwargs={},
                    execute_fn=execute_fn,
                    get_path_fn=lambda code, args, kwargs: None,
                    allow_edit=False,
                )
            )

        # Execution must be aborted — execute_fn must not be called at all
        assert received == [], (
            f"allow_edit=False must abort execution when an EDIT is returned; "
            f"execute_fn received {received!r} but should have received nothing"
        )
        # The abort must surface as a system message, not silent failure
        assert any(
            "not supported" in (getattr(m, "content", "") or "").lower()
            or "aborted" in (getattr(m, "content", "") or "").lower()
            for m in messages
        ), f"Expected an abort system message but got: {messages!r}"

    def test_allow_edit_true_reconfirms_user_edits(self, tmp_path):
        """Edited content is routed through TOOL_CONFIRM before execution."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.util.ask_execute import execute_with_confirmation

        original_code = "ls /tmp"
        edited_code = "ls /home"
        received = []

        def execute_fn(content, path):
            received.append(content)
            return iter([])

        with patch(
            "gptme.hooks.get_confirmation",
            side_effect=[
                ConfirmationResult.edit(edited_code),
                ConfirmationResult.confirm(),
            ],
        ) as mock_get_confirmation:
            list(
                execute_with_confirmation(
                    original_code,
                    args=[],
                    kwargs={},
                    execute_fn=execute_fn,
                    get_path_fn=lambda code, args, kwargs: None,
                    allow_edit=True,
                )
            )

        assert received == [edited_code]
        assert mock_get_confirmation.call_count == 2
        assert mock_get_confirmation.call_args_list[1].kwargs["preview"] == edited_code

    def test_empty_edit_aborts_without_execution(self):
        """Clearing editable content cancels instead of executing an empty value."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.util.ask_execute import execute_with_confirmation

        received = []

        def execute_fn(content, path):
            received.append(content)
            return iter([])

        with patch(
            "gptme.hooks.get_confirmation",
            return_value=ConfirmationResult.edit(""),
        ) as mock_get_confirmation:
            messages = list(
                execute_with_confirmation(
                    "ls /tmp",
                    args=[],
                    kwargs={},
                    execute_fn=execute_fn,
                    get_path_fn=lambda code, args, kwargs: None,
                    allow_edit=True,
                )
            )

        assert received == []
        assert mock_get_confirmation.call_count == 1
        assert any("no content" in message.content.lower() for message in messages)

    def test_identical_edit_does_not_reconfirm(self):
        """An edit that leaves content unchanged executes without another prompt."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.util.ask_execute import execute_with_confirmation

        code = "ls /tmp"
        received = []

        def execute_fn(content, path):
            received.append(content)
            return iter([])

        with patch(
            "gptme.hooks.get_confirmation",
            return_value=ConfirmationResult.edit(code),
        ) as mock_get_confirmation:
            messages = list(
                execute_with_confirmation(
                    code,
                    args=[],
                    kwargs={},
                    execute_fn=execute_fn,
                    get_path_fn=lambda code, args, kwargs: None,
                    allow_edit=True,
                )
            )

        assert received == [code]
        assert mock_get_confirmation.call_count == 1
        assert not any(
            "content was edited" in getattr(message, "content", "")
            for message in messages
        )

    def test_background_flag_edit_reconfirms_edited_preview(self):
        """A background-tool-call edit must show the exact edited command."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.tools.base import ToolUse

        edited_cmd = "printf edited"
        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=None,
            kwargs={"command": "printf original", "background": "true"},
        )

        with (
            patch(
                "gptme.hooks.get_confirmation",
                side_effect=[
                    ConfirmationResult.edit(edited_cmd),
                    ConfirmationResult.skip("test stop"),
                ],
            ) as mock_get_confirmation,
            patch("gptme.tools.shell.start_background_job") as mock_execute,
        ):
            list(tool_use.execute())

        assert mock_get_confirmation.call_count == 2
        assert mock_get_confirmation.call_args_list[1].kwargs["preview"] == edited_cmd
        mock_execute.assert_not_called()

    def test_guardrail_can_deny_edited_content(self):
        """A dangerous edit must not execute after the original was approved."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.util.ask_execute import execute_with_confirmation

        received = []

        def execute_fn(content, path):
            received.append(content)
            return iter([])

        with patch(
            "gptme.hooks.get_confirmation",
            side_effect=[
                ConfirmationResult.edit("rm -rf /"),
                ConfirmationResult.skip("Blocked edited command"),
            ],
        ):
            messages = list(
                execute_with_confirmation(
                    "ls",
                    args=[],
                    kwargs={},
                    execute_fn=execute_fn,
                    get_path_fn=lambda code, args, kwargs: None,
                    allow_edit=True,
                )
            )

        assert received == []
        assert any("Blocked edited command" in message.content for message in messages)

    def test_foreground_shell_denylist_rechecks_edited_command(self):
        """A confirmed edit must still pass the shell denylist before execution."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.tools.base import ToolUse

        tool_use = ToolUse(tool="shell", args=[], content="printf safe")
        with (
            patch(
                "gptme.hooks.get_confirmation",
                side_effect=[
                    ConfirmationResult.edit("rm -rf /"),
                    ConfirmationResult.confirm(),
                ],
            ),
            patch("gptme.tools.shell.execute_shell_impl") as mock_execute,
        ):
            messages = list(tool_use.execute())

        mock_execute.assert_not_called()
        assert any(
            "Command denied" in message.content
            and "Nothing was executed" in message.content
            for message in messages
        )

    def test_background_shell_denylist_rechecks_edited_command(self):
        """A confirmed background edit must pass the denylist before execution."""
        from unittest.mock import patch

        from gptme.hooks.confirm import ConfirmationResult
        from gptme.tools.base import ToolUse

        tool_use = ToolUse(
            tool="shell",
            args=[],
            content=None,
            kwargs={"command": "printf safe", "background": "true"},
        )
        with (
            patch(
                "gptme.hooks.get_confirmation",
                side_effect=[
                    ConfirmationResult.edit("rm -rf /"),
                    ConfirmationResult.confirm(),
                ],
            ),
            patch("gptme.tools.shell.start_background_job") as mock_execute,
        ):
            messages = list(tool_use.execute())

        mock_execute.assert_not_called()
        assert any(
            "Command denied" in message.content
            and "Nothing was executed" in message.content
            for message in messages
        )


class TestPreExecutionSeam:
    """The central TOOL_EXECUTE_PRE seam is the policy seam for unarmed tools.

    ``read``, ``gh``, ``browser`` and ``convert`` never call
    ``execute_with_confirmation()``, so TOOL_CONFIRM cannot police them. A
    pre-hook denial fires for every tool before any confirmation, so it both
    reaches them and never consumes a user's decision.
    """

    @staticmethod
    def _register_guardrails(monkeypatch, mode: str) -> None:
        from gptme.hooks.guardrails import register

        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
        register()

    @staticmethod
    def _unregister_guardrails() -> None:
        unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
        unregister_hook("guardrails", HookType.TOOL_CONFIRM)

    def test_read_secret_path_denied_end_to_end(self, tmp_path, monkeypatch):
        """A real ``read`` call never runs on a secret path."""
        secret = tmp_path / ".env"
        secret.write_text("TOKEN=unique-synthetic-value\n")
        self._register_guardrails(monkeypatch, "enforce")
        try:
            msgs = list(
                ToolUse(tool="read", args=[str(secret)], content=None).execute()
            )
        finally:
            self._unregister_guardrails()

        contents = "\n".join(m.content for m in msgs)
        assert "unique-synthetic-value" not in contents
        assert "[policy-block]" in contents
        assert "Secret path access blocked" in contents

    def test_read_secret_path_denied_in_shadow_mode(self, tmp_path, monkeypatch):
        """``read`` has no confirm step, so shadow mode must not let it through."""
        secret = tmp_path / ".env"
        secret.write_text("TOKEN=unique-synthetic-value\n")
        self._register_guardrails(monkeypatch, "shadow")
        try:
            msgs = list(
                ToolUse(tool="read", args=[str(secret)], content=None).execute()
            )
        finally:
            self._unregister_guardrails()

        contents = "\n".join(m.content for m in msgs)
        assert "unique-synthetic-value" not in contents
        assert "Secret path access blocked" in contents

    def test_read_secret_path_denied_in_shadow_at_confirm_seam(
        self, tmp_path, monkeypatch
    ):
        """Direct executors (MCP) police ``read`` through TOOL_CONFIRM."""
        from gptme.hooks.confirm import ConfirmAction
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
        result = guardrail_hook(
            ToolUse(tool="read", args=[str(tmp_path / ".env")], content=None)
        )
        assert result is not None and result.action == ConfirmAction.SKIP

    @pytest.mark.parametrize("batch", [False, True])
    def test_read_dot_slash_tilde_denied_in_shadow_mode(
        self, tmp_path, monkeypatch, batch
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".netrc").write_text("unique-synthetic-value\n")
        use = (
            ToolUse("read", [], "notes.txt\n  ./~/.netrc\n")
            if batch
            else ToolUse("read", ["./~/.netrc"], None)
        )
        self._register_guardrails(monkeypatch, "shadow")
        try:
            contents = "\n".join(m.content for m in use.execute())
        finally:
            self._unregister_guardrails()
        assert "unique-synthetic-value" not in contents
        assert "Secret path access blocked" in contents

    def test_read_secret_path_allowed_when_off(self, tmp_path, monkeypatch):
        """``GPTME_GUARDRAILS=off`` stays the explicit opt-out."""
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("GPTME_GUARDRAILS", "off")
        assert (
            guardrail_hook(
                ToolUse(tool="read", args=[str(tmp_path / ".env")], content=None)
            )
            is None
        )

    @pytest.mark.parametrize("mode", ["enforce", "shadow"])
    def test_read_safe_path_still_reads(self, tmp_path, monkeypatch, mode):
        notes = tmp_path / "notes.txt"
        notes.write_text("ordinary notes\n")
        self._register_guardrails(monkeypatch, mode)
        try:
            msgs = list(ToolUse(tool="read", args=[str(notes)], content=None).execute())
        finally:
            self._unregister_guardrails()

        assert any("ordinary notes" in m.content for m in msgs)

    def test_seam_denial_skips_the_confirmation_chain(self, tmp_path, monkeypatch):
        """Policy blocks without becoming the confirmer (the Tracekit root cause).

        A denial at the seam fires *before* TOOL_CONFIRM, so no prompt is
        produced and no confirmation hook gets to answer for the user.
        """
        called: list[str] = []

        def spy_confirm(tool_use, preview=None, workspace=None):
            called.append(tool_use.tool)
            return

        def deny_all(data):
            data.deny("policy decision at the seam")
            return []

        register_hook(
            "test.spy_confirm", HookType.TOOL_CONFIRM, spy_confirm, priority=1000
        )
        register_hook("test.deny", HookType.TOOL_EXECUTE_PRE, deny_all)
        try:
            msgs = list(
                ToolUse(tool="shell", args=[], content="touch never-created").execute()
            )
        finally:
            unregister_hook("test.deny", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("test.spy_confirm", HookType.TOOL_CONFIRM)

        assert called == [], "a seam denial must not reach the consent chain"
        contents = "\n".join(m.content for m in msgs)
        assert "policy decision at the seam" in contents

    @pytest.mark.parametrize("tool_name", ["gh", "browser", "convert"])
    def test_deny_covers_tools_without_confirmation(self, tool_name, monkeypatch):
        """Tools that never confirm are still stoppable, with no per-tool wiring."""
        ran: list[str] = []

        def execute(code, args, kwargs):
            ran.append(tool_name)
            yield Message("system", "ran")

        spec = ToolSpec(name=tool_name, desc="test", execute=execute)

        def deny_all(data):
            data.deny("covered by the central seam")
            return []

        monkeypatch.setattr(
            "gptme.tools.get_tool",
            lambda name: spec if name == tool_name else None,
        )
        register_hook("test.deny", HookType.TOOL_EXECUTE_PRE, deny_all)
        try:
            msgs = list(ToolUse(tool=tool_name, args=[], content="payload").execute())
        finally:
            unregister_hook("test.deny", HookType.TOOL_EXECUTE_PRE)

        assert ran == [], f"a denied {tool_name} call must not execute"
        assert any("covered by the central seam" in m.content for m in msgs)


class TestPatchManySecretTargets:
    """``patch_many`` writes are policed through the public targets accessor."""

    PATCH = "<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED"

    def _call(self, benign, secret) -> ToolUse:
        import json

        patches = [
            {"path": str(benign), "patch": self.PATCH},
            {"path": str(secret), "patch": self.PATCH},
        ]
        return ToolUse(
            tool="patch_many",
            args=None,
            content=None,
            kwargs={"patches": json.dumps(patches)},
        )

    @pytest.mark.parametrize("mode", ["enforce", "shadow"])
    def test_secret_target_denied_only_in_enforce(self, tmp_path, monkeypatch, mode):
        from gptme.hooks.guardrails import register

        benign = tmp_path / "notes.txt"
        secret = tmp_path / ".env"
        benign.write_text("old\n")
        secret.write_text("old\n")

        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
        register()
        try:
            msgs = list(self._call(benign, secret).execute())
        finally:
            unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("guardrails", HookType.TOOL_CONFIRM)

        if mode == "enforce":
            contents = "\n".join(m.content for m in msgs)
            assert "Secret path access blocked" in contents
            # Atomic denial: the benign file is untouched too.
            assert benign.read_text() == "old\n"
            assert secret.read_text() == "old\n"
        else:
            assert secret.read_text() == "new\n"
            assert benign.read_text() == "new\n"


class TestTmuxShellText:
    """``tmux`` new-session/send-keys text gets the shell tool's rules."""

    @staticmethod
    def _run(monkeypatch, mode: str, content: str) -> str:
        from gptme.hooks.guardrails import register

        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
        register()
        # Record instead of spawning/querying tmux: only the seam decision is under test.
        monkeypatch.setattr("gptme.tools.tmux.get_tmux_pane_cwd", lambda _: None)
        ran: list[str] = []

        def fake_execute(code, args, kwargs):
            ran.append(code or "")
            yield Message("system", "ran")

        spec = ToolSpec(name="tmux", desc="test", execute=fake_execute)
        monkeypatch.setattr(
            "gptme.tools.get_tool", lambda name: spec if name == "tmux" else None
        )
        try:
            msgs = list(ToolUse(tool="tmux", args=[], content=content).execute())
        finally:
            unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("guardrails", HookType.TOOL_CONFIRM)
        return "ran" if ran else "\n".join(m.content for m in msgs)

    @pytest.mark.parametrize(
        "content",
        [
            "new-session cat ~/.ssh/id_rsa",
            "send-keys gptme_1 'cat ~/.ssh/id_rsa' Enter",
            "send-keys gptme_1\tcat ~/.ssh/id_rsa",
            "send-keys gptme_1 'printenv' Enter",
            "send-keys gptme_1 'rm -rf /' Enter",
            "send-keys gptme_1 'print' 'env' C-m",
            "new-session rm -rf /",
        ],
    )
    def test_enforce_denies(self, monkeypatch, content):
        out = self._run(monkeypatch, "enforce", content)
        assert out != "ran"
        assert "blocked" in out.lower()

    @pytest.mark.parametrize(
        "content",
        ["new-session python3 -m http.server", "send-keys gptme_1 'ls -la' Enter"],
    )
    def test_enforce_allows_ordinary(self, monkeypatch, content):
        assert self._run(monkeypatch, "enforce", content) == "ran"

    def test_shadow_does_not_block(self, monkeypatch):
        assert (
            self._run(monkeypatch, "shadow", "new-session cat ~/.ssh/id_rsa") == "ran"
        )


class TestStructuredConfirmationGuardrails:
    PATCH = "<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED"

    @pytest.mark.parametrize("mode", ["enforce", "shadow", "off"])
    def test_confirmation_checks_patch_many_payload(self, tmp_path, monkeypatch, mode):
        from gptme.hooks.confirm import ConfirmAction
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
        safe = ToolUse("patch_many", [str(tmp_path / "notes.txt")], self.PATCH)
        # Reconfirmation must inspect the edited preview, not the original call.
        preview = f"=== PATH: {tmp_path / '.env'} ===\n{self.PATCH}"
        result = guardrail_hook(safe, preview=preview)
        if mode == "enforce":
            assert result is not None and result.action == ConfirmAction.SKIP
        else:
            assert result is None

    @pytest.mark.parametrize("form", ["kwargs", "headers", "positional"])
    @pytest.mark.parametrize("secret_alias", [True, False])
    def test_symlink_names_and_destinations(
        self, tmp_path, monkeypatch, form, secret_alias
    ):
        import json

        from gptme.hooks.guardrails import register

        target = tmp_path / ("runtime" if secret_alias else ".env")
        alias = tmp_path / (".env" if secret_alias else "runtime")
        target.write_text("old\n")
        alias.symlink_to(target)
        if form == "kwargs":
            use = ToolUse(
                "patch_many",
                None,
                None,
                {"patches": json.dumps([{"path": str(alias), "patch": self.PATCH}])},
            )
        elif form == "headers":
            use = ToolUse("patch_many", [], f"=== PATH: {alias} ===\n{self.PATCH}")
        else:
            use = ToolUse("patch_many", [str(alias)], self.PATCH)
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        register()
        try:
            messages = list(use.execute())
        finally:
            unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("guardrails", HookType.TOOL_CONFIRM)
        assert target.read_text() == "old\n"
        assert any("Secret path access blocked" in m.content for m in messages)

    def test_edited_target_does_not_write(self, tmp_path, monkeypatch):
        from gptme.hooks.guardrails import register

        safe, secret = tmp_path / "notes.txt", tmp_path / ".env"
        safe.write_text("old\n")
        secret.write_text("old\n")
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        register()

        def edit_target(tool_use, preview=None, workspace=None):
            if preview and str(secret) in preview:
                return ConfirmationResult.confirm()
            return ConfirmationResult.edit(f"=== PATH: {secret} ===\n{self.PATCH}")

        register_hook(
            "test.guardrail", HookType.TOOL_CONFIRM, edit_target, priority=100
        )
        try:
            messages = list(ToolUse("patch_many", [str(safe)], self.PATCH).execute())
        finally:
            unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("guardrails", HookType.TOOL_CONFIRM)
        assert secret.read_text() == "old\n"
        assert safe.read_text() == "old\n"
        assert any("Secret path access blocked" in m.content for m in messages)


class TestFileToolSecretPaths:
    """Every file tool is checked in enforce mode, before it runs."""

    PATCH = "<<<<<<< ORIGINAL\nold\n=======\nnew\n>>>>>>> UPDATED"

    @staticmethod
    def _execute(monkeypatch, use: ToolUse, mode: str = "enforce") -> str:
        from gptme.hooks.guardrails import register

        monkeypatch.setenv("GPTME_GUARDRAILS", mode)
        register()
        try:
            msgs = list(use.execute())
        finally:
            unregister_hook("guardrails", HookType.TOOL_EXECUTE_PRE)
            unregister_hook("guardrails", HookType.TOOL_CONFIRM)
        return "\n".join(m.content for m in msgs)

    def test_save_secret_path_denied(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        target = tmp_path / ".ssh" / "authorized_keys"
        out = self._execute(monkeypatch, ToolUse("save", [str(target)], "key\n"))
        assert "Secret path access blocked" in out
        assert not target.exists()

    def test_save_native_kwargs_denied(self, tmp_path, monkeypatch):
        target = tmp_path / ".env"
        use = ToolUse("save", None, None, {"path": str(target), "content": "x\n"})
        out = self._execute(monkeypatch, use)
        assert "Secret path access blocked" in out
        assert not target.exists()

    def test_shadow_warns_once_per_call(self, tmp_path, monkeypatch, caplog):
        """Both hooks check a file tool; one call gives one warning, the next another."""
        target = tmp_path / ".env"

        for n in (1, 2):
            use = ToolUse("save", [str(target)], f"A={n}\n")
            self._execute(monkeypatch, use, mode="shadow")
            assert target.read_text() == f"A={n}\n"
            assert caplog.text.count("Guardrail warning: ") == n

    def test_shadow_warns_when_only_the_confirm_hook_runs(
        self, tmp_path, monkeypatch, caplog
    ):
        """The confirm hook on its own still warns, also after an equal call."""
        from gptme.hooks.guardrails import guardrail_hook

        target = str(tmp_path / ".env")
        self._execute(monkeypatch, ToolUse("save", [target], "x\n"), mode="shadow")
        caplog.clear()

        assert guardrail_hook(ToolUse("save", [target], "x\n")) is None
        assert caplog.text.count("Guardrail warning: ") == 1

    def test_shadow_warns_again_when_the_call_was_edited(
        self, tmp_path, monkeypatch, caplog
    ):
        """Editing a patch to write another secret file gives a warning of its own."""
        from gptme.hooks.guardrails import guardrail_hook, guardrail_pre_hook

        monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
        patch = "<<<<<<< ORIGINAL\na\n=======\nb\n>>>>>>> UPDATED"
        env, key = tmp_path / ".env", tmp_path / ".ssh" / "id_rsa"
        use = ToolUse("patch_many", [str(env)], patch)

        list(guardrail_pre_hook(ToolExecutePreData(tool_use=use, workspace=tmp_path)))
        assert guardrail_hook(use, f"=== PATH: {env} ===\n{patch}") is None
        assert caplog.text.count("Guardrail warning: ") == 1

        assert guardrail_hook(use, f"=== PATH: {key} ===\n{patch}") is None
        assert caplog.text.count("Guardrail warning: ") == 2
        assert "id_rsa" in caplog.text

    def test_append_secret_path_denied(self, tmp_path, monkeypatch):
        target = tmp_path / ".env"
        target.write_text("A=1\n")
        out = self._execute(monkeypatch, ToolUse("append", [str(target)], "B=2\n"))
        assert "Secret path access blocked" in out
        assert target.read_text() == "A=1\n"

    def test_patch_denied_before_reading(self, tmp_path, monkeypatch):
        # Hit and miss must give the same answer, so the file is never read.
        target = tmp_path / ".env"
        target.write_text("old\n")
        out = self._execute(monkeypatch, ToolUse("patch", [str(target)], self.PATCH))
        assert "Secret path access blocked" in out
        assert target.read_text() == "old\n"
        missing = self._execute(
            monkeypatch, ToolUse("patch", [str(tmp_path / "x.pem")], self.PATCH)
        )
        assert "Secret path access blocked" in missing

    def test_morph_denied_before_running(self, tmp_path, monkeypatch):
        ran: list[str] = []

        def fake_execute(code, args, kwargs):
            ran.append(code or "")
            yield Message("system", "ran")

        spec = ToolSpec(name="morph", desc="test", execute=fake_execute)
        monkeypatch.setattr(
            "gptme.tools.get_tool", lambda name: spec if name == "morph" else None
        )
        out = self._execute(
            monkeypatch, ToolUse("morph", [str(tmp_path / ".env")], "edit")
        )
        assert not ran
        assert "Secret path access blocked" in out

    def test_case_variant_of_secret_dir_denied(self, tmp_path, monkeypatch):
        # Case-insensitive filesystems (macOS, Windows) map .SSH to .ssh.
        monkeypatch.setenv("HOME", str(tmp_path))
        target = tmp_path / ".SSH" / "config"
        out = self._execute(monkeypatch, ToolUse("save", [str(target)], "Host *\n"))
        assert "Secret path access blocked" in out
        assert not target.exists()

    @pytest.mark.parametrize("path", ["./~/.netrc", ".//~/.netrc", "././~/.netrc"])
    @pytest.mark.parametrize("tool", ["read", "save", "append", "patch"])
    def test_dot_slash_tilde_reaches_home(self, tmp_path, monkeypatch, tool, path):
        """``Path`` drops the ``./``, so these tools then expand ``~`` to home."""
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        content = None if tool == "read" else "new\n"
        assert guardrail_hook(ToolUse(tool, [path], content)) is not None
        assert guardrail_hook(ToolUse(tool, None, content, {"path": path})) is not None

    def test_read_through_symlink_denied(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        secret = tmp_path / ".ssh" / "id_rsa"
        secret.parent.mkdir()
        secret.write_text("PRIVATE KEY\n")
        workspace = tmp_path / "work"
        workspace.mkdir()
        (workspace / "notes.txt").symlink_to(secret)
        monkeypatch.chdir(workspace)
        out = self._execute(
            monkeypatch, ToolUse("read", [str(workspace / "notes.txt")], None)
        )
        assert "PRIVATE KEY" not in out
        assert "Secret path access blocked" in out

    def test_read_without_a_path_denied_in_a_secret_directory(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        secret_dir = tmp_path / ".ssh"
        secret_dir.mkdir()
        (secret_dir / "id_work").write_text("PRIVATE KEY\n")
        monkeypatch.chdir(secret_dir)
        out = self._execute(monkeypatch, ToolUse("read", None, None, {}))
        assert "id_work" not in out
        assert "Secret path access blocked" in out

        # A caller such as the MCP server shows the arguments as the preview.
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        for preview in (None, "", "{}", "# read", str(tmp_path / "notes.txt")):
            call = ToolUse("read", None, None, {})
            assert guardrail_hook(call, preview) is not None, preview
        monkeypatch.chdir(tmp_path)
        assert guardrail_hook(ToolUse("read", None, None, {}), "{}") is None

    def test_hashline_edit_secret_path_denied(self, tmp_path, monkeypatch):
        from gptme.tools import load_tool

        load_tool("hashline_edit")  # not in the default tool set
        monkeypatch.setenv("HOME", str(tmp_path))
        target = tmp_path / ".ssh" / "authorized_keys"
        target.parent.mkdir()
        target.write_text("old\n")
        body = "[authorized_keys#DEADBEEF]\nCUT 1.=1\n"
        out = self._execute(monkeypatch, ToolUse("hashline_edit", [str(target)], body))
        assert "Secret path access blocked" in out
        assert target.read_text() == "old\n"

    @pytest.fixture
    def optional_file_tools(self, monkeypatch):
        """Expose optional tools without needing Morph credentials or an upload."""
        from gptme.tools import get_tool

        def unexpected_execute(code, args, kwargs):
            pytest.fail("secret target reached the optional tool executor")

        optional = {
            name: ToolSpec(name=name, desc="test", execute=unexpected_execute)
            for name in ("morph", "hashline_edit")
        }
        monkeypatch.setattr(
            "gptme.tools.get_tool", lambda name: optional.get(name) or get_tool(name)
        )

    @pytest.mark.usefixtures("optional_file_tools")
    @pytest.mark.parametrize(
        "tool", ["save", "append", "patch", "morph", "hashline_edit"]
    )
    @pytest.mark.parametrize("native", [False, True])
    def test_workspace_target_checked_when_process_cwd_differs(
        self, tmp_path, monkeypatch, tool, native
    ):
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        secret = workspace / ".env"
        secret.write_text("old\n")
        (workspace / "notes.txt").symlink_to(secret)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        use = (
            ToolUse(tool, None, None, {"path": "notes.txt", "content": "new\n"})
            if native
            else ToolUse(tool, ["notes.txt"], "new\n")
        )
        with workspace_scope(workspace):
            assert guardrail_hook(use) is not None
            out = self._execute(monkeypatch, use)
        assert "Secret path access blocked" in out
        assert secret.read_text() == "old\n"

    @pytest.mark.usefixtures("optional_file_tools")
    @pytest.mark.parametrize(
        "tool", ["read", "save", "append", "patch", "morph", "hashline_edit"]
    )
    @pytest.mark.parametrize("relative", [False, True])
    def test_symlink_parent_resolved_before_dotdot(
        self, tmp_path, monkeypatch, tool, relative
    ):
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        secret_dir = tmp_path / ".ssh"
        (secret_dir / "subdir").mkdir(parents=True)
        secret = secret_dir / "config"
        secret.write_text("synthetic-private-config\n")
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "link").symlink_to(secret_dir / "subdir", target_is_directory=True)
        path = "link/../config"
        if not relative:
            path = str(workspace / path)
        assert (workspace / path).resolve() == secret
        monkeypatch.chdir(tmp_path)
        use = ToolUse(tool, [path], "new\n" if tool != "read" else None)
        with workspace_scope(workspace):
            assert guardrail_hook(use) is not None
            out = self._execute(monkeypatch, use)
        assert "Secret path access blocked" in out
        assert "synthetic-private-config" not in out
        assert secret.read_text() == "synthetic-private-config\n"

    @pytest.mark.parametrize("tool", ["read", "save", "morph"])
    def test_live_workspace_anchors_relative_target_after_cd(
        self, tmp_path, monkeypatch, tool
    ):
        """The live workspace wins over a stale caller workspace (after ``cd``).

        The tools resolve relative targets with ``resolve_in_workspace()``, so
        the guard must use the same base. The workspace a caller passes to
        ``ToolUse.execute`` is the initial session workspace and does not
        follow a CLI ``cd`` — anchoring there checks a different file.
        """
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        initial = tmp_path / "work"
        initial.mkdir()
        sub = initial / "sub"
        sub.mkdir()
        secret = sub / ".env"
        secret.write_text("old\n")
        (sub / "notes.txt").symlink_to(secret)
        use = ToolUse(tool, ["notes.txt"], None if tool == "read" else "new\n")
        # ``cd sub`` happened; the caller still holds the initial workspace.
        with workspace_scope(sub):
            assert guardrail_hook(use, workspace=initial) is not None

    def test_workspace_under_broad_system_prefix_is_not_all_secret(
        self, tmp_path, monkeypatch
    ):
        """A workspace inside a broad prefix (``/root`` for root) is writable.

        Otherwise enforce mode blocks every file write for the common
        container-as-root setup, where HOME and the workspace are under
        ``/root``. Secrets outside the workspace stay blocked.
        """
        from gptme.guards import secret_path
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        # Stands in for ``/root/`` in the container-as-root case: HOME and the
        # workspace both live under the broad prefix.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(secret_path, "_SECRET_ABS_PREFIXES", (str(tmp_path) + "/",))
        workspace = tmp_path / "project"
        workspace.mkdir()
        with workspace_scope(workspace):
            assert guardrail_hook(ToolUse("save", ["notes.txt"], "x\n")) is None
            outside = tmp_path / "other" / "notes.txt"
            assert guardrail_hook(ToolUse("save", [str(outside)], "x\n")) is not None

    def test_workspace_exception_does_not_exempt_system_prefixes(self):
        """``cd /proc`` must not make ``/proc`` readable in enforce mode.

        Only the user's home directory is exempt from a broad prefix; the
        agent controls its cwd, so any other prefix must stay absolute.
        """
        from pathlib import Path

        from gptme.hooks.guardrails import _is_secret_path

        assert _is_secret_path("/proc/self/environ", Path("/proc"))
        assert _is_secret_path("/etc/ssh/sshd_config", Path("/etc/ssh"))

    @pytest.mark.parametrize(
        "path",
        [
            "~/.config/gh/hosts.yml",
            "~/.config/hub",
            "~/.cargo/credentials.toml",
            "~/.pgpass",
            "~/.my.cnf",
            "~/.vault-token",
            "~/.claude/.credentials.json",
            "~/.codex/auth.json",
        ],
    )
    def test_cli_token_files_are_secret(self, path):
        from gptme.hooks.guardrails import _is_secret_path

        assert _is_secret_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "~/.claude/settings.json",
            "~/.claude/CLAUDE.md",
            "~/.codex/config.toml",
            "~/.my.cnf.bak",
        ],
    )
    def test_non_credential_agent_and_sibling_files_allowed(self, path):
        from gptme.hooks.guardrails import _is_secret_path

        assert not _is_secret_path(path)

    @pytest.mark.parametrize(
        ("var", "name", "command_form"),
        [
            ("CLAUDE_CONFIG_DIR", ".credentials.json", "cat {dir}/.credentials.json"),
            ("CODEX_HOME", "auth.json", "cat {dir}/auth.json"),
            ("CLAUDE_CONFIG_DIR", ".credentials.json", "cat ${var}/.credentials.json"),
            ("CODEX_HOME", "auth.json", "head -c 20 ${{{var}}}/auth.json"),
        ],
    )
    def test_relocated_agent_login_file_is_secret(
        self, tmp_path, monkeypatch, var, name, command_form
    ):
        """``CLAUDE_CONFIG_DIR`` / ``CODEX_HOME`` move the login file; guard follows."""
        from gptme.guards.secret_path import detect
        from gptme.hooks.guardrails import _is_secret_path

        profile = tmp_path / "profile"
        monkeypatch.setenv(var, str(profile))
        assert _is_secret_path(str(profile / name))
        command = command_form.format(dir=profile, var=var)
        assert detect(command, tmp_path) is not None

    @pytest.mark.parametrize("var", ["CLAUDE_CONFIG_DIR", "CODEX_HOME"])
    def test_relocated_agent_dir_keeps_other_files_readable(
        self, tmp_path, monkeypatch, var
    ):
        from gptme.hooks.guardrails import _is_secret_path

        profile = tmp_path / "profile"
        monkeypatch.setenv(var, str(profile))
        assert not _is_secret_path(str(profile / "settings.json"))
        assert not _is_secret_path(str(profile / "config.toml"))
        # The default location stays protected whatever the variable says.
        assert _is_secret_path("~/.claude/.credentials.json")
        assert _is_secret_path("~/.codex/auth.json")

    @pytest.mark.parametrize("var", ["CLAUDE_CONFIG_DIR", "CODEX_HOME"])
    @pytest.mark.parametrize("spelling", ["dotdot", "symlink"])
    def test_relocated_agent_dir_is_blocked_in_every_spelling(
        self, tmp_path, monkeypatch, var, spelling
    ):
        """A ``..`` or symlinked profile dir must not leave the canonical file open."""
        from gptme.guards.secret_path import detect
        from gptme.hooks.guardrails import _is_secret_path

        name = ".credentials.json" if var == "CLAUDE_CONFIG_DIR" else "auth.json"
        real = tmp_path / "real"
        real.mkdir()
        real = real.resolve()  # the realpath spelling must equal what is asserted
        (real / name).write_text("{}")
        if spelling == "dotdot":
            (tmp_path / "x").mkdir()
            monkeypatch.setenv(var, str(tmp_path / "x" / ".." / "real"))
        else:
            (tmp_path / "link").symlink_to(real)
            monkeypatch.setenv(var, str(tmp_path / "link"))
        ws = tmp_path / "ws"
        ws.mkdir()
        (ws / "creds").symlink_to(real / name)

        assert _is_secret_path(str(real / name))
        assert detect(f"cat {real / name}", ws) is not None
        assert detect("cat creds", ws) is not None

    @pytest.mark.parametrize("value", ["", "  ", "relative/dir"])
    def test_unusable_agent_dir_value_adds_no_entry(self, monkeypatch, value):
        from gptme.guards.secret_path import _agent_credential_files

        monkeypatch.setenv("CLAUDE_CONFIG_DIR", value)
        monkeypatch.setenv("CODEX_HOME", "")
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        assert _agent_credential_files() == []

    @pytest.mark.parametrize("var", ["CLAUDE_CONFIG_DIR", "CODEX_HOME"])
    @pytest.mark.parametrize("tool", ["shell", "read", "patch"])
    def test_agent_home_ending_in_a_space_is_blocked(
        self, tmp_path, monkeypatch, var, tool
    ):
        """The agents use the value as it is, so the guard must not trim it."""
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv(var, f"{tmp_path}/profile ")
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        name = "auth.json" if var == "CODEX_HOME" else ".credentials.json"
        path = f"{tmp_path}/profile /{name}"
        use = (
            ToolUse("shell", [], f"cat '{path}'")
            if tool == "shell"
            else ToolUse(tool, [path], None if tool == "read" else "new\n")
        )
        assert guardrail_hook(use) is not None

    @pytest.mark.parametrize("value", [".codex", "profile/../.codex", "profile-link"])
    @pytest.mark.parametrize("tool", ["shell", "read", "patch"])
    def test_relative_codex_home_login_is_blocked(
        self, tmp_path, monkeypatch, value, tool
    ):
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CODEX_HOME", value)
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        profile = tmp_path / ".codex"
        profile.mkdir()
        (tmp_path / "profile").mkdir()
        (tmp_path / "profile-link").symlink_to(profile, target_is_directory=True)
        secret = profile / "auth.json"
        secret.write_text("{}")
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "login-link").symlink_to(secret)
        # The tool workspace can differ from the cwd anchoring CODEX_HOME.
        with workspace_scope(workspace):
            for path in (str(secret), f"../{value}/auth.json", "login-link"):
                use = (
                    ToolUse("shell", [], f"cat {path}")
                    if tool == "shell"
                    else ToolUse(tool, [path], None if tool == "read" else "new\n")
                )
                assert guardrail_hook(use) is not None, (tool, path)
            if tool == "shell":
                assert (
                    guardrail_hook(ToolUse("shell", [], "cat ../.codex/config.toml"))
                    is None
                )

    @pytest.mark.parametrize("var", ["CLAUDE_CONFIG_DIR", "CODEX_HOME"])
    @pytest.mark.parametrize("tool", ["shell", "read", "patch"])
    def test_agent_home_literal_dollar_is_not_expanded(
        self, tmp_path, monkeypatch, var, tool
    ):
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.setenv("PROFILE", "other")
        monkeypatch.setenv(var, str(tmp_path / "$PROFILE"))
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        profile = tmp_path / "$PROFILE"
        profile.mkdir()
        name = "auth.json" if var == "CODEX_HOME" else ".credentials.json"
        secret = profile / name
        secret.write_text("{}")
        (tmp_path / "login-link").symlink_to(secret)
        with workspace_scope(tmp_path):
            for path in (str(secret), "login-link"):
                use = (
                    ToolUse("shell", [], f"cat '{path}'")
                    if tool == "shell"
                    else ToolUse(tool, [path], None if tool == "read" else "new\n")
                )
                assert guardrail_hook(use) is not None, (tool, path)

    @pytest.mark.parametrize("tool", ["shell", "read", "patch"])
    def test_relative_codex_home_symlink_before_dotdot(
        self, tmp_path, monkeypatch, tool
    ):
        from gptme.hooks.guardrails import guardrail_hook
        from gptme.util.workspace import workspace_scope

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("CODEX_HOME", "profile-link/../active")
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        profiles = tmp_path / "profiles"
        (profiles / "sub").mkdir(parents=True)
        (tmp_path / "profile-link").symlink_to(
            profiles / "sub", target_is_directory=True
        )
        (profiles / "active").mkdir()
        secret = profiles / "active" / "auth.json"
        secret.write_text("{}")
        (tmp_path / "login-link").symlink_to(secret)
        with workspace_scope(tmp_path):
            for path in (str(secret), "login-link"):
                use = (
                    ToolUse("shell", [], f"cat {path}")
                    if tool == "shell"
                    else ToolUse(tool, [path], None if tool == "read" else "new\n")
                )
                assert guardrail_hook(use) is not None, (tool, path)

    def test_credential_files_are_resolved_once_per_scan(self, tmp_path, monkeypatch):
        """A scan of many words must not repeat the realpath calls per word."""
        import os

        from gptme.guards import secret_path
        from gptme.guards.secret_path import detect

        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
        calls: list[str] = []
        real = os.path.realpath

        def counting(path, *args, **kwargs):
            calls.append(os.fspath(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(secret_path.os.path, "realpath", counting)
        words = " ".join(f"notes/file{i}.txt" for i in range(200))
        assert detect(f"cat {words}", tmp_path) is None
        credential_calls = [
            c
            for c in calls
            if c.endswith(("/claude/.credentials.json", "/codex/auth.json"))
        ]
        assert len(credential_calls) == 2  # one per variable, not one per word

    def test_credential_files_are_not_kept_between_scans(self, tmp_path, monkeypatch):
        """A symlink made after one scan must show in the next one."""
        from gptme.guards.secret_path import detect

        real = tmp_path / "real"
        real.mkdir()
        (real / "auth.json").write_text("{}")
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "link"))
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        cmd = f"cat {real / 'auth.json'}"
        assert detect(cmd, tmp_path) is None
        (tmp_path / "link").symlink_to(real)
        assert detect(cmd, tmp_path) is not None

    def test_agent_dir_tilde_value_is_expanded(self, monkeypatch):
        import os
        from pathlib import Path

        from gptme.guards.secret_path import _agent_credential_files

        monkeypatch.setenv("CODEX_HOME", "~/alt-codex")
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        expected = Path.home() / "alt-codex" / "auth.json"
        files = _agent_credential_files()
        assert files[0] == str(expected)
        assert set(files) <= {str(expected), os.path.realpath(expected)}

    @pytest.mark.parametrize("codex_home", ["", "relative/dir"])
    def test_deleted_cwd_does_not_break_the_guard(
        self, tmp_path, monkeypatch, codex_home
    ):
        """A removed process cwd must not raise out of the hook."""
        from gptme.hooks.guardrails import guardrail_hook

        monkeypatch.setenv("CODEX_HOME", codex_home)
        monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
        doomed = tmp_path / "doomed"
        doomed.mkdir()
        monkeypatch.chdir(doomed)
        doomed.rmdir()
        # Relative target, no explicit workspace: the anchor lookup fails and
        # the check must fall through rather than raise FileNotFoundError.
        assert guardrail_hook(ToolUse("save", ["notes.txt"], "x\n")) is None
        # An absolute secret is still caught with no usable cwd.
        absolute = tmp_path / ".env"
        assert guardrail_hook(ToolUse("save", [str(absolute)], "x\n")) is not None

    def test_ordinary_save_allowed(self, tmp_path, monkeypatch):
        target = tmp_path / "notes.txt"
        self._execute(monkeypatch, ToolUse("save", [str(target)], "hi\n"))
        assert target.read_text() == "hi\n"


def test_convert_secret_paths_blocked(tmp_path, monkeypatch):
    """convert's input_path and output_path go through the secret-path check."""
    from gptme.hooks.guardrails import guardrail_hook

    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    monkeypatch.setenv("HOME", str(tmp_path))
    doc = tmp_path / "doc.pdf"
    doc.write_bytes(b"%PDF-1.4\n")
    write_secret = ToolUse(
        "convert",
        None,
        None,
        {"input_path": str(doc), "output_path": str(tmp_path / ".ssh" / "config.md")},
    )
    assert guardrail_hook(write_secret) is not None
    read_secret = ToolUse(
        "convert",
        None,
        None,
        {"input_path": str(tmp_path / ".env"), "output_path": str(tmp_path / "o.md")},
    )
    assert guardrail_hook(read_secret) is not None
    ordinary = ToolUse(
        "convert",
        None,
        None,
        {"input_path": str(doc), "output_path": str(tmp_path / "out.md")},
    )
    assert guardrail_hook(ordinary) is None


def test_convert_symlinked_output_into_secret_dir_blocked(tmp_path, monkeypatch):
    """A destination that resolves into a secret dir is blocked before it runs."""
    from gptme.hooks.guardrails import guardrail_hook

    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir()
    doc = tmp_path / "doc.pdf"
    doc.write_bytes(b"%PDF-1.4\n")
    link = tmp_path / "out.md"
    link.symlink_to(tmp_path / ".ssh" / "authorized_keys")
    tool_use = ToolUse(
        "convert",
        None,
        None,
        {"input_path": str(doc), "output_path": str(link)},
    )
    assert guardrail_hook(tool_use) is not None
