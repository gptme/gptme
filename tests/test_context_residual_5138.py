"""Residual regression coverage from gptme/gptme#5138.

Reproductions adapted from four1er's closed PR gptme/gptme#5169.
"""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from gptme.context.selector.file_selector import (
    FileSelectorConfig,
    select_relevant_files,
)
from gptme.llm.models import get_default_model, get_model
from gptme.llm.retry_policy import MAX_RETRY_DELAY, retry_delay
from gptme.message import Message, len_tokens
from gptme.tools.autocompact import auto_compact_log
from gptme.util.reduce import reduce_log


def test_retry_delay_large_attempt_does_not_overflow():
    """High attempt counts (e.g. GPTME_LLM_MAX_RETRIES>=1025) must hit the cap, not OverflowError."""
    assert retry_delay(1024) == MAX_RETRY_DELAY
    assert retry_delay(10_000) == MAX_RETRY_DELAY
    assert retry_delay(10**9) == MAX_RETRY_DELAY
    assert retry_delay(1024, base_delay=0.0) == 0.0


def test_reduce_log_skips_untruncatable_longest_message():
    """An un-truncatable longest prose message must not prevent truncating shorter codeblocks."""
    prose_msg = Message("user", " ".join(f"word{i}" for i in range(4000)))
    code_lines = "\n".join(f"line_{i} = {i} * 2 # filler text here" for i in range(200))
    code_msg = Message("system", f"Output:\n```python\n{code_lines}\n```")
    msgs = [prose_msg, code_msg]

    before = len_tokens(msgs, "gpt-4")
    limit = before - 1000
    reduced = list(reduce_log(msgs, limit=limit))
    after = len_tokens(reduced, "gpt-4")

    assert after <= limit
    assert after < before
    assert reduced[0].content == prose_msg.content
    assert "[...]" in reduced[1].content


def test_reduce_log_truncates_multiple_shorter_messages_behind_prose():
    """Multiple truncatable messages behind an un-truncatable prose message should be reduced."""
    prose_msg = Message("user", " ".join(f"prose{i}" for i in range(3000)))
    code_a = "\n".join(f"a_{i} = {i}" for i in range(150))
    code_b = "\n".join(f"b_{i} = {i}" for i in range(150))
    msgs = [
        prose_msg,
        Message("system", f"```python\n{code_a}\n```"),
        Message("system", f"```python\n{code_b}\n```"),
    ]

    before = len_tokens(msgs, "gpt-4")
    # Require both codeblocks to be truncated to fit under the limit.
    limit = len_tokens([prose_msg], "gpt-4") + 300
    reduced = list(reduce_log(msgs, limit=limit))
    after = len_tokens(reduced, "gpt-4")

    assert after < before
    assert after <= limit
    assert "[...]" in reduced[1].content
    assert "[...]" in reduced[2].content


def test_phase2_skips_non_tool_system_messages():
    """Phase 2 must not stub non-tool system messages (e.g. unpinned <agent-instructions>)."""
    from gptme.tools.autocompact import estimate_compaction_savings

    model = get_default_model() or get_model("gpt-4")
    agent_instructions = (
        "<agent-instructions>\n"
        + ("Keep code clean, modular, and well-tested. " * 400)
        + "\n</agent-instructions>"
    )
    assert len_tokens(agent_instructions, model.model) > 2000

    # Log with only an unpinned non-tool system message over 2000 tokens
    msgs_only_instructions = [
        Message("system", agent_instructions, datetime.now(tz=timezone.utc)),
        Message("user", "Please help with the refactor", datetime.now(tz=timezone.utc)),
        Message(
            "assistant",
            "Sure, let's inspect the module.",
            datetime.now(tz=timezone.utc),
        ),
    ]
    limit_only = len_tokens(msgs_only_instructions, model.model) - 100

    _, est_savings, _ = estimate_compaction_savings(
        msgs_only_instructions, limit=limit_only
    )
    assert est_savings == 0

    compacted_only = list(auto_compact_log(msgs_only_instructions, limit=limit_only))
    assert compacted_only[0].content == agent_instructions
    assert "[Large tool output removed" not in compacted_only[0].content

    # Log with both unpinned <agent-instructions> and an actual large tool output:
    # Phase 2 compacts the tool output and leaves <agent-instructions> untouched.
    large_tool_output = "Ran command: `cat big.log`\n" + ("log line entry\n" * 1000)
    msgs_mixed = [
        Message("system", agent_instructions, datetime.now(tz=timezone.utc)),
        Message("user", "Inspect big.log", datetime.now(tz=timezone.utc)),
        Message(
            "assistant",
            "```shell\ncat big.log\n```",
            datetime.now(tz=timezone.utc),
        ),
        Message("system", large_tool_output, datetime.now(tz=timezone.utc)),
    ]
    limit_mixed = len_tokens(msgs_mixed[:3], model.model) + 500
    compacted_mixed = list(auto_compact_log(msgs_mixed, limit=limit_mixed))
    assert compacted_mixed[0].content == agent_instructions
    assert "[Large tool output removed" in compacted_mixed[3].content


def test_symlink_workspace_no_duplicates_and_preserves_git_boost(
    tmp_path: Path,
) -> None:
    """Symlinked workspaces must not duplicate files or drop git status boosts."""
    import subprocess

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)

    subprocess.run(["git", "init", "-q"], cwd=real, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=real, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=real, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=real, check=True)
    subprocess.run(
        ["git", "config", "core.hooksPath", str(real / "no-hooks")],
        cwd=real,
        check=True,
    )
    (real / "a.py").write_text("a = 1\n")
    (real / "b.py").write_text("b = 2\n")
    subprocess.run(["git", "add", "a.py", "b.py"], cwd=real, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=real, check=True)
    (real / "staged_new.py").write_text("s = 3\n")
    subprocess.run(["git", "add", "staged_new.py"], cwd=real, check=True)

    msgs = [Message("user", "check a.py", files=[Path("a.py")])]
    cfg = FileSelectorConfig(strategy="rule")

    selected_real = select_relevant_files(
        msgs, workspace=real, use_selector=True, config=cfg
    )
    selected_link = select_relevant_files(
        msgs, workspace=link, use_selector=True, config=cfg
    )

    assert selected_real == [
        (real / "staged_new.py").resolve(),
        (real / "a.py").resolve(),
        (real / "b.py").resolve(),
    ]
    assert selected_link == selected_real
    assert len(selected_link) == len(set(selected_link))


def test_workspace_discovery_excludes_external_symlink(tmp_path: Path) -> None:
    import subprocess

    from gptme.context.selector.file_selector import get_workspace_files

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("private target")
    (workspace / "link.txt").symlink_to(outside)
    inside = workspace / "inside.txt"
    inside.write_text("workspace content")
    # Exercise git discovery explicitly, independent of parent repos or TMPDIR.
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(["git", "add", "link.txt", "inside.txt"], cwd=workspace, check=True)
    assert get_workspace_files(workspace) == [inside]


def test_reduce_skips_signed_thinking() -> None:
    thinking = Message(
        "assistant",
        "<!-- think-sig:signature -->\n<details><summary>Thinking</summary>\n"
        + "reasoning line\n" * 4000
        + "</details>",
    )
    output = Message("system", "```text\n" + "output line\n" * 500 + "```")
    messages = [thinking, output]
    reduced = list(reduce_log(messages, limit=len_tokens(messages, "gpt-4") - 500))
    assert reduced[0].content == thinking.content
    assert reduced[1].content != output.content


def test_tool_output_marker_survives_intervening_warning() -> None:
    from gptme.tools.autocompact.engine import _is_tool_output

    warning = Message("system", "ShellCheck warning")
    output = Message("system", "actual output", metadata={"tool_call": 0})
    assert _is_tool_output(output, warning)


def test_phase2_ignores_ui_only_notices_between_call_and_result() -> None:
    from gptme.tools.autocompact import estimate_compaction_savings

    model = get_default_model() or get_model("gpt-4")
    messages = [
        Message("user", "Inspect the log"),
        Message("assistant", "```shell\ncat big.log\n```"),
        Message("system", "hook notice", ui_only=True),
        Message("system", "another notice", ui_only=True),
        Message("system", "log entry\n" * 4000),
    ]
    limit = 1000
    _, savings, _ = estimate_compaction_savings(messages, limit=limit)
    assert savings > 2000
    compacted = list(auto_compact_log(messages, limit=limit))
    assert len_tokens([m for m in compacted if not m.ui_only], model.model) < limit
    assert "[Large tool output removed" in compacted[-1].content
    assert compacted[2:4] == messages[2:4]

    # Transparency applies only to UI notices, not provider-visible instructions.
    messages.insert(4, Message("system", "Follow these additional instructions."))
    _, savings, _ = estimate_compaction_savings(messages, limit=limit)
    assert savings == 0
    assert (
        list(auto_compact_log(messages, limit=limit))[-1].content
        == messages[-1].content
    )


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_reduce_preserves_unsigned_reasoning(tag: str) -> None:
    thinking = Message(
        "assistant",
        f"<{tag}>\n<details><summary>Reasoning</summary>\n"
        + "reasoning line\n" * 4000
        + f"</details>\n</{tag}>",
    )
    output = Message("system", "```text\n" + "output line\n" * 500 + "```")
    messages = [thinking, output]
    reduced = list(reduce_log(messages, limit=len_tokens(messages, "gpt-4") - 500))
    assert reduced[0].content == thinking.content
    assert reduced[1].content != output.content


def test_workspace_discovery_skips_symlink_loop(tmp_path: Path) -> None:
    import subprocess

    from gptme.context.selector.file_selector import get_workspace_files

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "loop").symlink_to("loop")
    inside = tmp_path / "inside.txt"
    inside.write_text("workspace content")
    subprocess.run(["git", "add", "loop", "inside.txt"], cwd=tmp_path, check=True)
    assert get_workspace_files(tmp_path) == [inside]


@pytest.mark.parametrize("barrier", [False, True])
def test_phase0_ignores_ui_notices_but_preserves_visible_barriers(
    barrier: bool,
) -> None:
    from gptme.tools.autocompact import estimate_compaction_savings
    from gptme.tools.autocompact.engine import (
        prune_stale_tool_outputs,
        shadow_prune_stale_tool_outputs,
    )

    model = get_default_model() or get_model("gpt-4")
    messages = [
        Message("user", "Inspect the log"),
        Message("assistant", "```shell\ncat big.log\n```"),
        Message("system", "hook notice\n" * 400, ui_only=True),
        Message("system", "another notice", ui_only=True),
    ]
    if barrier:
        messages.append(Message("system", "Follow these additional instructions."))
    output_idx = len(messages)
    messages.append(Message("system", "log entry\n" * 400))
    messages.extend(
        [
            Message("user", "Continue"),
            Message("assistant", "Okay"),
            Message("user", "Next"),
        ]
    )
    assert 200 < len_tokens(messages[output_idx].content, model.model) < 2000

    pruned, saved = prune_stale_tool_outputs(messages, model.model)
    shadow = shadow_prune_stale_tool_outputs(messages, model.model)
    _, estimated, _ = estimate_compaction_savings(messages, limit=500)
    assert pruned[2:4] == messages[2:4]
    assert all(d.idx not in (2, 3) for d in shadow)
    if barrier:
        assert pruned == messages
        assert all(d.decision == "keep" and d.idx != output_idx for d in shadow)
        assert saved == estimated == 0
    else:
        assert "[Stale tool output pruned" in pruned[output_idx].content
        assert [(d.idx, d.decision) for d in shadow] == [(output_idx, "drop")]
        assert saved > 0
        assert estimated == shadow[0].tokens_saved > 0
