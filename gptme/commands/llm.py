"""
LLM-related commands: model, tools, context, tokens, btw.
"""

import re
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .base import CommandContext, command

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from ..config import ChatConfig
    from ..llm.models import ModelMeta
    from ..logmanager import LogManager
    from ..message import Message
    from ..prompts import ContextMode
    from ..tools import ToolFormat


def _complete_model(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete model names using dynamic fetching with caching.

    Uses the same model listing logic as gptme-util models list --simple.
    Caching is handled by get_model_list() in models.py.
    """
    from ..llm.models import (  # fmt: skip
        MODELS,
        PROVIDERS,
        get_default_model,
        get_model_list,
    )

    completions: list[tuple[str, str]] = []
    current = get_default_model()

    # Check if user is typing a provider prefix
    if "/" not in partial:
        # Show provider/ prefixes that match
        for provider in PROVIDERS:
            provider_prefix = f"{provider}/"
            if provider_prefix.startswith(partial) or provider.startswith(partial):
                # Count models for this provider
                model_count = len(MODELS.get(provider, {}))
                desc = f"{model_count} models" if model_count else "dynamic"
                completions.append((provider_prefix, desc))

    # Get full model list (cached in get_model_list), excluding deprecated
    try:
        models = get_model_list(dynamic_fetch=True, include_deprecated=False)
        for model_meta in models:
            full_name = model_meta.full
            if full_name.startswith(partial):
                is_current = current and current.full == full_name
                desc = "(current)" if is_current else ""
                completions.append((full_name, desc))
    except (ImportError, ValueError, AttributeError, OSError):
        # Fall back to empty list on error (provider prefixes will still show)
        pass

    # Deduplicate while preserving order
    seen = set()
    unique_completions = []
    for item in completions:
        if item[0] not in seen:
            seen.add(item[0])
            unique_completions.append(item)

    return unique_completions[:30]  # Limit to 30 completions


def _replacement_prompt(
    chat_config: "ChatConfig",
    *,
    model: str,
    tool_format: "ToolFormat",
    previous_messages: "Iterable[Message]",
    system_prompt: str | None = None,
    context_mode: "ContextMode | None" = None,
    context_include: list[str] | None = None,
) -> list["Message"]:
    """Generate a replacement startup prompt after runtime configuration changes.

    The prompt choices recorded with the conversation (``--system``,
    ``--no-workspace``, ``--context-include``) carry over unless overridden.
    ``--system`` replaces the persisted HTTP base-prompt selection or workspace
    default. ``chat_config.system_prompt``, which the server saves, is added to
    it, as when the conversation was created.
    """
    from ..config import (  # fmt: skip
        get_config,
        get_project_config,
        load_user_config,
        set_config,
    )
    from ..message import Message  # fmt: skip
    from ..profiles import get_profile  # fmt: skip
    from ..prompts import get_prompt  # fmt: skip
    from ..prompts.workspace import mark_no_workspace  # fmt: skip
    from ..tools import get_tools  # fmt: skip
    from .resume_prompt import (  # fmt: skip
        ResumePromptArgs,
        saved_prompt_args,
        stamp_prompt_args,
    )

    previous_messages = list(previous_messages)
    saved = saved_prompt_args(
        previous_messages, chat_system_prompt=chat_config.system_prompt
    )
    if context_mode is None:
        context_mode, context_include = saved.context_mode, saved.context_include
    if system_prompt is None:
        system_prompt = saved.system_prompt
    # A full reload would clear loaded tools and discard the active chat config.
    set_config(replace(get_config(), user=load_user_config()))
    project_config = get_project_config(chat_config.workspace)
    prompt = (
        chat_config.prompt
        if chat_config.prompt is not None
        else (project_config.system if project_config else None) or "full"
    )
    if system_prompt is not None:
        prompt = system_prompt
    # Carry the conversation's persisted agent profile into the replacement:
    # otherwise a runtime /model or /tools switch silently drops the profile
    # that the superseded startup prompt used to carry.
    profile = (
        get_profile(chat_config.agent_profile) if chat_config.agent_profile else None
    )
    generation = uuid4().hex
    messages = get_prompt(
        get_tools(),
        prompt=prompt,
        interactive=chat_config.interactive,
        tool_format=tool_format,
        model=model,
        workspace=chat_config.workspace,
        agent_path=chat_config.agent,
        profile=profile,
        context_mode=context_mode,
        context_include=context_include,
        prompt_generation=generation,
        previous_messages=previous_messages,
    )
    added = chat_config.system_prompt
    # The server's own message with this text is not pinned, so it stays in the
    # history when the startup prompt is replaced. Don't send it twice, and don't
    # add it to an explicit --system that already is this text.
    if (
        added
        and added != system_prompt
        and not any(
            msg.role == "system"
            and not msg.pinned
            and msg.content == added
            and "prompt_generation" not in (msg.metadata or {})
            for msg in previous_messages
        )
    ):
        messages.append(
            Message(
                "system",
                added,
                hide=True,
                pinned=True,
                metadata={"prompt_generation": generation},
            )
        )
    if context_mode == "selective" and context_include == []:
        messages = mark_no_workspace(messages)
    return stamp_prompt_args(
        messages, ResumePromptArgs(system_prompt, context_mode, context_include)
    )


@command("model", completer=_complete_model)
def cmd_model(ctx: CommandContext) -> "Generator[Message, None, None]":
    """Show or switch the current model."""
    from ..config import ChatConfig  # fmt: skip
    from ..llm import get_provider_from_model, init_llm  # fmt: skip
    from ..llm.models import (  # fmt: skip
        get_default_model,
        get_model,
        set_default_model,
    )
    from ..tools.base import get_tool_format, set_tool_format  # fmt: skip

    if ctx.args:
        new_model = ctx.args[0]
        # Start the provider before anything is switched or saved. Otherwise a
        # typo or a missing key ends the session at the next message, and the
        # saved model keeps the conversation from being resumed. Providers
        # (plugins too) raise whatever they like here.
        try:
            provider = get_provider_from_model(get_model(new_model).full)
            init_llm(provider)
            if provider == "openai-subscription":
                # Its init succeeds without a login
                from ..llm.llm_openai_subscription import get_auth  # fmt: skip

                get_auth()
        except Exception as e:
            reason = e.args[0] if isinstance(e, KeyError) and e.args else e
            print(f"Can't switch to {new_model}: {reason}")
            if current := get_default_model():
                print(f"Still using {current.full}. Use /models to list models.")
            return
        current_tool_format = get_tool_format()
        set_default_model(new_model)
        model_meta = get_default_model()
        assert model_meta is not None
        new_tool_format = model_meta.default_tool_format or current_tool_format

        # Persist all dependent runtime state before appending a replacement
        # generated prompt. Historical prompts remain in the append-only log;
        # prepare_messages() only sends the newest generation to providers.
        chat_config = ChatConfig.from_logdir(ctx.manager.logdir)
        chat_config.model = new_model
        chat_config.tool_format = new_tool_format
        chat_config.save()
        set_tool_format(new_tool_format)
        yield from _replacement_prompt(
            chat_config,
            model=model_meta.full,
            tool_format=new_tool_format,
            previous_messages=ctx.manager.log,
        )
        print(f"Set model to {new_model}")
        if new_tool_format != current_tool_format:
            print(f"Switched tool format to '{new_tool_format}'")
    else:
        model = get_default_model()
        if not model:
            print("No model configured. Use `/model <model>` to set one.")
            return
        print(f"Current model: {model.full}")
        print(
            f"  price: input ${model.price_input}/Mtok, output ${model.price_output}/Mtok"
        )
        print(f"  context: {model.context}, max output: {model.max_output}")
        print(
            f"  (streaming: {model.supports_streaming}, vision: {model.supports_vision})"
        )


@command("models")
def cmd_models(ctx: CommandContext) -> None:
    """List available models, of one provider if named."""
    ctx.manager.undo(1, quiet=True)
    _print_available_models(ctx.args[0] if ctx.args else None)


def _complete_tools(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete tool names for /tools command."""
    from ..tools import get_available_tools  # fmt: skip

    subcommands = [
        ("load", "Load a tool mid-conversation"),
    ]
    # If first arg, suggest subcommands and tool names
    if not _prev_args:
        completions = subcommands[:]
        for tool in get_available_tools():
            completions.append((tool.name, tool.desc[:60]))
        return [(name, desc) for name, desc in completions if name.startswith(partial)]
    # If after "load", suggest unloaded tools (only available ones with satisfied deps)
    if _prev_args and _prev_args[0] == "load":
        from ..tools import get_tools  # fmt: skip

        loaded_names = {t.name for t in get_tools()}
        return [
            (t.name, t.desc[:60])
            for t in get_available_tools()
            if t.name not in loaded_names
            and t.is_available
            and t.name.startswith(partial)
        ]
    return []


@command("tools", completer=_complete_tools)
def cmd_tools(ctx: CommandContext):
    """Show available tools or load new ones mid-conversation.

    Usage:
        /tools              List loaded tools (with hint about others)
        /tools <name>       Show detailed info for a specific tool
        /tools --all        Show all available tools including unloaded
        /tools load <name>  Load a tool into the current conversation
        /tools load <path.py>  Load tools from a Python file
    """
    from ..config import ChatConfig, get_config  # fmt: skip
    from ..llm.models import get_default_model  # fmt: skip
    from ..tools import (  # fmt: skip
        get_available_tools,
        get_tool,
        get_tools,
        load_tool,
        load_tools_from_file,
        relative_spec_additions,
        relative_tool_selector,
        resolve_tool_allowlist_spec,
        tool_matches_allowlist,
        unavailable_tools,
    )
    from ..tools._allowlist import is_tool_file_path
    from ..tools.base import get_tool_format  # fmt: skip
    from ..util.tool_format import (  # fmt: skip
        escape_for_display,
        format_tool_info,
        format_tools_list,
    )
    from ..util.workspace import resolve_in_workspace  # fmt: skip

    show_all = ctx.args and ctx.args[0] == "--all"
    args = [a for a in ctx.args if a != "--all"] if ctx.args else []

    # Handle /tools load <name|path.py>
    if args and args[0] == "load":
        if len(args) < 2:
            print("Usage: /tools load <name|path.py>")
            print("Available unloaded tools:")
            loaded_names = {t.name for t in get_tools()}
            for t in sorted(get_available_tools(), key=lambda t: t.name):
                if t.name not in loaded_names:
                    print(
                        f"  {escape_for_display(t.name)}: {escape_for_display(t.desc)}"
                    )
            return

        tool_name = args[1]
        # A ``watch`` already loaded here came from the session, not from this
        # load (a plugin tool may require it).
        watch_before_load = "watch" in {t.name for t in get_tools()}
        try:
            if is_tool_file_path(tool_name):
                path = resolve_in_workspace(Path(tool_name))
                new_tools = load_tools_from_file(path)
            else:
                new_tools = [load_tool(tool_name, allow_required=True)]
        except (ValueError, OSError, RuntimeError) as e:
            print(f"Error: {escape_for_display(str(e))}")
            return

        for new_tool in new_tools:
            print(
                f"Tool '{escape_for_display(str(new_tool.name))}' loaded successfully."
            )

        # The tool overview is part of the generated startup prompt. Replace the
        # full generation so the provider sees one authoritative tool set.
        tool_format = get_tool_format()
        chat_config = ChatConfig.from_logdir(ctx.manager.logdir)
        live_chat = get_config().chat
        live_here = live_chat is not None and live_chat._logdir == ctx.manager.logdir
        resolved_names = [tool.name for tool in get_tools()]
        # Names the user picked, before this load replaces them.
        chosen = [tool.name for tool in new_tools]
        selection = chat_config.tools
        if live_here and live_chat is not None:
            selection = live_chat.tools
            if (
                live_chat._tools_before_mode_adjustment is not None
                and tuple(live_chat.tools or ()) == live_chat._relative_tools
            ):
                selection = list(live_chat._tools_before_mode_adjustment)
        spec = relative_tool_selector(selection)
        if spec:
            chosen.extend(relative_spec_additions(spec))
        else:
            chosen.extend(selection or [])
        provenance_spec = (
            relative_tool_selector(live_chat.tools)
            if live_here and live_chat is not None
            else spec
        )
        if provenance_spec:
            # Direct init_tools callers can leave the relative spec unresolved
            # on ChatConfig. Recover its provenance without asking MCP servers.
            _, implicit_watch = resolve_tool_allowlist_spec(
                provenance_spec,
                interactive=watch_before_load,
                include_mcp=False,
                strict=False,
            )
            chat_config.implicit_watch = implicit_watch and "watch" in resolved_names
        elif live_here and live_chat is not None:
            # The loaded run may use a different selection from disk (an env
            # limit, or settings saved from another frontend). Its provenance
            # describes the tools this command is about to freeze.
            implicit_watch = (
                watch_before_load
                if live_chat.tools is None
                else live_chat.implicit_watch
            )
            chat_config.implicit_watch = implicit_watch and "watch" in resolved_names
        elif chat_config.tools is None:
            # Plain defaults: a loaded ``watch`` can only have come from
            # ``init_tools``' interactive default (an explicit ``/tools load
            # watch`` saves a concrete list). Record that provenance before the
            # concrete list replaces ``None``, or a later non-interactive resume
            # treats the automatic tool as explicitly chosen.
            chat_config.implicit_watch = watch_before_load
        # Keep saved tools that cannot run here, so they return where they can.
        kept = unavailable_tools(
            tuple(
                chosen_name
                for saved in chat_config._saved_tools
                for chosen_name in (
                    # A ``-x`` spec names no tool the user chose, but a
                    # ``-x,+y`` one chose ``y``.
                    relative_spec_additions(saved)
                    if saved.startswith(("+", "-"))
                    else [saved]
                )
            )
        )
        loaded = get_tools()
        required = {name for tool in loaded for name in tool.requires_tools}
        persisted_tools = list(
            dict.fromkeys(
                str(tool.source_path) if tool.source_path else tool.name
                for tool in loaded
                # An autonomous run adds `complete` by itself; saved as a choice
                # it would stay on when the conversation is resumed interactively.
                # A loaded tool that requires it keeps it.
                if tool.name != "complete"
                or tool.name in required
                or tool_matches_allowlist(tool.name, chosen, tool.hints)
            )
        )
        # Keep file paths first, as in a fresh explicit file selection.
        files = [tool for tool in persisted_tools if is_tool_file_path(tool)]
        names = [tool for tool in persisted_tools if not is_tool_file_path(tool)]
        persisted_tools = list(dict.fromkeys([*files, *names, *kept]))
        chat_config.tools = persisted_tools
        # A load is an explicit replacement: freeze the resolved names so a
        # stored ``+x``/``-x`` selector cannot reappear on CLI resume.
        # Keep the existing or recovered provenance unless this load is watch
        # itself, or a loaded tool requires it: the concrete list names that
        # tool, so a non-interactive resume must not drop its watch.
        if any(tool.name == "watch" for tool in new_tools) or "watch" in required:
            chat_config.implicit_watch = False
        if live_here and live_chat is not None and live_chat._tools_for_this_run:
            # The environment limits this run only (resume under
            # GPTME_TOOL_ALLOWLIST): the loaded set is its expansion, not the
            # conversation's selection. Load for this run; leave the saved
            # tools and the live save hints alone.
            print("Loaded for this run only: the environment limits its tools.")
        else:
            chat_config.save()
            # Auto-naming and other later saves use the session's live
            # ChatConfig. Update it too, or its persistence hint would
            # resurrect the selector.
            if live_here and live_chat is not None:
                live_chat.tools = persisted_tools.copy()
                live_chat._relative_tool_spec = None
                live_chat._tools_before_mode_adjustment = None
                live_chat._saved_tools_to_persist = None
                live_chat.implicit_watch = chat_config.implicit_watch
                # save() drops a complete-exclusion that belonged to the list
                # this load replaced. The hints above are cleared, so the next
                # save of this object would otherwise write the old flag back.
                live_chat.exclude_complete = chat_config.exclude_complete
        model = get_default_model()
        if model is None:
            raise ValueError("No model configured")
        yield from _replacement_prompt(
            chat_config,
            model=model.full,
            tool_format=tool_format,
            previous_messages=ctx.manager.log,
        )
        return

    if args:
        # Show info for specific tool
        tool_name = args[0]
        # Look in both loaded and available tools
        tool = get_tool(tool_name)
        if not tool:
            # Check if it's an available but not loaded tool
            available_dict = {t.name: t for t in get_available_tools()}
            if tool_name in available_dict:
                tool = available_dict[tool_name]
            else:
                print(f"Tool '{escape_for_display(tool_name)}' not found.")
                print(
                    "Loaded tools:",
                    ", ".join(escape_for_display(t.name) for t in get_tools()),
                )
                print(
                    "Available tools:",
                    ", ".join(escape_for_display(n) for n in available_dict),
                )
                return
        print(format_tool_info(tool))
    else:
        # List tools
        loaded = get_tools()
        available = get_available_tools()

        if show_all:
            print(format_tools_list(available, show_all=True))
        else:
            print(format_tools_list(loaded, show_all=False))

            # Show hint about other available tools
            loaded_names = {t.name for t in loaded}
            unloaded = [t for t in available if t.name not in loaded_names]
            if unloaded:
                unloaded_names = ", ".join(
                    escape_for_display(n) for n in sorted(t.name for t in unloaded)
                )
                print(
                    f"\nOther available tools (use '/tools load <name>' to add): {unloaded_names}"
                )


@command("context")
def cmd_context(ctx: CommandContext) -> None:
    """Show retained-log token breakdown and last provider-reported input."""
    from ..llm.models import get_default_model  # fmt: skip
    from ..tools import ToolUse  # fmt: skip
    from ..util import console  # fmt: skip
    from ..util.context_measurement import last_provider_input_tokens  # fmt: skip
    from ..util.context_savings import summarize_context_savings  # fmt: skip
    from ..util.tokens import len_tokens  # fmt: skip

    # Try to use the current model's tokenizer, fallback to gpt-4
    current_model = get_default_model()
    tokenizer_model = "gpt-4"
    is_approximate = True

    if current_model:
        # Use matching tokenizer for OpenAI models
        if current_model.provider == "openai" or (
            current_model.provider == "openrouter"
            and current_model.model.startswith("openai/")
        ):
            tokenizer_model = current_model.model.split("/")[-1]
            is_approximate = False

    # Track token counts by category
    by_role: dict[str, int] = defaultdict(int)
    by_type: dict[str, int] = defaultdict(int)

    # Count retained log text. Hidden/pruned messages may still be on disk
    # even though prepare_messages drops them before the next request.
    for msg in ctx.manager.log.messages:
        content_tokens = len_tokens(msg.content, tokenizer_model)

        # Count by role
        by_role[msg.role] += content_tokens

        # Categorize content type
        # Check for tool uses
        tool_uses = list(ToolUse.iter_from_content(msg.content))
        if tool_uses:
            by_type["tool_use"] += content_tokens
        # Check for thinking blocks (Anthropic uses <thinking> tags)
        elif "<thinking>" in msg.content or "<think>" in msg.content:
            by_type["thinking"] += content_tokens
        else:
            by_type["message"] += content_tokens

    # Calculate totals
    total_tokens = sum(by_role.values())

    # Display breakdown
    console.log("[bold]Token Usage by Role:[/bold]")
    for role in ["system", "user", "assistant"]:
        tokens = by_role.get(role, 0)
        pct = (tokens / total_tokens * 100) if total_tokens > 0 else 0
        console.log(f"  {role:10s}: {tokens:6,} ({pct:5.1f}%)")

    console.log("\n[bold]Token Usage by Type:[/bold]")
    for type_name, tokens in sorted(by_type.items(), key=lambda x: x[1], reverse=True):
        pct = (tokens / total_tokens * 100) if total_tokens > 0 else 0
        console.log(f"  {type_name:10s}: {tokens:6,} ({pct:5.1f}%)")

    console.log(f"\n[bold]Retained log estimate:[/bold] {total_tokens:,} tokens")
    console.log(
        "[dim](log size, not provider input; request preparation may prune this log)[/dim]"
    )

    savings = summarize_context_savings(ctx.manager.logdir)
    if savings.entries:
        console.log("\n[bold]Context Savings:[/bold]")
        console.log(
            "  "
            f"{savings.total_saved_tokens:,} tokens saved across "
            f"{savings.entries} truncated tool output(s)"
        )
        for source, saved_tokens in sorted(
            savings.saved_tokens_by_source.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            calls = savings.calls_by_source[source]
            console.log(
                f"  {source:10s}: {saved_tokens:6,} tokens across {calls} call(s)"
            )
        console.log(
            f"[dim]  largest single save: {savings.max_saved_tokens:,} tokens[/dim]"
        )

    # Historical last request input, not a prediction of the next prepared request.
    if current_model and current_model.context > 0:
        context_limit = current_model.context
        last_input = last_provider_input_tokens(
            ctx.manager.log.messages, current_model.full
        )
        if last_input is None:
            console.log(
                f"[bold]Last provider input:[/bold] unknown (window {context_limit:,})"
            )
        else:
            # Do not clamp overflow: a large historical request should still
            # show e.g. 185%, not a hidden 100%.
            utilization = 100 * last_input / context_limit
            if utilization > 80:
                color = "red"
            elif utilization > 50:
                color = "yellow"
            else:
                color = "green"
            console.log(
                f"[bold]Last provider input:[/bold] [{color}]{utilization:.0f}%[/{color}] "
                f"({last_input:,} / {context_limit:,})"
            )
        if current_model.max_output:
            console.log(f"[dim]  max output: {current_model.max_output:,} tokens[/dim]")

    if is_approximate:
        console.log(f"[dim](approximate, using {tokenizer_model} tokenizer)[/dim]")


@command("tokens", aliases=["cost"])
def cmd_tokens(ctx: CommandContext) -> None:
    """Show token usage and costs.

    Shows session costs (current session) and conversation costs (all messages)
    when both are available. Falls back to approximation for old conversations.
    """
    from ..util.cost_display import (
        display_costs,
        gather_conversation_costs,
        gather_per_step_costs,
        gather_session_costs,
    )

    session = gather_session_costs()
    # Not .log: after a compaction, that is a summary and what came after it.
    messages = ctx.manager.history_log.messages
    conversation = gather_conversation_costs(messages)
    per_step = gather_per_step_costs(messages)
    display_costs(session, conversation, per_step=per_step)


_BTW_INSTRUCTION = (
    "The user is asking a quick side question (/btw). Answer it briefly, "
    "using the conversation above as context. Do not call or use any tools "
    "and do not continue the main task: this question and your answer are "
    "not saved to the conversation."
)


# Redacted thinking is opaque: "<think redacted>\n...\n</think redacted>".
_REDACTED_THINK_RE = re.compile(r"<think redacted>.*?</think redacted>\s*", re.DOTALL)
# OpenAI/DeepSeek stream unsigned reasoning as a block (newline after opener).
# An inline ``<think>...</think>`` that starts the answer is a literal example.
_LEADING_ADAPTER_THINK_RE = re.compile(
    r"<(think|thinking)>\n(?:(?!<(?:think|thinking)>\n).)*?</\1>"
    r"(?=[^\S\n]*(?:\n|\Z))\s*",
    re.DOTALL,
)


def _unclosed_leading_think(text: str) -> bool:
    """True when leftover is unfinished adapter reasoning.

    Complete adapter blocks (newline after the opener, closer at end of line)
    have already been stripped. A leftover that still starts with that form,
    or with an unclosed redacted/inline tag, is a max_tokens cut-off. A quoted
    ``</think>`` in unfinished reasoning must not count as a closer.
    """
    if text.startswith(("<think>\n", "<thinking>\n", "<think redacted>")):
        return True
    for tag in ("think", "thinking"):
        if text.startswith(f"<{tag}>") and f"</{tag}>" not in text:
            return True
    return False


def _answer_without_thinking(content: str) -> str:
    """The answer text with the model's reasoning blocks removed.

    Anthropic thinking is streamed as length-framed
    ``<think>...<!-- think-sig: ... -->`` blocks. OpenAI/DeepSeek stream a
    leading ``<think>\\n...\\n</think>`` block. Reuse the adapter's parser for
    signed/framed blocks: reasoning may contain ``</think>`` itself, and a
    literal ``<think>`` example that starts the answer must survive
    (gptme/gptme#6424).
    """
    from ..llm.llm_anthropic import _extract_thinking_content  # fmt: skip

    text = _REDACTED_THINK_RE.sub("", content)
    # Skip the generic leading-unsigned heuristic: it treats a literal tag
    # example at the start of the answer as reasoning.
    text = _extract_thinking_content(text, leading_unsigned=False)[1].lstrip()
    while match := _LEADING_ADAPTER_THINK_RE.match(text):
        text = text[match.end() :]
    text = text.strip()
    # A reply cut off by max_tokens mid-reasoning leaves an unclosed leading block.
    if _unclosed_leading_think(text):
        return ""
    return text


def _btw_model(question: str) -> "tuple[ModelMeta | None, str]":
    """The model to ask, or None and the reason why the question can't be asked."""
    from ..llm.models import get_default_model  # fmt: skip

    if not question:
        return None, "Usage: /btw <question>  (ask a side question; not saved)"
    if (model := get_default_model()) is None:
        return None, "No model loaded; cannot answer /btw."
    return model, ""


def _ask_btw(manager: "LogManager", question: str, model: "ModelMeta") -> "Message":
    from ..llm import reply  # fmt: skip
    from ..llm.llm_anthropic import native_web_search_disabled  # fmt: skip
    from ..llm.recovery import independent_recovery_scope  # fmt: skip
    from ..logmanager import prepare_messages  # fmt: skip
    from ..message import Message  # fmt: skip

    msgs = prepare_messages(
        manager.log.messages, manager.workspace, logdir=manager.logdir
    )
    msgs.append(Message("user", f"{_BTW_INSTRUCTION}\n\nSide question: {question}"))

    # tools=None: no tool schemas are offered. The answer is never appended to
    # the log or passed to execute_msg, so any tool block in it is ignored.
    # The Anthropic adapter adds its native search tool from an env var even
    # when tools=None, so opt this thread's request out of it.
    with (
        native_web_search_disabled(),
        independent_recovery_scope(inherit_deadline=False),
    ):
        return reply(
            msgs, model.full, stream=True, tools=None, workspace=manager.workspace
        )


def answer_side_question(ctx: CommandContext) -> str:
    """Answer ``/btw`` as text. Only reads the log, so it can run beside a turn."""
    question = ctx.full_args.strip()
    model, problem = _btw_model(question)
    if model is None:
        return problem
    return _answer_without_thinking(_ask_btw(ctx.manager, question, model).content)


@command("btw")
def cmd_btw(ctx: CommandContext) -> None:
    """Ask a side question about the conversation without saving it.

    The model sees the conversation so far, but the question and answer are
    never added to the log, and no tools are offered or executed.
    """
    from ..message import is_output_json, is_output_quiet  # fmt: skip

    question = ctx.full_args.strip()
    model, problem = _btw_model(question)
    if model is None:
        print(problem)
        return

    # The /btw message itself was already undone by the command decorator.
    answer = _ask_btw(ctx.manager, question, model)

    # reply() streams the answer itself only in text mode. In quiet mode (the
    # TUI captures stdout during commands) and JSON mode it prints nothing, so
    # show the returned answer through the mode-aware path, still unsaved.
    # JSON mode: the command wrapper captures stdout and wraps it in one event.
    # Reasoning models embed <think> blocks (with signature comments) in the
    # content; drop them so only the answer is shown.
    if is_output_json() or is_output_quiet():
        print(_answer_without_thinking(answer.content))


def _print_available_models(provider: str | None = None) -> None:
    """Print the available models of all providers, or of ``provider``."""
    from ..llm.models import list_models  # fmt: skip

    list_models(provider_filter=provider, dynamic_fetch=True)
