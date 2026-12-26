"""
Shared tool formatting utilities.

Design Goals (documented for LLMs and contributors):

1. **Human-readable**: Easy to scan quickly
   - Consistent alignment and spacing
   - Status icons (✓/✗) for quick visual parsing
   - Truncated descriptions for overview

2. **Agent-friendly**: Parseable, consistent structure
   - Markdown headers for sections (## Instructions, ## Examples)
   - Consistent field names (Status:, Tokens:)
   - No variable formatting between tools

3. **Context-efficient**: No unnecessary verbosity
   - Compact mode for token-constrained contexts
   - Options to omit examples/tokens when not needed
   - Descriptions truncated to 50 chars in list view

4. **Progressive disclosure**: Summary first, details on demand
   - List shows name + short description
   - Info command shows full details
   - Hints guide users to more detailed commands

These formatters are used by both:
- /tools command (in-session)
- gptme-util tools (CLI utility)

Tool metadata can come from MCP servers, so the human-readable formatters
escape invisible and terminal-control characters in it the same way
``gptme-util mcp test`` does: ``visible(sanitize_for_prompt(...))``. Only the
displayed copy is escaped; the ToolSpec the model sees is not modified.

The unified format ensures consistency across:
- CLI help output
- In-session commands
- Generated system prompts
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..tools.base import ToolSpec


def escape_for_display(text: str, *, allow_newlines: bool = False) -> str:
    """Escape invisible/control characters in tool metadata shown to the user.

    Like ``gptme-util mcp test`` (``visible(sanitize_for_prompt(...))``):
    terminal control characters, bidi overrides and zero-width characters
    become ``\\xNN`` escapes, and other invisible format characters become
    ``\\uXXXX``/``\\UXXXXXXXX``. ``allow_newlines`` keeps line breaks in
    multi-line sections.

    Tabs are the exception: they are ordinary layout whitespace in tool
    examples, so multi-line sections keep them as literal tabs and single-line
    contexts show a space instead. Splitting on the tab character first keeps
    a literal ``\\x09`` in the input untouched.
    """
    from ..config.trust import sanitize_for_prompt  # fmt: skip
    from ..mcp.description_lint import visible  # fmt: skip

    def escape(part: str) -> str:
        return visible(sanitize_for_prompt(part, allow_newlines=allow_newlines))

    if allow_newlines:
        return "\t".join(escape(part) for part in text.split("\t"))
    return escape(text.replace("\t", " "))


def tool_to_dict(tool: "ToolSpec") -> dict[str, Any]:
    """Convert a ToolSpec to a JSON-serializable dictionary.

    Returns a dict with tool metadata suitable for machine consumption.
    """
    return {
        "name": tool.name,
        "desc": tool.desc,
        "available": tool.is_available,
        "disabled_by_default": tool.disabled_by_default,
        "block_types": tool.block_types,
        "has_execute": bool(tool.execute),
        "functions": [f.name for f in tool.functions] if tool.functions else [],
        "commands": list(tool.commands.keys()) if tool.commands else [],
        "is_mcp": bool(tool.is_mcp),
    }


def format_tool_summary(
    tool: "ToolSpec",
    show_status: bool = True,
    use_color: bool = True,
    show_default: bool = False,
) -> str:
    """Format a single tool as a one-line summary.

    Args:
        tool: The tool to format
        show_status: Whether to show availability status icon
        use_color: Whether to colorize the status icon
        show_default: Whether to mark non-default tools

    Returns:
        A single line like: "✓ shell        Execute shell commands"
    """
    import click

    status = ""
    if show_status:
        if tool.is_available:
            icon = click.style("✓", fg="green") if use_color else "✓"
        else:
            icon = click.style("✗", fg="red") if use_color else "✗"
        status = f"{icon} "

    # Truncate description to keep it scannable. Escape after truncating so a
    # cut never splits an escape sequence.
    desc = tool.desc.rstrip(".")
    if len(desc) > 50:
        desc = desc[:47] + "..."
    desc = escape_for_display(desc)

    # Mark non-default tools
    suffix = ""
    if (
        show_default
        and hasattr(tool, "disabled_by_default")
        and tool.disabled_by_default
    ):
        suffix = click.style(" [+]", fg="yellow", dim=True) if use_color else " [+]"

    return f"{status}{escape_for_display(tool.name):<12} {desc}{suffix}"


def format_tools_list(
    tools: list["ToolSpec"],
    show_all: bool = False,
    show_status: bool = True,
    compact: bool = False,
    show_defaults: bool = True,
    use_color: bool = True,
) -> str:
    """Format a list of tools for display.

    Args:
        tools: List of tools to format
        show_all: Include unavailable tools
        show_status: Show ✓/✗ status icons
        compact: Use more compact format
        show_defaults: Mark tools that are disabled by default with [+]
        use_color: Whether to colorize status icons and default markers

    Returns:
        Formatted multi-line string
    """
    available = [t for t in tools if t.is_available]
    unavailable = [t for t in tools if not t.is_available]
    available_count = len(available)
    total_count = len(tools)

    # Check if any tools are disabled by default
    has_non_defaults = any(getattr(t, "disabled_by_default", False) for t in tools)

    lines: list[str] = []
    prefix = " " if compact else "  "

    if show_all and unavailable:
        # Group by availability when showing all
        if compact:
            lines.append(f"Tools [{available_count}/{total_count} available]:")
        else:
            lines.append(f"Available tools ({available_count}):")
            lines.append("")

        lines.extend(
            prefix
            + format_tool_summary(
                tool,
                show_status,
                use_color=use_color,
                show_default=show_defaults,
            )
            for tool in sorted(available, key=lambda t: t.name)
        )

        if unavailable:
            lines.append("")
            lines.append(f"Unavailable tools ({len(unavailable)}):")
            lines.append("")
            for tool in sorted(unavailable, key=lambda t: t.name):
                lines.append(
                    prefix
                    + format_tool_summary(
                        tool,
                        show_status,
                        use_color=use_color,
                        show_default=show_defaults,
                    )
                )
                if tool.available_hint and not compact:
                    lines.append(
                        f"{prefix}    → {escape_for_display(tool.available_hint)}"
                    )
    else:
        # Only show available (default)
        if compact:
            lines.append(f"Tools [{available_count} available]:")
        else:
            lines.append(f"Available tools ({available_count}):")
            lines.append("")

        lines.extend(
            prefix
            + format_tool_summary(
                tool,
                show_status,
                use_color=use_color,
                show_default=show_defaults,
            )
            for tool in sorted(available, key=lambda t: t.name)
        )

        # Hint about unavailable tools
        if unavailable and not show_all:
            unavail_names = ", ".join(
                escape_for_display(n) for n in sorted(t.name for t in unavailable)
            )
            lines.append("")
            lines.append(f"Unavailable ({len(unavailable)}): {unavail_names}")
            lines.append("Use --all to see details, or install missing dependencies")

    if not compact:
        lines.append("")
        # Add legend if there are non-default tools
        if show_defaults and has_non_defaults:
            lines.append("[+] = not loaded by default, use '-t +name' to enable")
        lines.append(
            "Run '/tools <name>' or 'gptme-util tools info <name>' for details"
        )

    return "\n".join(lines)


def format_tool_info(
    tool: "ToolSpec",
    include_examples: bool = True,
    include_tokens: bool = True,
    truncate: bool = False,
    max_lines: int = 30,
) -> str:
    """Format detailed tool information.

    Args:
        tool: The tool to format
        include_examples: Include example usage
        include_tokens: Show token estimates
        truncate: Truncate long sections (default False for backward compat)
        max_lines: Max lines per section when truncating

    Returns:
        Formatted multi-line string with full tool details
    """
    lines: list[str] = []

    from ..tools.base import (  # fmt: skip
        _loaded_tool_names,
        render_tool_conditionals,
    )

    # Header
    lines.append(f"# {escape_for_display(tool.name)}")
    lines.append("")
    lines.append(escape_for_display(tool.desc, allow_newlines=True))
    lines.append("")

    # Status line
    status = "✓ available" if tool.is_available else "✗ not available"
    lines.append(f"Status: {status}")
    if not tool.is_available and tool.available_hint:
        lines.append(f"Requires: {escape_for_display(tool.available_hint)}")
    if getattr(tool, "disabled_by_default", False):
        lines.append(
            f"Not loaded by default: start gptme with '-t +{escape_for_display(tool.name)}'"
        )

    # As the model sees them: without the {% if tools: ... %} markers
    instructions = render_tool_conditionals(
        tool.instructions or "", _loaded_tool_names()
    )

    # Token estimates if requested
    if include_tokens:
        from ..message import len_tokens  # fmt: skip

        instr_tokens = len_tokens(instructions, "gpt-4") if instructions else 0
        example_tokens = (
            len_tokens(tool.get_examples(), "gpt-4") if tool.get_examples() else 0
        )
        lines.append(
            f"Tokens: ~{instr_tokens} (instructions) + ~{example_tokens} (examples)"
        )

    lines.append("")

    # Instructions
    if instructions:
        lines.append("## Instructions")
        lines.append("")
        instr_lines = (
            escape_for_display(instructions, allow_newlines=True).strip().split("\n")
        )
        if truncate and len(instr_lines) > max_lines:
            lines.extend(instr_lines[:max_lines])
            lines.append(f"... ({len(instr_lines) - max_lines} more lines, use -v)")
        else:
            lines.extend(instr_lines)
        lines.append("")

    # Examples
    if include_examples and tool.get_examples():
        lines.append("## Examples")
        lines.append("")
        example_lines = (
            escape_for_display(tool.get_examples(), allow_newlines=True)
            .strip()
            .split("\n")
        )
        if truncate and len(example_lines) > max_lines:
            lines.extend(example_lines[:max_lines])
            lines.append(f"... ({len(example_lines) - max_lines} more lines, use -v)")
        else:
            lines.extend(example_lines)

    return "\n".join(lines)


def format_langtags(tools: list["ToolSpec"]) -> str:
    """Format available language tags for code blocks.

    Returns:
        Formatted list of supported language tags
    """
    lines = ["Supported language tags:"]
    for tool in sorted(tools, key=lambda t: t.name):
        if tool.block_types:
            primary = tool.block_types[0]
            aliases = tool.block_types[1:]
            alias_str = f"  (aliases: {', '.join(aliases)})" if aliases else ""
            lines.append(
                f"  - {escape_for_display(primary)}{escape_for_display(alias_str)}"
            )
    return "\n".join(lines)
