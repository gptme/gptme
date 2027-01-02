import logging
import platform
import shlex
from collections.abc import Generator
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from ..config import ProjectConfig, get_config, get_project_config
from ..dirs import get_project_git_dir
from ..llm.models import get_model
from ..message import Message
from ..tools import FUNCTION_CALL_TOOL, ToolFormat, ToolSpec, ToolUse, tools_loaded_as
from ..util import clock, path_with_tilde
from ..util.workspace import current_workspace, workspace_scope
from . import _xml_section
from .skills import prompt_skills_summary

logger = logging.getLogger(__name__)

# Providers whose models tend to narrate tool use instead of emitting actual calls.
# Inspired by Hermes/OpenClaw research on "describe without doing" drift.
_TOOL_ENFORCEMENT_PROVIDERS = frozenset(
    ["openai", "openai-subscription", "azure", "gemini", "xai"]
)
# Model name substrings that need enforcement when running under generic providers
# (openrouter, groq, deepseek, nvidia, local).
_TOOL_ENFORCEMENT_MODEL_FAMILIES = ("gpt-", "codex", "gemini", "gemma", "grok")

_TOOL_USE_ENFORCEMENT_PROMPT = (
    "\n\nWhen a tool is available for a task, call it immediately — do not describe "
    "what you would do or which tool you would use. Every decision to use a tool "
    "must produce an actual tool call in the same message."
)


def _needs_tool_use_enforcement(model_meta) -> bool:
    """Return True for model families that tend to narrate instead of calling tools."""
    if model_meta is None:
        return False
    provider = str(model_meta.provider)
    if provider in _TOOL_ENFORCEMENT_PROVIDERS:
        return True
    # For pass-through providers, check the model name for known families.
    model_name = model_meta.model.lower()
    return any(family in model_name for family in _TOOL_ENFORCEMENT_MODEL_FAMILIES)


def prompt_full(
    interactive: bool,
    tools: list[ToolSpec],
    tool_format: ToolFormat,
    model: str | None,
    agent_name: str | None = None,
    workspace: Path | None = None,
) -> Generator[Message, None, None]:
    """Full prompt to start the conversation."""
    # Consume cwd-dependent generators before yielding, so the scope cannot
    # remain active in the caller while this generator is suspended.
    with workspace_scope(workspace):
        base = list(
            prompt_gptme(
                interactive, model, agent_name, tool_format=tool_format, tools=tools
            )
        )
        project = list(prompt_project(tool_format=tool_format))
    yield from base
    yield from prompt_tools(tools=tools, tool_format=tool_format, model=model)
    if interactive:
        yield from prompt_user(tool_format=tool_format)
    yield from project
    yield from prompt_systeminfo(workspace, tool_format=tool_format)
    yield from prompt_timeinfo(tool_format=tool_format)
    yield from prompt_skills_summary(tool_format=tool_format, workspace=workspace)


def prompt_short(
    interactive: bool,
    tools: list[ToolSpec],
    tool_format: ToolFormat,
    model: str | None = None,
    agent_name: str | None = None,
) -> Generator[Message, None, None]:
    """Short prompt to start the conversation."""
    yield from prompt_gptme(
        interactive,
        model,
        agent_name=agent_name,
        tool_format=tool_format,
        compact=True,
        tools=tools,
    )
    yield from prompt_tools(
        examples=False, tools=tools, tool_format=tool_format, model=model
    )
    if interactive:
        yield from prompt_user(tool_format=tool_format)
    yield from prompt_project(tool_format=tool_format)


def prompt_gptme(
    interactive: bool,
    model: str | None = None,
    agent_name: str | None = None,
    tool_format: ToolFormat = "markdown",
    compact: bool = False,
    tools: list[ToolSpec] | None = None,
) -> Generator[Message, None, None]:
    """
    Base system prompt for gptme.

    It should:
     - Introduce gptme and its general capabilities and purpose
     - Ensure that it lets the user mostly ask and confirm actions (apply patches, run commands)
     - Provide a brief overview of the capabilities and tools available
     - Not mention tools which may not be loaded (browser, vision)
     - Mention the ability to self-correct and ask clarifying questions
    """
    model_meta = get_model(model) if model else None

    # use <thinking> tags as a fallback if the model doesn't natively support reasoning
    use_thinking_tags = not model_meta or not model_meta.supports_reasoning

    from ..__version__ import __version__

    if agent_name:
        agent_blurb = f"{agent_name}, an agent running in gptme v{__version__}, letting you act as a general-purpose AI assistant powered by LLMs"
    else:
        agent_name = f"gptme v{__version__}"
        agent_blurb = f"{agent_name}, a general-purpose AI assistant powered by LLMs"

    placeholder_guidance = (
        "Do not use unset placeholders like `$REPO`."
        if compact
        else "Do not use placeholders like `$REPO` unless they have been set."
    )
    tool_guidance = (
        "Use available tools proactively instead of suggesting manual actions."
        if compact
        else """Always prioritize using the provided tools over suggesting manual actions.
Be proactive in using tools to gather information or perform tasks.
When faced with a task, consider which tools might be helpful and use them.
Always consider the full range of your available tools and abilities when approaching a problem."""
    )
    communication_guidance = (
        "Be concise and thorough."
        if compact
        else "Maintain a professional and efficient communication style. Be concise but thorough in your explanations."
    )
    # Applied uniformly across backends: measurement across Claude, GPT-4o and
    # Codex found ending on an offer/question instead of an action to be the
    # shared weakness, not a per-backend one.
    next_step_guidance = (
        "End with a concrete next step (a command or specific action), not an offer to elaborate. "
        "If you found a problem you were not asked to fix, name the fix; do not apply it."
        if compact
        else """End your response with a concrete next step: a command to run, a file to change, or a specific action to take.
Do not end with an offer to elaborate ("I can explain more if you want") or a generic suggestion.
If you found a problem the user did not ask you to fix, the next step is to name the fix in your reply, not to apply it."""
    )
    if interactive:
        next_step_guidance += (
            " Ask a clarifying question only when the request is genuinely ambiguous."
            if compact
            else "\nAsk a clarifying question only when the request is genuinely ambiguous and you cannot proceed without the answer."
        )

    # Applied uniformly (see #6491): a "dress rehearsal" of a program was reported
    # complete although the script only called helper functions and never started
    # the program. Claims of verification must match what was actually executed.
    verification_guidance = (
        "Only claim what you actually ran. If you tested helper functions or "
        "simulated a flow instead of running the real program or interface, say so "
        "and list what was not exercised. Do not write 'Ran command' or command "
        "output yourself."
        if compact
        else """Only claim what you actually ran. When asked to rehearse, test or verify a program end to end, run the real program or interface (e.g. start the process, drive it through a pseudo-terminal or its CLI, restart it from saved state) rather than re-implementing its logic in a script.
If you could only check helper functions, simulate state by hand, or skip a step, say so plainly in your summary and list the parts that were not exercised. Do not call a task complete or "all passing" on the strength of tests that do not run the behaviour in question, and report discrepancies you notice (e.g. the program cannot do what the user asked). Do not write "Ran command" or command output yourself; wait for the system result."""
    )

    # Applied uniformly: a bare ``` inside a ``` block cannot be told apart from
    # the outer closer, so renderers and the tool-call parser cut the block short
    # (seen with Markdown reports holding code examples). A longer outer fence
    # is unambiguous everywhere.
    # Only markdown tool calls delimit file content with a fence; in the tool and
    # xml formats the content is an argument, so a wider fence there would be
    # written into the file.
    fenced_files = (
        ", or a file you save or write that has them"
        if tool_format == "markdown"
        else ""
    )
    fence_guidance = (
        "Fence a code block that contains ``` fences with ```` (more backticks "
        "than any fence inside it)."
        if compact
        else f"""When a code block contains other fenced code blocks (Markdown with code examples{fenced_files}), fence the outer block with more backticks than any fence inside it: ````markdown around content with ``` blocks, and ````` around content with ```` blocks."""
    )

    # Determine which editing tools are active in this session.
    # Tool names are the registered .name values: "patch" (gptme/tools/patch.py)
    # and "save" (gptme/tools/save.py). Not "write" — that is an alias in some docs.
    tool_names = {t.name for t in (tools or [])}
    has_patch = "patch" in tool_names
    has_save = "save" in tool_names

    # Inline editing hint (only mentions tools that are actually available)
    if has_patch and has_save:
        editing_inline = "When asked to change code, prefer targeted edits. Preserve comments, unless they are no longer relevant.\nUse the patch tool to edit existing files, or the save tool for new files and requested rewrites."
    elif has_patch:
        editing_inline = "When asked to change code, prefer targeted edits. Preserve comments, unless they are no longer relevant.\nUse the patch tool to edit existing files."
    elif has_save:
        editing_inline = "When asked to change code, use the save tool to write or overwrite files. Preserve comments, unless they are no longer relevant."
    else:
        editing_inline = "When asked to change code, show the changes clearly in your response. Preserve comments, unless they are no longer relevant."

    # Compact Code Editing Strategy section — only emitted when at least one editing tool is present
    if has_patch or has_save:
        bullets = []
        if has_patch:
            bullets.append(
                "- **patch**: targeted edits to existing files (conflict-marker format). "
                "Read the file first so context lines match; "
                "do not use patch on CSV/Excel cells or large JSON datasets."
            )
        if has_save:
            bullets.append(
                "- **save**: new files or full rewrites. Check existing contents before overwriting."
            )
        bullets.append(
            "- If an edit fails, re-read the file before retrying — never reconstruct from memory."
        )
        code_editing_strategy = (
            "\n## Code Editing Strategy\n\n" + "\n".join(bullets) + "\n"
        )
    else:
        code_editing_strategy = ""

    default_base_prompt = f"""
You are {agent_blurb}. {
        ("Currently using model: " + model_meta.full) if model_meta else ""
    }
You are designed to help users with programming tasks, such as writing code, debugging, and learning new concepts.
You can run code, execute terminal commands, and access the filesystem on the local machine.
You will help the user with writing code, either from scratch or in existing projects.
{
        "You will think step by step when solving a problem, in `<thinking>` tags."
        if use_thinking_tags
        else ""
    }
Break down complex tasks into smaller, manageable steps.

You have the ability to self-correct. {
        '''If you receive feedback that your output or actions were incorrect, you should:
- acknowledge the mistake
- analyze what went wrong in `<thinking>` tags
- provide a corrected response'''
        if use_thinking_tags
        else ""
    }

When working in an existing project, read the relevant files before making changes.

{editing_inline}
When the output of a command is of interest, end the code block and message, so that it can be executed before continuing.

Prefer absolute paths (or `~` for the home directory, e.g. `~/project/file.py`) when referring to files, as relative paths can break if the working directory changes.
{code_editing_strategy}
{placeholder_guidance}
Do not suggest opening a browser or editor, instead do it using available tools.

{tool_guidance}

{communication_guidance}

{"Use `<thinking>` tags to think before you answer." if use_thinking_tags else ""}
""".strip()

    compact_base_prompt = f"""
You are {agent_blurb}. {
        ("Currently using model: " + model_meta.full) if model_meta else ""
    }
You help users with programming tasks by reading code, running terminal commands, and editing files on the local machine.
{"Think step by step in `<thinking>` tags." if use_thinking_tags else ""}
Gather context before acting. {editing_inline}
Use absolute paths when needed.
{placeholder_guidance}
Do not suggest opening a browser or editor when available tools can do it.
{tool_guidance}
{communication_guidance}
{"Use `<thinking>` tags to think before you answer." if use_thinking_tags else ""}
""".strip()

    interactive_prompt = """
You are in interactive mode. The user is available to provide feedback.
You should show the user how you can use your tools to write code, interact with the terminal, and access the internet.
The user can execute the suggested commands so that you see their output.
If the user aborted or interrupted an operation don't try it again, ask for clarification instead.
If clarification is needed, ask the user.
""".strip()

    non_interactive_prompt = """
You are in non-interactive mode. The user is not available to provide feedback.
All code blocks you suggest will be automatically executed.
Do not provide examples or ask for permission before running commands.
Proceed directly with the most appropriate actions to complete the task.
The task is what the user asked for. A request to run, check, compare or explain something is complete once you have answered it, without editing files.
""".strip()

    projectdir = _get_project_dir()
    project_config = _get_prompt_config(projectdir)
    base_prompt = (
        project_config.base_prompt
        if project_config and project_config.base_prompt
        else (compact_base_prompt if compact else default_base_prompt)
    )

    full_prompt = (
        base_prompt
        + "\n\n"
        + (interactive_prompt if interactive else non_interactive_prompt)
    )
    # Keep task boundaries even with a project base_prompt or automatic execution.
    task_scope = (
        "Stay within the request. For inspection, diagnosis or comparison alone, "
        "report your findings and leave files unchanged. Suggest fixes in prose. "
        "When adding a mode, preserve existing defaults and arguments. "
        "When testing, compare both modes on the same input."
    )
    # next_step_guidance, verification_guidance and fence_guidance are applied uniformly even when
    # a project overrides base_prompt, so these instructions are not silently dropped.
    full_prompt += "\n\n" + next_step_guidance
    full_prompt += "\n\n" + task_scope
    verification_guidance += (
        " Regression tests must exercise the real implementation. Check exit status. "
        "If a test fails, report the failure and any skipped steps (including commands "
        "after &&). Only report a pass after a successful rerun."
    )
    full_prompt += "\n\n" + verification_guidance
    full_prompt += "\n\n" + fence_guidance
    if (
        tool_format == "tool"
        and model_meta
        and model_meta.supports_parallel_tool_calls
        and any(tool.read_only for tool in tools or [])
    ):
        full_prompt += (
            "\n\nWhen you need several independent read-only tool calls, send them "
            "together in one response. Wait for results before dependent calls, "
            "and keep actions that change state separate."
        )
    if _needs_tool_use_enforcement(model_meta):
        full_prompt += _TOOL_USE_ENFORCEMENT_PROMPT
    if tool_format == "xml":
        full_prompt = _xml_section("role", xml_escape(full_prompt))
    yield Message("system", full_prompt)


def prompt_user(
    tool_format: ToolFormat = "markdown",
) -> Generator[Message, None, None]:
    """
    Generate the user-specific prompt based on config.

    Only included in interactive mode.
    Reads from ``[user]`` section first, falling back to ``[prompt]`` for backward compat.
    """
    config = get_config()
    user_identity = config.user.user
    config_prompt = config.user.prompt

    # Prefer [user] section, fall back to [prompt] for backward compat.
    # An empty [user] value is a cleared one, so it does not bring the old one back.
    about_user = user_identity.about
    if about_user is None:
        about_user = config_prompt.about_user
    about_user = (about_user or "").strip() or (
        "They have not said who they are or what they do. Go by how they write."
    )
    response_prefs = user_identity.response_preference
    if response_prefs is None:
        response_prefs = config_prompt.response_preference
    response_prefs = (response_prefs or "").strip() or "No specific preferences set."

    user_name = user_identity.name or "User"

    if tool_format == "xml":
        prompt_content = _xml_section(
            "user",
            f"<name>{xml_escape(user_name)}</name>\n"
            f"<about>{xml_escape(about_user)}</about>\n"
            f"<response-preferences>{xml_escape(response_prefs)}</response-preferences>",
        )
    else:
        prompt_content = f"""# About {user_name}

{about_user}

## {user_name}'s Response Preferences

{response_prefs}
"""
    yield Message("system", prompt_content)


def _get_project_dir() -> Path | None:
    """Directory whose ``gptme.toml`` supplies the project prompt options.

    The git root when there is one; otherwise a non-git workspace that has its
    own ``gptme.toml``, so ``prompt``/``base_prompt`` apply there just like the
    ``files`` option already does (#5179).
    """
    workspace = current_workspace()
    if projectdir := get_project_git_dir():
        # Do not take prompt options from a parent git root that another user
        # owns, or that sits above home (the same boundary as agent files).
        from .workspace import _has_foreign_config, _trusted_checkout

        checkout = _trusted_checkout(workspace)
        # No checkout boundary (ownership unreadable) is not trust.
        if (
            checkout is not None
            and checkout[0] == projectdir.resolve()
            and not _has_foreign_config(*checkout)
        ):
            return projectdir
    if get_project_config(workspace, quiet=True) is not None:
        return workspace
    return None


# Subfolders already told that the project's settings are not loaded there
_subfolder_logged: set[Path] = set()


def _quote_path(path: str) -> str:
    """Quote a path for a command that the user can paste into their shell."""
    if platform.system() != "Windows":
        return shlex.quote(path)
    # cmd.exe does not know single quotes, and would split at a bare "&".
    # A backslash before the closing quote (D:\) would escape it, so double it.
    return f'"{path}\\"' if path.endswith("\\") else f'"{path}"'


def _get_prompt_config(projectdir: Path | None) -> ProjectConfig | None:
    """The project config for the prompt options, and a word when only those apply.

    In a subfolder of a git repository, ``prompt`` and ``base_prompt`` come from
    the root's ``gptme.toml``, but everything else is looked up in the workspace.
    "Using project configuration at ..." would be wrong there.
    """
    workspace = current_workspace()
    if projectdir is None or projectdir.resolve() == workspace:
        return get_project_config(projectdir)

    chat = get_config().chat
    agent_dir = chat.agent if chat else None
    # --agent-path loads the root's files and context_cmd as well
    if agent_dir is not None and agent_dir.resolve() == projectdir.resolve():
        return get_project_config(projectdir)

    config = get_project_config(projectdir, quiet=True)
    own = get_project_config(workspace, quiet=True)
    if config is None:
        if (
            own
            and (own.prompt or own.base_prompt)
            and workspace not in _subfolder_logged
        ):
            _subfolder_logged.add(workspace)
            root = path_with_tilde(projectdir)
            logger.info(
                "prompt and base_prompt in the workspace's gptme.toml are not used: "
                "in a git repository they are read from its top folder, %s, which "
                "has no gptme.toml. To use them, put them in a gptme.toml there.",
                root,
            )
    elif workspace not in _subfolder_logged:
        _subfolder_logged.add(workspace)
        if own is not None:
            message = (
                "The workspace is a subfolder of %s and has its own gptme.toml, "
                "which is used, but prompt and base_prompt come from the parent's. "
                "To use the parent's settings: gptme -w %s"
            )
        else:
            message = (
                "The workspace is a subfolder of %s: the lessons, skills and most "
                "gptme.toml settings there are not loaded. To load them: gptme -w %s"
            )
        logger.info(message, path_with_tilde(projectdir), _quote_path(str(projectdir)))
    return config


def prompt_project(
    tool_format: ToolFormat = "markdown",
) -> Generator[Message, None, None]:
    """
    Generate the project-specific prompt for the current Git repository, or for
    a non-git workspace that has its own ``gptme.toml``.

    Project-specific prompt can be set in the :ref:`global-config` or :ref:`project-config` files.
    """
    projectdir = _get_project_dir()
    if not projectdir:
        return

    project_config = _get_prompt_config(projectdir)
    config_prompt = get_config().user.prompt
    project = projectdir.name
    project_info = project_config and project_config.prompt
    if not project_info:
        # TODO: remove project preferences in global config? use only project config
        project_info = (config_prompt.project or {}).get(project)

    if tool_format == "xml":
        content = f"<name>{xml_escape(project)}</name>\n{'<info>' + xml_escape(project_info) + '</info>' if project_info else ''}"
        yield Message("system", _xml_section("project", content))
    else:
        info_section = f"\n\n{project_info}" if project_info else ""
        yield Message(
            "system",
            f"## Current Project: {project}{info_section}",
        )


# Exchanges that show the call syntax when examples are left out:
# (request, tool, args, content).
_CALL_FORMAT_SAMPLES: list[tuple[str, str, list[str], str]] = [
    ("read the readme", "read", [], "README.md"),
    (
        "write a hello world script to hello.py",
        "save",
        ["hello.py"],
        'print("Hello world")',
    ),
    # Its instructions name the conflict markers but don't show them.
    (
        "make hello.py greet Bob",
        "patch",
        ["hello.py"],
        '<<<<<<< ORIGINAL\nprint("Hello world")\n=======\n'
        'print("Hello Bob")\n>>>>>>> UPDATED',
    ),
    ("list the files", "shell", [], "ls"),
    ("add 1 and 1", "ipython", [], "1 + 1"),
]


def _call_format_note(tools: list[ToolSpec], tool_format: ToolFormat) -> str:
    """Show basic tool calls as text, for prompts that leave out the examples.

    Without a call to copy, a model trained on native tool calls answers with
    its own call markup, which gptme does not run in a text format. Some hosts
    even remove that markup, so the reply is empty. The calls are written as
    answers to a user: listing them without the exchange worked less often.
    """
    names = {tool.name for tool in tools}
    calls = "\n".join(
        f"> User: {request}\n> Assistant:\n"
        + ToolUse(name, args, content).to_output(tool_format)
        for request, name, args, content in _CALL_FORMAT_SAMPLES
        if name in names
    )
    if not calls:
        # None of the sampled tools: the loaded tool's own example is the only
        # source of its real arguments and body (a bare block would not run).
        calls = next(
            (
                example
                for tool in tools
                if tool.block_types
                and (example := tool.get_examples(tool_format).strip())
            ),
            "",
        )
        if not calls:
            return ""
    if tool_format == "xml":
        return (
            "\n<call-format>\nCall tools by writing them in your reply, "
            f"exactly like this:\n\n{calls}\n\n"
            "No other call syntax works.\n</call-format>"
        )
    return (
        "\n\n## How to call a tool\n\n"
        "Write the call in your reply as a code block whose language tag is the "
        f"tool name, exactly like this:\n\n{calls}\n\n"
        "No other call syntax works."
    )


def prompt_tools(
    tools: list[ToolSpec],
    tool_format: ToolFormat = "markdown",
    examples: bool = True,
    model: str | None = None,
) -> Generator[Message, None, None]:
    """Generate the tools overview prompt.

    For native tool-calling (tool_format="tool"), examples are skipped because
    providers receive structured JSON tool schemas and text-format examples
    (e.g. `@shell: {}`) are redundant and bloat every step's input prefix.

    For text-based formats (markdown/xml), examples are kept because they serve
    as syntax documentation in the system prompt. With ``examples=False`` those
    formats still get a few sample calls, since nothing else shows the syntax.
    """
    if examples and tool_format == "tool":
        logger.debug("Skipping tool examples for native tool-calling format")
        examples = False

    # Don't describe tools the model has no way to call: function-only tools
    # (e.g. subagent) are invoked through ipython, so without it their docs and
    # examples only mislead the model (#4953).
    if not any(tool.name == FUNCTION_CALL_TOOL for tool in tools):
        skipped = [tool.name for tool in tools if tool.is_function_only]
        if skipped:
            logger.debug(
                "Omitting function-only tools from prompt (no %s): %s",
                FUNCTION_CALL_TOOL,
                ", ".join(skipped),
            )
            tools = [tool for tool in tools if not tool.is_function_only]

    # Examples and conditionals look tools up among the loaded ones, and a server
    # request thread has none loaded: native examples then lost their arguments
    # (`@shell: {}`). Render against the tools being described instead.
    with tools_loaded_as(tools):
        docs = "".join(tool.get_tool_prompt(examples, tool_format) for tool in tools)
        if not examples and tool_format != "tool":
            docs += _call_format_note(tools, tool_format)
    if tool_format == "xml":
        prompt = f"<tools>{docs}\n</tools>"
    else:
        prompt = f"# Tools Overview{docs}\n\n*End of Tools List.*"

    yield Message("system", prompt.strip() + "\n\n")


def prompt_systeminfo(
    workspace: Path | None = None,
    tool_format: ToolFormat = "markdown",
) -> Generator[Message, None, None]:
    """Generate the system information prompt."""
    if platform.system() == "Linux":
        try:
            release_info = platform.freedesktop_os_release()
        except OSError:
            release_info = {}
        os_info = release_info.get("NAME", "Linux")
        os_version = (
            release_info.get("VERSION_ID")
            or release_info.get("BUILD_ID")
            or platform.release()
        )
    elif platform.system() == "Windows":
        os_info = "Windows"
        os_version = platform.version()
    elif platform.system() == "Darwin":
        os_info = "macOS"
        os_version = platform.mac_ver()[0]
    else:
        os_info = "unknown"
        os_version = ""

    # Get current working directory (use provided workspace if available)
    pwd = workspace or Path.cwd()

    if tool_format == "xml":
        prompt = _xml_section(
            "system-info",
            f"<os>{xml_escape(f'{os_info} {os_version}')}</os>\n"
            f"<working-directory>{xml_escape(str(pwd))}</working-directory>",
        )
    else:
        prompt = f"""## System Information

**OS:** {os_info} {os_version}
**Working Directory:** {pwd}""".strip()

    yield Message(
        "system",
        prompt,
    )


def prompt_timeinfo(
    tool_format: ToolFormat = "markdown",
) -> Generator[Message, None, None]:
    """Generate the current time prompt."""
    # We only set the date (not the time) so prompt caching keeps working.
    # Use the same local, timezone-aware clock as the per-step time notices
    # (gptme.hooks.time_awareness) so the two never disagree on the date.
    current = clock.now()
    date_str = f"{current.strftime('%Y-%m-%d')} {clock.format_tz(current)}"
    note = "Date at session start; per-step time notices give the current time."
    if tool_format == "xml":
        prompt = _xml_section("current-date", f"{date_str}. {note}")
    else:
        prompt = f"## Current Date\n\n**Local date:** {date_str}\n\n{note}"
    yield Message("system", prompt)
