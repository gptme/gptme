:audience: user

Tools
=====

gptme's tools enable AI agents to execute code, edit files, browse the web, process images, and interact with your computer.

Overview
--------

Each tool has its own reference page, listed here by category.

📁 File System
~~~~~~~~~~~~~~

- :doc:`tools/read` - Read files in any format
- :doc:`tools/save` - Create and overwrite files
- :doc:`tools/patch` - Apply precise changes to existing files
- :doc:`tools/morph` - Apply fast targeted edits using Morph Fast Apply
- :doc:`tools/hashline-edit` - Snapshot-anchored line-range edits with stale-file detection
- :doc:`tools/patch-many` - Apply patches to multiple files atomically
- :doc:`tools/convert` - Convert files between formats using offline system tools

💻 Code & Development
~~~~~~~~~~~~~~~~~~~~~

- :doc:`tools/python` - Execute Python code interactively with full library access
- :doc:`tools/shell` - Run shell commands and manage system processes
- :doc:`tools/gh` - Interact with GitHub issues, PRs, and repositories
- :doc:`tools/precommit` - Automatically run pre-commit checks after file saves
- :doc:`tools/autocommit` - Automatically prompt for git commits after file modifications

🌐 Web & Research
~~~~~~~~~~~~~~~~~

- :doc:`tools/browser` - Browse websites, take screenshots, and read web content
- :doc:`tools/rag` - Index and search through documentation and codebases
- :doc:`tools/chats` - Search past conversations for context and references

👁️ Visual & Interactive
~~~~~~~~~~~~~~~~~~~~~~~

- :doc:`tools/vision` - Analyze images, diagrams, and visual content
- :doc:`tools/screenshot` - Capture your screen for visual context
- :doc:`tools/computer` - Control desktop applications through visual interface

🤝 User Interaction
~~~~~~~~~~~~~~~~~~~

- :doc:`tools/choice` - Present multiple-choice options to the user
- :doc:`tools/elicit` - Request structured single-field input from the user
- :doc:`tools/form` - Present a multi-field form for structured user input
- :doc:`tools/feedback` - Report a gptme problem to the developers, sent only with the user's approval

⚡ Advanced Workflows
~~~~~~~~~~~~~~~~~~~~~

- :doc:`tools/tmux` - Manage long-running processes in terminal sessions
- :doc:`tools/subagent` - Delegate subtasks to specialized agent instances
- :doc:`tools/jobs` - Control background jobs started by the shell tool with typed calls
- :doc:`tools/complete` - Signal that the autonomous session is finished
- :doc:`tools/restart` - Restart the gptme process after configuration changes
- :doc:`tools/vent` - Emit in-the-moment friction signals to a durable ledger
- :doc:`tools/request-tool-change` - Let the assistant enable or disable a tool for the current session, within the session allowlist (opt-in)
- :doc:`tools/watch` - Arm event sources and get woken when they fire instead of polling (opt-in)
- :doc:`tools/progress` - Let a subagent send intermediate updates to its parent (opt-in)
- :doc:`tools/clarify` - Let a subagent pause and ask its parent for information (opt-in)

🧠 Knowledge & Planning
~~~~~~~~~~~~~~~~~~~~~~~

- :doc:`tools/lessons` - Access contextual lessons and behavioral guidance
- :doc:`tools/todo` - Manage a conversation-scoped working memory task list
- :doc:`tools/memory` - Save persistent memories to the shared cross-runtime store

🔌 Extensions
~~~~~~~~~~~~~

- :doc:`tools/mcp` - Discover and connect Model Context Protocol servers


.. toctree::
   :hidden:

   tools/read
   tools/save
   tools/patch
   tools/morph
   tools/hashline-edit
   tools/patch-many
   tools/convert
   tools/python
   tools/shell
   GitHub (gh) <tools/gh>
   tools/precommit
   tools/autocommit
   tools/browser
   tools/rag
   tools/chats
   tools/vision
   tools/screenshot
   tools/computer
   tools/choice
   tools/elicit
   tools/form
   tools/feedback
   tools/tmux
   tools/subagent
   tools/jobs
   tools/complete
   tools/restart
   tools/vent
   Request Tool Change <tools/request-tool-change>
   tools/watch
   tools/progress
   tools/clarify
   tools/lessons
   tools/todo
   tools/memory
   tools/mcp

Tool Interface Architecture
---------------------------

gptme's default tool interface is **Programmatic Tool Calling (PTC)**: the model
writes executable code in fenced code blocks, and gptme runs it directly. For the
default ``markdown`` and ``xml`` formats, no JSON schemas are sent to the model
and no JSON-structured responses are parsed.

The primary dispatch path is ``"markdown"`` format: a fenced code block whose
language tag identifies any registered tool name (``python``, ``shell``, ``save``,
``patch``, and others), and whose content gptme routes to
``ToolSpec.execute(code, args, kwargs)``. For Python, this means IPython's
``run_cell()``; for Shell, ``subprocess.Popen`` with a stateful bash shell.

gptme also supports a **provider-native tool mode** (``"tool"`` format) for
OpenAI and Anthropic APIs, where ``ToolSpec`` parameters are converted to
JSON-schema definitions and sent to the provider — trading context-rot resilience
for provider-side tool routing compatibility.

**Why default to PTC?** A 2026 benchmark study (arXiv:2608.06370, *"The Bitter Lesson of
Tool Calling"*) found that PTC matches or exceeds JSON-schema tool calling on
11/14 models and — critically — **maintains accuracy under context rot** (long
sessions with accumulated tool history) while JSON-schema accuracy degrades ~2.3%.
Autonomous gptme sessions routinely accumulate 50–200 tool calls; this is exactly
the regime where JSON-schema approaches falter.

See :doc:`design/ptc-tool-interface` for the full architecture documentation and
2026-08-13 audit of dispatch paths in ``gptme/tools/``.

Combinations
------------

The real power emerges when tools work together:

- **Web Research + Code**: :doc:`tools/browser` + :doc:`tools/python` - Browse documentation and implement solutions
- **Visual Development**: :doc:`tools/vision` + :doc:`tools/patch` - Analyze UI mockups and update code accordingly
- **System Automation**: :doc:`tools/shell` + :doc:`tools/python` - Combine system commands with data processing
- **Interactive Debugging**: :doc:`tools/screenshot` + :doc:`tools/computer` - Visual debugging and interface automation
- **Knowledge-Driven Development**: :doc:`tools/rag` + :doc:`tools/chats` - Learn from documentation and past conversations

.. _tool-allowlist:

Tool Selection & Allowlists
----------------------------

By default gptme loads its full built-in toolset. You can restrict which tools
are active for a given run — either to reduce the agent's surface area or to
build read-only / sandboxed profiles.

Basic usage
~~~~~~~~~~~

Pass a comma-separated list of tool names to ``--tools`` (CLI) or set the
``TOOL_ALLOWLIST`` environment variable:

.. code-block:: bash

    # Exact names — only these tools are loaded
    gptme --tools save,patch,shell,ipython "refactor this file"

    # Additive: start from defaults and add more
    gptme --tools +browser,subagent "research this topic"

    # Subtractive: start from defaults and remove specific tools
    # (every name must carry the "-" prefix; bare names cannot be mixed in)
    gptme --tools=-shell,-computer "safer mode"

    # Disable all tools (pure conversation)
    gptme --tools none "just talk to me"

    # Strict audit mode: only the built-in read tool, no writes or execution
    gptme --tools read-only "summarise this repo"

If ``TOOL_ALLOWLIST`` is set, ``--tools +tool`` and ``--tools=-tool`` start from
that list, not from the defaults. With ``TOOL_ALLOWLIST = "read,save"``,
``--tools=-save`` leaves only ``read``. An exact list such as ``--tools shell``
replaces the setting. The resulting list is stored as an exact list, unless
``TOOL_ALLOWLIST`` is relative itself. In that case the two selections are
composed and stored as one relative expression: ``TOOL_ALLOWLIST=-shell`` with
``--tools=+save`` saves ``-shell,+save``. On resume this excludes ``shell`` from
the current defaults and adds ``save``, even without the setting or flag.
``--tools=-complete`` on an exact list keeps ``complete`` out of that run only;
a later non-interactive resume adds it back. Agent
profiles supply their own starting list; their relative selectors, and relative
``GPTME_TOOL_ALLOWLIST`` values, do not compose with ``TOOL_ALLOWLIST``.
Exclusions that cannot be established without loading a configured
pattern, hint, or custom tool file are refused: use exact tool names instead.

When you resume a conversation that has its own tool selection, ``--tools +tool``
and ``--tools=-tool`` change that selection, not ``TOOL_ALLOWLIST``: a conversation
started with ``--tools read,save`` and resumed with ``--tools=-save`` keeps
``read``. A conversation without one starts from ``TOOL_ALLOWLIST`` or the
defaults, as a new one does. If its tools came from an agent profile, the flag
changes the profile's list.

Otherwise, relative selections (``+tool`` / ``-tool``) are stored as that
expression and re-resolved against the current default toolset when the
conversation is resumed — so a tool that later becomes a default is included,
and ``-watch`` keeps excluding watch. Custom tool-file paths in a relative
selector are stored absolute so resume does not depend on the later cwd. An
exact list, ``none``, or a named preset is a frozen boundary. ``/tools load``
replaces a stored selector with the resolved names.

``gptme-server serve --tools`` takes the same syntax. There the result is also the
limit for every conversation: a client can pick from these tools, but not add
others. MCP tools are not among the defaults that ``+name`` and ``-name`` start
from. ``--tools "+./my_tool.py,+github.*"`` allows those of the MCP server
``github``; a new conversation starts with an MCP tool only if you give its full
name.

In ``gptme-server``, ``TOOL_ALLOWLIST`` sets the tools a new conversation starts
with (from the environment or your user config, not a project's), and a client can
still pick others. A value that cannot be parsed, or names an unknown tool, stops
the server at startup with an error, not a fallback to the defaults. If you edit
the value while the server runs, a new conversation takes the tools it names and
leaves out one it does not know.

Glob patterns (``*``, ``?``, ``[...]``) are also supported, matched against tool
names with :func:`fnmatch.fnmatchcase`.

``read-only`` is a named preset, not a hint pattern. It expands to the built-in
``read`` tool only, and cannot be combined with other tool names. This makes it
safe for auditing untrusted workspaces where ``shell``, ``ipython``, ``save``,
``append`` and ``patch`` must stay unavailable. Use ``hint:read-only`` only when
you explicitly want to trust third-party tool annotations, such as MCP server
metadata.

.. _hint-allowlist:

Hint-based patterns
~~~~~~~~~~~~~~~~~~~

Tools can carry **capability hints** — semantic tags that describe what a tool
does. Hint-based allowlist entries let you match entire categories of tools at
once using the ``hint:`` prefix:

.. code-block:: bash

    # Allow only tools annotated as read-only
    gptme --tools "hint:read-only" "summarise this repo"

    # Mix exact names with hint patterns
    gptme --tools "shell,patch,hint:read-only" "analyse and fix"

The following hints are defined:

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Hint
     - Meaning
   * - ``read-only``
     - Tool only reads state; never writes, creates, or deletes.
   * - ``destructive``
     - Tool may modify or delete state. Use with caution in automated runs.
   * - ``idempotent``
     - Tool is safe to call multiple times with the same arguments.
   * - ``closed-world``
     - Tool affects only local state; it does not make network requests or
       reach outside the current environment.

.. note::

    The built-in ``read`` tool carries the ``read-only`` hint. MCP tools can also
    carry the hint through server-supplied annotations (see below), so
    ``hint:read-only`` is broader than the strict ``read-only`` preset.

MCP tool annotations
~~~~~~~~~~~~~~~~~~~~~

When gptme connects to an MCP server, each tool's
`ToolAnnotations <https://modelcontextprotocol.io/specification/latest/schema#toolannotations>`_
are mapped to gptme hints:

.. list-table::
   :widths: 40 30 30
   :header-rows: 1

   * - MCP annotation
     - Value
     - gptme hint
   * - ``readOnlyHint``
     - ``true``
     - ``read-only``
   * - ``destructiveHint``
     - ``true`` (and not read-only)
     - ``destructive``
   * - ``idempotentHint``
     - ``true``
     - ``idempotent``
   * - ``openWorldHint``
     - ``false``
     - ``closed-world``

Example MCP server configuration that exposes a read-only filesystem tool:

.. code-block:: json

    {
      "name": "my-tools",
      "description": "My safe read-only tools",
      "tools": [
        {
          "name": "read_file",
          "description": "Read a file from disk",
          "annotations": {
            "readOnlyHint": true,
            "idempotentHint": true
          }
        }
      ]
    }

Once connected, ``gptme --tools "hint:read-only"`` will include ``read_file``
while excluding any MCP tools without the ``read-only`` annotation.

.. warning::

    The annotation is the server's own claim, and gptme does not check it. A tool
    that calls itself read-only can still write files or run commands. Use
    ``hint:`` patterns only with servers you trust, and name the tools exactly
    otherwise. gptme never skips a confirmation because of an MCP annotation, but
    ``--no-confirm`` skips it for every tool.

Example profiles
~~~~~~~~~~~~~~~~

These are ad-hoc allowlists; for gptme's built-in agent profiles (``explorer``,
``researcher``, ``developer``, ``verifier``), see :doc:`profiles`.

**Research agent** — no built-in shell or file-editing tools, plus the MCP tools
whose server says that they are read-only:

.. code-block:: bash

    gptme --tools "browser,chats,hint:read-only" "research X"

**Minimal coding agent** — file editing only, no shell or browser:

.. code-block:: bash

    gptme --tools "read,save,patch,ipython" "refactor this module"

**Limited MCP integration** — built-in defaults plus only the MCP tools whose
server says that they are read-only:

.. code-block:: bash

    gptme --tools "+hint:read-only" "help me explore this codebase"

**Subagent with restricted tool set** — useful in ``[agent]`` config or when
spawning subagents programmatically:

.. code-block:: toml

    # gptme.toml
    [env]
    TOOL_ALLOWLIST = "shell,patch,save,read,hint:read-only"

Tools that reference other tools
--------------------------------

Tool instructions and examples often describe how tools interact ("fetch the
URL with ``read``", "use ``hashline_edit`` after ``read``"). Such text is only
true when the other tool is loaded, and a model that reads it will happily call
a tool it does not have. Two mechanisms keep this coherent:

**Conditional blocks** in ``instructions``, ``instructions_format`` and
``examples`` are rendered against the loaded toolset when the prompt is built::

    {% if tools: read, browser %}
    Do **not** use vision for images at a URL — fetch with `read` or visit with `browser` instead.
    {% elif tools: read %}
    Do **not** use vision for images at a URL — fetch with `read` first, then pass the local path.
    {% endif %}

A branch is taken when *all* the listed tools are loaded; ``{% elif %}`` and
``{% else %}`` behave as expected; blocks do not nest. A marker on its own
line removes the whole line, so lists stay tidy. Generated documentation
renders every branch as if all tools were loaded.
Keep a heading or lead-in inside the block that needs it: a heading outside
the block is left dangling when no branch is taken.

**Companion tools** are declared with ``requires_tools`` on the ``ToolSpec``.
Enabling ``hashline_edit`` loads ``read`` as well (its edits are anchored to
``read``'s snapshot tags). A startup allowlist must include every required companion; otherwise
initialization fails rather than widening the configured capability boundary.
An explicit ``/tools load`` user action may load the requested tool and its
companions together::

    tool = ToolSpec(
        name="hashline_edit",
        ...,
        disabled_by_default=True,
        requires_tools=["read"],
    )
