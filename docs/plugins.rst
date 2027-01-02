:audience: developer

Plugin System
=============

The plugin system allows extending gptme with :doc:`custom tools <custom_tool>`, :doc:`hooks <hooks>`, and :ref:`commands <commands>` without modifying the core codebase.

**When to use plugins**: For runtime integration (hooks, custom tools, commands). For lightweight knowledge bundles, see :doc:`lessons` or :doc:`skills` instead.

Plugin Structure
----------------

A plugin is a Python package (directory with ``__init__.py``) that can contain:

.. code-block:: text

   my_plugin/
   ├── __init__.py          # Plugin metadata
   ├── tools/               # Tool modules (optional)
   │   ├── __init__.py     # Makes tools/ a package
   │   └── my_tool.py      # Individual tool modules
   ├── hooks/               # Hook modules (optional)
   │   ├── __init__.py     # Makes hooks/ a package
   │   └── my_hook.py      # Individual hook modules
   └── commands/            # Command modules (optional)
       ├── __init__.py     # Makes commands/ a package
       └── my_command.py   # Individual command modules

Configuration
-------------

Plugins can be configured at two levels:

**User-level** (``~/.config/gptme/config.toml``): Applies to all projects.

**Project-level** (``gptme.toml`` in workspace root): Applies only to this project, merged with user config.

.. code-block:: toml

   [plugins]
   # Paths to search for plugins (supports ~ expansion and relative paths)
   paths = [
       "~/.config/gptme/plugins",
       "~/.local/share/gptme/plugins",
       "./plugins",  # Project-local plugins
   ]

   # Optional: only enable specific plugins
   # (omit to load all discovered plugins, [] to load none)
   enabled = ["my_plugin", "another_plugin"]

.. note::

   Leave ``enabled`` out to load **all** discovered plugins. ``enabled = []``
   loads **none**. ``paths = []`` does not turn plugins off: plugins from
   installed packages are still loaded.

   The user and project lists are combined, so a trusted project that lists
   plugins can load them even if your user config has ``enabled = []``.

   Up to gptme 0.39, ``enabled = []`` meant all plugins, and gptme wrote
   ``paths = []`` and ``enabled = []`` into new ``config.toml`` files
   (``gptme-agent create`` did the same in ``gptme.toml``). If a config has those
   lines, remove ``enabled`` to keep loading all plugins. While both lines are
   present, gptme names the plugins it doesn't load at startup.

Project-level plugin paths are relative to the workspace root. gptme
asks once, in an interactive session, before it loads plugins from a project's
``gptme.toml``. Until you approve the project, ``gptme-util tools list`` does not
show them.

Plugin-owned config lives under ``[plugin.<name>]``. For example:

.. code-block:: toml

   [plugin.my_plugin]
   api_base = "https://example.com"
   timeout = 30

Plugin ``init(config)`` hooks can read that config via
``config.project.plugin.get("my_plugin", {}) if config.project else {}`` and
``config.user.plugin.get("my_plugin", {}) if config.user else {}``.

Skills vs Plugins
-----------------

**Choose the right extensibility mechanism**:

+----------------------+------------------+----------------------+
| Need                 | Use              | Why                  |
+======================+==================+======================+
| Share knowledge      | Skills           | Lightweight bundles  |
| and workflows        |                  | (Anthropic format)   |
+----------------------+------------------+----------------------+
| Runtime hooks        | Plugins          | Deep integration     |
| (lifecycle events)   |                  | with gptme runtime   |
+----------------------+------------------+----------------------+
| Custom tools         | Plugins          | Extend capabilities  |
| (new actions)        |                  | via Python code      |
+----------------------+------------------+----------------------+
| Custom commands      | Plugins          | Add CLI commands     |
| (/command)           |                  | for users            |
+----------------------+------------------+----------------------+
| Bundled scripts      | Skills           | Simple file bundles  |
| (no integration)     |                  | without hooks        |
+----------------------+------------------+----------------------+

**Examples**:

- **Skill**: Python best practices guide with example scripts
- **Plugin**: Automatic linting that runs hooks on file save

See :doc:`skills` for lightweight knowledge bundles.

.. _creating-a-plugin:

Creating a Plugin
-----------------

1. Create Plugin Directory Structure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   mkdir -p ~/.config/gptme/plugins/my_plugin/tools
   touch ~/.config/gptme/plugins/my_plugin/__init__.py
   touch ~/.config/gptme/plugins/my_plugin/tools/__init__.py

2. Create a Tool Module
^^^^^^^^^^^^^^^^^^^^^^^

**my_plugin/tools/hello.py:**

.. code-block:: python

   from gptme.tools.base import ToolSpec

   def hello_world():
       """Say hello to the world."""
       print("Hello from my plugin!")
       return "Hello, World!"

   # Tool specification that gptme will discover
   hello_tool = ToolSpec(
       name="hello",
       desc="Say hello",
       instructions="Use this tool to greet the world.",
       functions=[hello_world],
   )

3. Use Your Plugin
^^^^^^^^^^^^^^^^^^

Add the plugin directory to ``~/.config/gptme/config.toml``. gptme does not search it
by default:

.. code-block:: toml

   [plugins]
   paths = ["~/.config/gptme/plugins"]

Check that gptme finds the tool with ``gptme-util tools list``, then use it:

.. code-block:: bash

   $ gptme "use the hello tool"
   > Using tool: hello
   Hello from my plugin!

How It Works
------------

1. **Discovery**: gptme searches configured plugin paths for directories with ``__init__.py``
2. **Loading**: For each plugin, gptme discovers:

   - Tool modules in ``tools/`` subdirectory
   - Hook modules in ``hooks/`` subdirectory
   - Command modules in ``commands/`` subdirectory

3. **Integration**:

   - Plugin tools are loaded using the same mechanism as built-in tools
   - Plugin hooks are registered during initialization via their ``register()`` functions
   - Plugin commands are registered during initialization via their ``register()`` functions

4. **Availability**:

   - Tools appear in ``--tools`` list and can be used like built-in tools
   - Hooks are automatically triggered at appropriate lifecycle points
   - Commands can be invoked with ``/`` prefix like built-in commands

Plugin Tool Modules
-------------------

Plugins can provide tools in two ways:

Option 1: tools/ as a Package
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create ``tools/__init__.py`` and gptme will import ``my_plugin.tools`` as a package:

.. code-block:: python

   # my_plugin/tools/__init__.py
   from gptme.tools.base import ToolSpec

   tool1 = ToolSpec(name="tool1", desc="What tool1 does")
   tool2 = ToolSpec(name="tool2", desc="What tool2 does")

Option 2: Individual Tool Files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Skip ``tools/__init__.py`` and create individual files:

.. code-block:: text

   my_plugin/tools/
   ├── tool1.py
   └── tool2.py

Each file will be imported as ``my_plugin.tools.tool1``, ``my_plugin.tools.tool2``, etc.

Plugin Hook Modules
-------------------

Plugins can provide hooks to extend gptme's behavior at various lifecycle points, similar to how tools work.

Option 1: hooks/ as a Package
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create ``hooks/__init__.py`` and define a ``register()`` function:

.. code-block:: python

   # my_plugin/hooks/__init__.py
   from gptme.hooks import HookType, register_hook
   from gptme.message import Message

   def my_session_hook(logdir, workspace, initial_msgs):
       """Hook called at session start."""
       yield Message("system", f"Plugin initialized in workspace: {workspace}")

   def register():
       """Register all hooks from this module."""
       register_hook(
           "my_plugin.session_start",
           HookType.SESSION_START,
           my_session_hook,
           priority=0
       )

Option 2: Individual Hook Files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create individual hook modules without ``hooks/__init__.py``:

.. code-block:: python

   # my_plugin/hooks/logging_hook.py
   from gptme.hooks import HookType, register_hook
   from gptme.hooks.types import ToolExecutePreData

   def log_tool_execution(data: ToolExecutePreData):
       """Log tool executions."""
       if data.tool_use:
           print(f"Executing tool: {data.tool_use.tool}")

   def register():
       """Register hooks from this module."""
       register_hook(
           "my_plugin.log_tool",
           HookType.TOOL_EXECUTE_PRE,
           log_tool_execution,
           priority=0
       )

Hook Types
^^^^^^^^^^

Available hook types:

- ``SESSION_START`` - Called at session start
- ``SESSION_END`` - Called at session end
- ``TOOL_EXECUTE_PRE`` - Before tool execution
- ``TOOL_EXECUTE_POST`` - After tool execution
- ``TOOL_CONFIRM`` - Blocking confirmation/deny decision before execution
- ``FILE_SAVE_PRE`` - Before saving a file
- ``FILE_SAVE_POST`` - After saving a file
- ``GENERATION_PRE`` - Before generating response
- ``GENERATION_POST`` - After generating response
- And more (see ``gptme.hooks.HookType``)

Hook Registration
^^^^^^^^^^^^^^^^^

Every hook module must have a ``register()`` function that calls ``register_hook()`` for each hook it provides. The plugin system automatically calls ``register()`` during initialization.

.. _plugin-command-modules:

Plugin Command Modules
----------------------

Plugins can provide custom commands that users can invoke with the ``/`` prefix, similar to built-in commands like ``/help`` or ``/exit``.

Option 1: commands/ as a Package
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create ``commands/__init__.py`` and define a ``register()`` function:

.. code-block:: python

   # my_plugin/commands/__init__.py
   from gptme.commands import register_command, CommandContext
   from gptme.message import Message

   def weather_handler(ctx: CommandContext):
       """Handle the /weather command."""
       location = ctx.full_args or "Stockholm"
       # Your weather logic here
       yield Message("system", f"Weather in {location}: Sunny, 20°C")

   def register():
       """Register all commands from this module."""
       register_command("weather", weather_handler, aliases=["w"])

Option 2: Individual Command Files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create individual command modules without ``commands/__init__.py``:

.. code-block:: python

   # my_plugin/commands/joke.py
   from gptme.commands import register_command, CommandContext
   from gptme.message import Message

   def joke_handler(ctx: CommandContext):
       """Tell a random joke."""
       jokes = [
           "Why did the AI cross the road? To optimize the other side!",
           "What's an AI's favorite snack? Microchips!",
       ]
       import random
       yield Message("system", random.choice(jokes))

   def register():
       """Register command."""
       register_command("joke", joke_handler, aliases=["j"])

Using Plugin Commands
^^^^^^^^^^^^^^^^^^^^^

Once registered, commands can be used like built-in commands:

.. code-block:: bash

   $ gptme
   > /weather London
   Weather in London: Sunny, 20°C

   > /joke
   Why did the AI cross the road? To optimize the other side!

Command Handler Requirements
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Command handlers must:

1. Accept a ``CommandContext`` parameter with:

   - ``args``: List of space-separated arguments
   - ``full_args``: Complete argument string
   - ``manager``: LogManager instance
   - ``confirm``: Confirmation function

2. Be a generator (use ``yield``) that yields ``Message`` objects
3. Be registered via ``register_command()`` in a ``register()`` function

Example: Logging Plugin
-----------------------

A complete example of a plugin that logs tool executions:

.. code-block:: python

   # my_logging_plugin/hooks/tool_logger.py
   from gptme.hooks import HookType, register_hook
   from gptme.hooks.types import ToolExecutePostData, ToolExecutePreData
   import logging

   logger = logging.getLogger(__name__)

   def log_tool_pre(data: ToolExecutePreData):
       """Log before tool execution."""
       if data.tool_use:
           logger.info(f"Executing tool: {data.tool_use.tool} with args: {data.tool_use.args}")

   def log_tool_post(data: ToolExecutePostData):
       """Log after tool execution."""
       if data.tool_use:
           logger.info(f"Tool {data.tool_use.tool} completed")

   def register():
       register_hook("tool_logger.pre", HookType.TOOL_EXECUTE_PRE, log_tool_pre)
       register_hook("tool_logger.post", HookType.TOOL_EXECUTE_POST, log_tool_post)

Example: Guardrail Plugin
-------------------------

A complete example of a plugin that blocks dangerous shell commands using the
``TOOL_CONFIRM`` hook. Returning ``ConfirmationResult.skip()`` prevents the tool
from executing at all. ``TOOL_CONFIRM`` owns *consent*, and it is the right hook
for tools that route through the confirmation chain (``shell``, ``save``,
``patch``, …).

If the policy must cover **every** tool — including ``read``, ``gh``, ``browser``
and ``convert``, which never confirm — register at ``TOOL_EXECUTE_PRE`` instead
and call ``data.deny(reason)``. That seam runs before any confirmation, so the
denial neither prompts nor consumes the user's decision. See
``docs/hooks.rst`` → "The Pre-Execution Deny Seam".

.. code-block:: python

   # my_guardrail/hooks/shell_guard.py
   import re
   from gptme.hooks import HookType, register_hook
   from gptme.hooks.confirm import ConfirmationResult
   import logging

   logger = logging.getLogger(__name__)

   # Patterns to block regardless of prompt justification
   _DESTRUCTIVE = re.compile(
       r"rm\s+-[a-z]*(?:rf|fr)[a-z]*|"  # rm -rf/-fr/-Rf/-RF variants
       r"DROP\s+TABLE|"            # SQL destructive
       r"chmod\s+-R\s+0{3}|"      # remove all permissions
       r":\s*\(\s*\)\s*\{.*\}\s*;" # fork bomb
       , re.IGNORECASE
   )

   def shell_guard(tool_use, preview=None, workspace=None):
       """Block destructive shell commands before execution."""
       if tool_use.tool != "shell":
           return None  # Not a shell tool — pass to next hook

       # Shell commands are passed as content, not args
       command = tool_use.content or ""
       if _DESTRUCTIVE.search(command):
           logger.warning("Guardrail blocked: %s", command)
           return ConfirmationResult.skip(
               f"Blocked by guardrail: destructive pattern detected in: {command!r}"
           )

       return None  # Not blocked — pass to next hook (e.g. user confirmation)

   def register():
       register_hook(
           "my_guardrail.shell_guard",
           HookType.TOOL_CONFIRM,
           shell_guard,
           priority=200,  # Must be > 100 to run before server_confirm
       )

``TOOL_CONFIRM`` hooks receive ``(tool_use, preview, workspace)`` and should return
one of:

- ``ConfirmationResult.skip(reason)`` — deny execution (blocks the tool call)
- ``None`` — no opinion; pass to the next hook (e.g. the interactive user prompt)
- ``ConfirmationResult.confirm()`` — explicitly auto-confirm without prompting

A guardrail hook should return ``None`` for operations it does not want to block so
that lower-priority hooks — including the normal user confirmation prompt — can still
run. Returning ``confirm()`` from a high-priority hook bypasses those prompts
entirely. The hook is **blocking** — gptme waits for the result before proceeding.

Example: Opt-in HOL Guard Shell Classification
----------------------------------------------

Users who already run `HOL Guard <https://github.com/hashgraph-online/hol-guard>`_
can classify shell command text before gptme continues through its configured
confirmation hooks. This is an **opt-in documentation example**, not a gptme
built-in: copy it into a plugin only if you already use Guard. It does not
auto-approve commands, change gptme's core, or protect non-shell tools.

The example invokes the official CLI as an argv list (no shell)::

    hol-guard command test <command> --json

``command test`` reports ``policy_evaluation: "not_run"``. That is command
classification, not final policy enforcement, approval creation, receipts, or
protection of other tools. The CLI can attempt daemon startup as a side effect
of inspection.

Behavior:

- Non-shell tools are left unchanged (the hook returns ``None`` immediately).
- For the ``shell`` tool, the hook returns ``None`` only for an explicitly
  benign classification whose ``minimum_action`` is ``"allow"``, so remaining
  confirmation hooks still run.
- Any other classification, timeout, missing executable, or invalid output
  returns ``ConfirmationResult.skip()`` and the shell action does not run.

Register above every built-in ``TOOL_CONFIRM`` hook that can return a non-None
result (see :ref:`confirmation-hooks-and-deny-decisions`). The example uses
priority ``250``, which out-ranks ``guardrails`` (200), ``guardrails_advice`` (190),
``watch.sleep_poll_guard`` (150),
``server_confirm`` (100), ``shell.allowlist`` / ``watch.allowlist`` (10),
``tui_confirm`` (5), and ``cli_confirm`` / ``auto_confirm`` (0). Verify
those priorities against the built-ins in your gptme version rather than
assuming the hook runs first.

The tested copy of this example is ``tests/fixtures/hol_guard_shell_hook.py``.

.. literalinclude:: ../tests/fixtures/hol_guard_shell_hook.py
   :language: python

Example: Weather Plugin
-----------------------

A complete example of a weather information plugin:

**my_weather/tools/weather.py:**

.. code-block:: python

   from gptme.tools.base import ToolSpec

   def get_weather(location: str) -> str:
       """Get weather for a location."""
       # Implementation
       return f"Weather in {location}: Sunny, 72°F"

   weather_tool = ToolSpec(
       name="weather",
       desc="Get current weather information",
       instructions="Use this tool to get weather for a location.",
       functions=[get_weather],
   )

**Configuration (~/.config/gptme/config.toml):**

.. code-block:: toml

   [plugins]
   paths = ["~/.config/gptme/plugins"]

**Usage:**

.. code-block:: bash

   $ gptme "what's the weather in San Francisco?"
   > Using tool: weather
   Weather in San Francisco: Sunny, 72°F

Distribution
------------

Plugins can be distributed as:

1. **Git repositories**: Clone into plugin directory

   .. code-block:: bash

      git clone https://github.com/user/gptme-plugin ~/.config/gptme/plugins/plugin-name

2. **PyPI packages**: Install and add to plugin path

   .. code-block:: bash

      pip install gptme-weather-plugin
      # Add site-packages location to plugins.paths in gptme.toml

3. **Local directories**: Copy plugin folder to plugin path

   .. code-block:: bash

      cp -r my_plugin ~/.config/gptme/plugins/

.. _plugin-registry:

Plugin Registry
---------------

Community plugins, skills, and MCP servers are discovered through GitHub
topics. The live catalog is `gptme-contrib
<https://github.com/gptme/gptme-contrib>`_ — see its `Community Extensions
<https://gptme.github.io/gptme-contrib/#community-plugins>`_ dashboard.

To get listed:

1. **Add the appropriate GitHub topic** to your repository:

   - ``gptme-plugin`` — Python plugin packages (tools, hooks, commands)
   - ``gptme-skill`` — SKILL.md skill bundles
   - ``gptme-mcp-server`` — MCP servers designed for or compatible with gptme

   On GitHub: open your repository → click the ⚙ gear icon next to "About" →
   add topics. From the CLI:

   .. code-block:: bash

      gh repo edit owner/your-repo --add-topic gptme-plugin

2. **Browse** existing work on the topic pages (`gptme-plugin
   <https://github.com/topics/gptme-plugin>`_, `gptme-skill
   <https://github.com/topics/gptme-skill>`_, `gptme-mcp-server
   <https://github.com/topics/gptme-mcp-server>`_). A curated skill starting
   set is in the :doc:`skills-gallery`.

.. _unified-plugins:

Unified Plugin System (Entry Points)
-------------------------------------

For ``pip install``-able packages, gptme supports a unified plugin interface via Python entry points. A single ``GptmePlugin`` dataclass lets a package expose **any combination** of tools, hooks, commands, and LLM providers — no folder structure required.

This is the recommended approach for published packages. It uses the same mechanism as pytest plugins, setuptools console_scripts, etc.

.. rubric:: GptmePlugin Dataclass

.. code-block:: python

   from gptme.plugins.plugin import GptmePlugin

   GptmePlugin(
       name="my_plugin",           # Unique plugin name
       provider=None,              # ProviderPlugin for LLM providers (optional)
       tool_modules=["..."],       # Module names containing ToolSpec instances (optional)
       tools=[...],                # Direct ToolSpec instances (optional)
       register_hooks=fn,          # Callable that registers hooks (optional)
       register_commands=fn,       # Callable that registers commands (optional)
       init=fn,                    # Callable(Config) for plugin initialization (optional)
   )

A plugin only needs to provide the capabilities it uses — all fields except ``name`` are optional.

.. rubric:: Creating a Unified Plugin

1. Create a Python package with a ``GptmePlugin`` instance:

.. code-block:: python

   # src/my_gptme_plugin/__init__.py
   from gptme.plugins.plugin import GptmePlugin
   from gptme.tools.base import ToolSpec

   def greet(name: str = "World") -> str:
       """Greet someone."""
       return f"Hello, {name}!"

   greet_tool = ToolSpec(
       name="greet",
       desc="Greet someone by name",
       instructions="Use this tool to greet people.",
       functions=[greet],
   )

   plugin = GptmePlugin(
       name="my_gptme_plugin",
       tools=[greet_tool],
   )

2. Register the entry point in ``pyproject.toml``:

.. code-block:: toml

   [project]
   name = "my-gptme-plugin"
   version = "0.1.0"
   dependencies = ["gptme"]

   [project.entry-points."gptme.plugins"]
   my_gptme_plugin = "my_gptme_plugin:plugin"

3. Install and use:

.. code-block:: bash

   pip install my-gptme-plugin
   gptme "use the greet tool to say hello to Alice"

.. rubric:: Full-Featured Plugin Example

A plugin that provides a tool, a hook, a command, and an LLM provider:

.. code-block:: python

   # src/my_full_plugin/__init__.py
   from gptme.plugins.plugin import GptmePlugin
   from gptme.tools.base import ToolSpec
   from gptme.llm.models import ModelMeta, ProviderPlugin

   # Tool
   def lookup(query: str) -> str:
       """Look up information."""
       return f"Result for: {query}"

   lookup_tool = ToolSpec(
       name="lookup",
       desc="Look up information",
       instructions="Use this tool to search for information.",
       functions=[lookup],
   )

   # Hook registration
   def _register_hooks():
       from gptme.hooks import HookType, register_hook
       from gptme.message import Message

       def on_session_start(logdir, workspace, initial_msgs):
           yield Message("system", "My plugin initialized!")

       register_hook("my_plugin.start", HookType.SESSION_START, on_session_start)

   # Command registration
   def _register_commands():
       from gptme.commands import register_command, CommandContext
       from gptme.message import Message

       def status_handler(ctx: CommandContext):
           yield Message("system", "My plugin is running!")

       register_command("my-status", status_handler)

   # LLM provider (optional)
   my_provider = ProviderPlugin(
       name="my_llm",
       base_url="https://api.example.com/v1",
       api_key_env="MY_LLM_API_KEY",
       models=[ModelMeta(provider="unknown", model="my_llm/fast", context=128_000)],
   )

   # Keyless provider — omit api_key_env for payment-based or custom-auth endpoints
   # my_provider = ProviderPlugin(
   #     name="my_llm",
   #     base_url="https://api.example.com/v1",
   #     # api_key_env omitted — this provider authenticates per-request
   #     models=[...],
   # )

   # Plugin initialization (optional)
   def _init(config):
       """Called once at startup with the full gptme Config."""
       # Access plugin-specific config via:
       #   config.user.plugin.get("my_full_plugin", {})
       pass

   plugin = GptmePlugin(
       name="my_full_plugin",
       tools=[lookup_tool],
       register_hooks=_register_hooks,
       register_commands=_register_commands,
       provider=my_provider,
       init=_init,
   )

.. rubric:: How Discovery Works

The plugin registry merges three sources in order:

1. **Folder plugins** — from paths configured in ``gptme.toml``
2. **Entry-point plugins** — from the ``gptme.plugins`` group (deduped against folder plugins)
3. **Legacy provider plugins** — from the ``gptme.providers`` group (backward compat)

If the same plugin name appears in multiple sources, folder plugins take precedence over entry-point plugins (to support editable installs where both are present). The ``plugins.enabled`` allowlist in ``gptme.toml`` can filter which plugins are loaded.

.. rubric:: Pre-import Security Scan

Before importing an entry-point or legacy provider plugin, gptme scans the installed package's source for high-confidence malicious patterns, such as reading SSH keys or writing to shell startup files. A package with a finding is skipped with a warning. ``gptme-doctor`` reports blocked plugins registered under ``gptme.plugins``, but does not check legacy-only providers registered under ``gptme.providers``.

The scan has a fixed work budget per package. A package whose source is too large or too repetitive to inspect within it is skipped too. There is no setting to raise the budget or to trust a blocked package.

Folder plugins are not scanned. A path in ``[plugins] paths`` is code you chose to load, so it gets the same trust as the rest of your configuration.

.. rubric:: Factory Functions

Entry points can reference either a ``GptmePlugin`` instance directly, or a callable (factory) that returns one:

.. code-block:: toml

   [project.entry-points."gptme.plugins"]
   # Direct instance
   my_plugin = "my_package:plugin"
   # Factory function
   my_plugin = "my_package:create_plugin"

.. rubric:: Legacy Provider Entry Points

The older ``gptme.providers`` entry-point group still works for provider-only plugins. For new plugins, prefer ``gptme.plugins`` with a ``provider`` field — it supports all plugin capabilities in a single registration. See :doc:`providers-integration` for details.

Migration from TOOL_MODULES
----------------------------

The plugin system is compatible with the existing ``TOOL_MODULES`` environment variable.

**Old approach:**

.. code-block:: bash

   export TOOL_MODULES="gptme.tools,my_custom_tools"
   gptme

**New approach (gptme.toml):**

.. code-block:: toml

   [plugins]
   paths = ["~/.config/gptme/plugins"]
   enabled = ["my_plugin"]

Both approaches work and can coexist. The plugin system provides better organization and discoverability for complex tool collections.

Troubleshooting
---------------

**Plugin not discovered:**

- Ensure plugin directory has ``__init__.py``
- Check plugin path is correctly configured in ``gptme.toml``
- Verify path is absolute or relative to config directory
- For entry-point plugins: verify the package is installed (``pip list | grep my-plugin``)

**Tools not loading:**

- Check ``tools/`` directory exists and has proper structure (for folder plugins)
- Verify tool modules define ``ToolSpec`` instances
- Look for import errors in gptme logs (``gptme -v``)

**Plugin not enabled:**

- If using ``plugins.enabled`` allowlist, ensure plugin name is included (case and hyphen/underscore differences are ignored, so ``gptme_tts`` also enables the folder ``gptme-tts``)
- If ``plugins.paths`` points directly at a ``src/``-layout project, list the package name (``gptme_warp_grep``), not the directory name (``gptme-warpgrep``)
- Remove ``enabled`` list to load all discovered plugins

**Entry-point plugin not found:**

- Verify the entry point is declared in ``pyproject.toml`` under ``[project.entry-points."gptme.plugins"]``
- Reinstall the package (``pip install -e .``) after adding or changing entry points
- Check that the exported object is a ``GptmePlugin`` instance or a callable returning one
