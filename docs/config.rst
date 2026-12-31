:audience: power-user

Configuration
=============

gptme has three configuration files:

- :ref:`global configuration <global-config>`
- :ref:`project configuration <project-config>`
- :ref:`chat configuration <chat-config>`

It also supports :ref:`environment-variables` for configuration, which take precedence over the configuration files.

The CLI also supports a variety of options that can be used to override both configuration values.

.. _global-config:

Global config
-------------

The file is located at ``~/.config/gptme/config.toml`` (or ``$XDG_CONFIG_HOME/gptme/config.toml`` if ``XDG_CONFIG_HOME`` is set).

Here is an example:

.. code-block:: toml

    [user]
    name = "Erik"
    about = "I am a curious human programmer."
    response_preference = "Basic concepts don't need to be explained."
    avatar = "~/Pictures/avatar.jpg"  # Path to avatar image (or URL)
    color = "magenta"  # Color for your name in the CLI and TUI

    [prompt]
    # Additional files to always include in context
    files = ["~/notes/llm-tips.md"]

    # Project descriptions (optional)
    #[prompt.project]
    #myproject = "A description of my project."

    [[hooks.scripts]]
    # Global hooks run in every project. Higher priorities run first.
    event = "session.end"
    command = "~/bin/save-agent-context"
    timeout = 30
    priority = 10

    [env]
    # Uncomment to use Claude Sonnet 4.6 by default
    #MODEL = "anthropic/claude-sonnet-4-6"

    # One of these need to be set
    # If none of them are, they will be prompted for on first start
    OPENAI_API_KEY = ""
    ANTHROPIC_API_KEY = ""
    OPENROUTER_API_KEY = ""
    XAI_API_KEY = ""
    GEMINI_API_KEY = ""
    GROQ_API_KEY = ""
    DEEPSEEK_API_KEY = ""

    # Uncomment to use with Ollama
    #MODEL = "local/<model-name>"
    #OPENAI_BASE_URL = "http://localhost:11434/v1"

    # Uncomment to change tool configuration
    #TOOL_FORMAT = "markdown" # Select the tool format. One of `markdown`, `xml`, `tool` (see docs: Tool Formats)
    #TOOL_ALLOWLIST = "save,append,patch,ipython,shell,browser"  # Comma separated list of allowed tools
    #TOOL_MODULES = "gptme.tools,custom.tools" # List of python comma separated python module path

    [models]
    # Optional: set a default model (formal alternative to the MODEL env var)
    #default = "anthropic/claude-sonnet-4-6"
    # Optional: curate favorites shown prominently in model pickers (e.g. web UI)
    #favorites = ["anthropic/claude-sonnet-4-6", "openai/gpt-4o", "openrouter/google/gemini-3.8-flash"]

The ``user`` section configures user identity:

- ``name``: Your display name, shown at the CLI input prompt and as a tooltip on avatar in the web UI (default: ``"User"``).
- ``about``: A description of yourself that the CLI can add to the default system prompt only in interactive sessions (default: ``"I am a curious human programmer."``).
- ``response_preference``: Preferences for how the assistant should respond, added alongside ``about`` (e.g. level of detail, default: ``"Basic concepts don't need to be explained."``).
- ``avatar``: Path to your avatar image (supports ``~`` expansion) or URL. Displayed in the web UI next to your messages.
- ``color``: Color for your name in the CLI and TUI: hex (``"#e5a50a"``), ``"rgb(229,165,10)"``, or a color name (Rich names like ``"hot_pink"``; CSS names like ``"pink"`` with the TUI installed). An invalid value is ignored with a warning (default: green).

The CLI does not add ``about`` and ``response_preference`` when building a new prompt in ``-n``/``--non-interactive`` mode, when using custom prompt text with ``--system`` (even interactively), or when combining ``--tools none`` with ``--no-workspace``. Resuming a conversation keeps its saved system prompt, including any values added when it was created.

.. note::

    For backward compatibility, ``about_user`` and ``response_preference`` under the ``[prompt]`` section are still supported as fallbacks if not set in ``[user]``.

The ``prompt`` section contains options included in both interactive and non-interactive runs:

- ``files``: A list of additional files to always include in context. Supports absolute paths, ``~`` expansion, and paths relative to the config directory.
- ``project``: A table of project descriptions, keyed by project name, included when working in the matching Git repository. The default config includes descriptions for ``activitywatch`` and ``gptme`` — when the git root directory name matches one of these keys, the description is automatically injected into the system prompt.
- ``fragments``: A table of named, additive system-prompt text, described in
  :ref:`global-config-runtime`. These sections do not replace user preferences,
  workspace files, profiles, or a conversation's custom system prompt.

Workspace instruction symlinks may point within the git checkout that holds
the directory where gptme found the instruction file, or within that directory
alone when there is no checkout. The session's working directory does not widen
this, and your home directory never counts as such a scope, even when it is a
git repository. For a shared identity file outside that scope, add
its target to ``[prompt].files`` in your global ``config.toml``, for example
``files = ["~/agents/shared/identity.md"]``. This also adds the file to your
regular prompt context. Project ``gptme.toml`` files cannot grant this consent.
The same rule applies at startup, when changing directories, and when a tool
accesses a file.

The ``env`` section contains environment variables that gptme will fall back to if they are not set in the shell environment. This is useful for setting the default model and API keys for :doc:`providers`. It can also be used to set default tool configuration options, see :doc:`custom_tool` for more information.

.. note::

   API keys and other secrets belong in :ref:`config.local.toml <global-config-local>`, not in
   ``config.toml``. That lets you keep ``config.toml`` in dotfiles or version control without
   exposing your keys. The webui setup wizard already writes keys to ``config.local.toml``.

.. _tui-statusline:

TUI status line
~~~~~~~~~~~~~~~

``[tui] statusline`` sets a command that renders the TUI status bar:

.. code-block:: toml

    [tui]
    statusline = "python3 ~/.config/gptme/statusline.py"

The command gets a JSON object on stdin and prints the status line: one or
more lines, ANSI colors allowed. It runs when the status changes (and every
10 seconds), in the workspace directory, and must finish within 2 seconds;
if it fails or prints nothing, the built-in status is shown. Fields use the
names of Claude Code's statusline input where they map, so one script can
serve both:

- ``model.display_name``, ``cwd``, ``workspace.current_dir``
- ``context_window``: ``used_percentage``, ``context_window_size``,
  ``current_usage.input_tokens``
- ``cost``: ``total_cost_usd``, ``total_duration_ms`` (since the TUI started)
- ``session_id`` and ``session_name``: the conversation name
- ``gptme``: ``state`` (``idle``, ``generating``, ``executing tools``, …),
  ``queued``, ``turns``, ``steps``, ``tools`` (calls per tool) and ``logdir``

.. _how-model-selection-works:

How model selection works
~~~~~~~~~~~~~~~~~~~~~~~~~

When you start gptme, the model is resolved in this priority order. The layers
run from most specific (this one command) to most general (your global config):

1. ``--model`` / ``-m`` CLI flag (highest priority, per-session)
2. Model saved with the chat: the one it started with, or the last one set with
   ``/model`` or ``-m``. A resumed chat keeps it when the settings below change
3. ``MODEL`` / ``GPTME_MODEL`` env var set in your shell
4. ``[env].MODEL`` in the chat's own config
5. ``[env].MODEL`` in the project's ``gptme.toml``
6. ``[models].default`` in your global config
7. ``[env].MODEL`` in your global config
8. Auto-detection based on which API keys are configured

So a variable exported for one command, or a model pinned by a project's
``gptme.toml``, wins over the global default — while ``[models].default`` still
wins over ``[env].MODEL`` set in that *same* global config.

**Setting a permanent default model:**

The recommended approach is to use ``[models].default`` in your config:

.. code-block:: toml

    [models]
    default = "anthropic"  # resolves the current provider recommendation
    # summary = "provider/model"  # optional fully qualified override

``summary`` selects the model for conversation titles and shared summary-model
consumers (such as tool-output pruning). Without it, gptme uses the main
provider's summary recommendation, or the main model if none is defined. A free
OpenRouter main model (``openrouter/openrouter/free`` or an ID ending in ``:free``)
is also used for summaries, so they cost nothing either.
A provider-only value for ``default`` follows recommendations when gptme is
updated; an explicit model ID pins your choice. ``summary`` requires a full
``provider/model`` ID.

If the title model returns HTTP 404 (not found) or 402 (not covered by your
credits), naming retries once with the main model and logs which model failed
and how to set ``[models].summary``. Authentication,
rate-limit, and network errors do not trigger this fallback. A failed title does
not mean the main chat model failed.

Alternatively, set ``MODEL`` once in the ``[env]`` section — but do **not** add it twice, since TOML does not allow duplicate keys within the same table.

**Auto-detection when no model is set:**

If no model is configured, gptme will scan your API keys and pick the first available provider in the order below. The model it picks is saved with the conversation, so a resumed conversation stays on it when you add another key. Use ``/model`` or ``-m`` to change it.

.. list-table::
   :header-rows: 1

   * - Provider prefix
     - API key env var
   * - ``openai``
     - ``OPENAI_API_KEY``
   * - ``anthropic``
     - ``ANTHROPIC_API_KEY``
   * - ``openrouter``
     - ``OPENROUTER_API_KEY``
   * - ``requesty``
     - ``REQUESTY_API_KEY``
   * - ``opencode-go``
     - ``OPENCODE_API_KEY``
   * - ``gemini``
     - ``GEMINI_API_KEY``
   * - ``groq``
     - ``GROQ_API_KEY``
   * - ``xai``
     - ``XAI_API_KEY``
   * - ``deepseek``
     - ``DEEPSEEK_API_KEY``
   * - ``moonshot``
     - ``MOONSHOT_API_KEY``
   * - ``nvidia``
     - ``NVIDIA_API_KEY``
   * - ``azure``
     - ``AZURE_OPENAI_API_KEY``

So if you have both ``ANTHROPIC_API_KEY`` and ``GROQ_API_KEY`` set, gptme will
use Anthropic (earlier in the list) unless you override with ``MODEL`` or ``--model``.
A resumed conversation keeps the model it started with, so use ``-m`` or ``/model`` there.
``nvidia`` and ``azure`` have no recommended model:
if one of them is picked, startup stops with "Provider 'X' requires specifying a
model", so set ``MODEL`` or ``--model`` to a full ``provider/model`` ID as well.
See :doc:`providers` for the full list and :doc:`models` for model recommendations.

**Using multiple providers:**

You can set API keys for as many providers as you like. Use ``--model`` on the
command line to select a specific model for a session, or set ``[models].default``
in your config to change the permanent default:

.. code-block:: bash

    # Use Groq for a specific session, regardless of default
    gptme "explain this" -m groq/openai/gpt-oss-120b

    # Use OpenRouter's model picker syntax
    gptme "hello" -m openrouter  # resolves the current provider recommendation

The ``<provider>/<model-name>`` prefix determines which API key is used —
``anthropic/...`` uses ``ANTHROPIC_API_KEY``, ``groq/...`` uses ``GROQ_API_KEY``, etc.

**Using local models (Ollama, llama-cpp-python, etc.):**

Set ``MODEL`` to ``local/<model-name>`` and point ``OPENAI_BASE_URL`` at your
local server. The ``OPENAI_BASE_URL`` setting **only applies** to models with
the ``local/`` prefix — it does not affect OpenAI, Anthropic, or other providers:

.. code-block:: toml

    [env]
    MODEL = "local/llama3.2:3b"
    OPENAI_BASE_URL = "http://localhost:11434/v1"

The ``models`` section configures model selection preferences:

- ``default``: The default chat model, as a fully-qualified model ID (e.g. ``"anthropic/claude-sonnet-4-6"``). A formal alternative to ``[env].MODEL`` in the same config file, which it takes precedence over. It is overridden by anything more specific: the ``--model`` CLI flag, a per-chat model, a ``MODEL`` env var in your shell, or ``[env].MODEL`` in a project's ``gptme.toml``. See :ref:`how-model-selection-works`.
- ``favorites``: A list of fully-qualified model IDs (e.g. ``["anthropic/claude-sonnet-4-6", "openai/gpt-4o"]``) curated by the user. These are surfaced prominently in model pickers such as the web UI model selector.

If you want to configure MCP servers, you can do so in a ``mcp`` section. See :ref:`mcp` for more information.

See :class:`gptme.config.UserConfig` for the API reference.

.. _global-config-local:

Local overrides (``config.local.toml``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can create a ``config.local.toml`` in the same directory (``~/.config/gptme/``, or ``$XDG_CONFIG_HOME/gptme/`` if ``XDG_CONFIG_HOME`` is set) to override or extend values from ``config.toml``. This is useful for keeping secrets (API keys, MCP server credentials) separate from preferences you might commit to your dotfiles.

Example ``config.local.toml``:

.. code-block:: toml

    [env]
    OPENAI_API_KEY = "sk-..."
    ANTHROPIC_API_KEY = "sk-ant-..."

    # Add secret env vars to an MCP server defined in config.toml
    [[mcp.servers]]
    name = "my-server"
    env = { API_KEY = "secret-key" }

Values in ``config.local.toml`` are merged into the main config: dictionary sections are merged recursively, and MCP servers are merged by name (so you can define the server command/args in ``config.toml`` and add secrets in ``config.local.toml``). Scalar values in the local file override the main file.

.. _global-config-runtime:

Runtime defaults and prompt fragments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deployments can provide an optional ``config.runtime.toml`` alongside the main
and local files. This is a generic operator-owned defaults layer, not a
cloud-specific switch or an enforcement policy. File precedence, lowest to
highest, is:

1. ``config.runtime.toml`` (deployment defaults)
2. ``config.toml`` (user preferences)
3. ``config.local.toml`` (user's local overrides/secrets)

While the runtime file is present, built-in defaults form a lower-priority,
in-memory baseline. A preview-only runtime file therefore retains the standard
user guidance and project descriptions. Explicit values, including empty strings
and lists, still override defaults; legacy ``[prompt]`` user preferences retain
their existing fallback behavior.

Existing process-environment, project, chat, and CLI resolution rules are
unchanged. Dictionaries merge recursively; MCP servers and providers merge by
name. Other lists and scalar values are replaced by the higher-priority layer,
not concatenated. In particular, do not use deployment ``prompt.files`` to append
to a user's file list.

For additive instructions, use named fragments instead:

.. code-block:: toml

    # config.runtime.toml, written by the deployment
    [prompt.fragments]
    deployment = "This environment provides an authenticated app preview."

Other keys in the user's ``[prompt.fragments]`` coexist with that fragment.
To override or disable just the deployment fragment, set the same key in
``config.toml`` or ``config.local.toml``:

.. code-block:: toml

    [prompt.fragments]
    deployment = ""  # Disable this fragment, without changing the runtime file
    personal = "Keep explanations concise."

Fragment values must be strings; names must match
``[A-Za-z0-9][A-Za-z0-9_.-]*``. Nonblank fragments become
named ``prompt_fragment:<name>`` sections, sorted by name, before dynamic context
and the cache boundary. They participate in prompt statistics and the same
generation/pinning mechanism as other system instructions. They work with full,
short, custom, and selective prompts without depending on a workspace or tools.
``include_user_context=False`` and ``prompt="none"`` suppress these optional
fragments.

These global fragments apply to all prompt-builder callers in the configured
environment, including CLI and server conversations. Interface-specific text
should describe its prerequisites rather than assume every caller is the webui.
An absent runtime file and empty fragment mapping leave ordinary local
installations unchanged. See :ref:`server-preview-guidance` for an app-preview
example using the existing webui panel protocol.

gptme never creates, edits, or removes the runtime file and never copies its
contents into user configuration or ``ChatConfig.system_prompt``. An invalid or
unreadable runtime file reports an error rather than silently disabling its
defaults. If the main file is absent while runtime defaults are present, gptme
creates an empty main file, so generated user settings do not override deployment
defaults. This does not persist built-in defaults into that file either. Removing
the runtime file restores ordinary no-runtime loading: an existing sparse main
file uses dataclass fallbacks (for example no user description or project
descriptions), whereas a missing main file is initialized normally. Preferences
that should survive removal of deployment configuration belong in the user's
main/local files.

The deployment should atomically replace only its runtime file on
startup; do not append repeatedly or rewrite the user's main/local files.
The config UI reports the defaults file separately while continuing to edit
the main file; existing secret writes still target the local file.

The runtime layer is read on configuration load/reload. Updated fragments affect
new prompts and existing regeneration paths (for example conversation settings
changes and model/tool changes). CLI ``/model`` and ``/tools load`` re-read user
configuration before regenerating, preserving the active chat/project settings
and loaded tools. Atomically replaced, removed, or disabled fragments therefore
take effect without restarting the CLI. There is no file watcher or historical-log
migration. Restarting the server alone does not rewrite a resumed conversation's
stored messages. Removing the runtime fragment is not immediate revocation of
instructions already in a conversation.

.. _project-config:

Project config
--------------

The project configuration file is intended to let the user configure how gptme works within a particular project/workspace.

.. note::

    The project configuration file is a very early feature and is likely to change/break in the future.

gptme will look for a ``gptme.toml`` file in the workspace root (this is the working directory if not overridden by the ``--workspace`` option, or the saved workspace of a resumed conversation). This file contains project-specific configuration options.

Start gptme in that directory, not in a subfolder of it. In a subfolder of a git repository, only ``prompt`` and ``base_prompt`` are taken from the ``gptme.toml`` at the repository root. Its other settings and the root's ``lessons/`` and ``skills/`` are not loaded. To load them from anywhere, run ``gptme -w path/to/project``. If the root enables :ref:`rag`, its search functions are available in the subfolder, but context is not added automatically.

Example ``gptme.toml``:

.. code-block:: toml

    files = ["README.md", "Makefile"]
    prompt = "This is gptme."

This file currently supports a few options:

- ``files``, a list of paths that gptme will always include in the context. If no ``gptme.toml`` is present or if the ``files`` option is unset, gptme will automatically look for common project files, such as: ``README.md``, ``pyproject.toml``, ``package.json``, ``Cargo.toml``, ``Makefile``, ``.cursor/rules/**.mdc``, ``CLAUDE.md``, ``GEMINI.md``.
- ``prompt``, a string that will be included in the system prompt under a ``## Current Project: <name>`` header, where ``<name>`` is the project directory name (the git repository root, or the workspace itself if it is not inside a git repository).
- ``exclude``, a list of glob patterns for files to drop from the context file list. Each pattern is matched against both the file name and its path relative to the workspace, and applies to context files from ``files``, auto-detected project files, and user-configured files. :ref:`Agent instruction files <agent-instruction-files>` such as ``AGENTS.md`` are loaded separately and are not filtered.
- ``system``, the system prompt variant: ``"full"`` (default) or ``"short"`` (a compact prompt with roughly 60% fewer tokens). An explicitly passed ``--system`` CLI flag takes precedence.

  ``exclude`` and ``system`` are only read from the ``[prompt]`` table form of the
  config. That form nests *all* prompt options instead of placing them at the top
  level, and the two forms are mutually exclusive: when a ``[prompt]`` table is
  present, ``files``, ``prompt``, ``base_prompt``, and ``context_cmd`` must be
  nested inside it too. A top-level ``files`` alongside a ``[prompt]`` table is
  ignored with an "Unknown keys" warning.

  .. code-block:: toml

      [prompt]
      prompt = "This is gptme."
      files = ["README.md", "docs/**/*.rst"]
      exclude = ["CHANGELOG.md", "docs/releases/*"]
      system = "short"
- ``base_prompt``, a string that will be used as the base prompt for the project. This will override the global base prompt ("You are gptme v{__version__}, a general-purpose AI assistant powered by LLMs. [...]"). It can be useful to change the identity of the assistant and override some default behaviors.
- ``context_cmd``, a command used to generate context to include when constructing the system prompt. The command will be run in the workspace root and should output a string that will be included in the system prompt. Its output is read as UTF-8, and bytes that aren't valid UTF-8 become U+FFFD, so a command that writes another encoding (such as CP1252 on Windows) needs to emit UTF-8 instead. Examples can be ``git status -v`` or ``scripts/context.sh``. For new conversations where the first user message is known at context-construction time, it is available in the ``GPTME_PROMPT_INITIAL`` environment variable, enabling query-dependent retrieval without interpolating untrusted prompt text into the shell command. The variable is unset when no initial prompt exists or when it exceeds the safe process-environment size. For example, ``context_cmd = 'my-retriever --query-env GPTME_PROMPT_INITIAL'`` lets a retriever read the query directly from its process environment.
- ``hooks.scripts``, a list of bounded shell commands attached to lifecycle events.
  The same entries are supported in global and project configuration; both lists
  are additive. Hooks run in descending ``priority`` order (default ``0``). At
  equal priority, global hooks run before project hooks and declaration order is
  preserved within each list. Script hooks run synchronously so a promised side
  effect completes before the
  lifecycle event returns. The initial event allowlist is ``session.start`` and
  ``session.end``; events with structured inputs or control-flow results are not
  exposed through this shell adapter. Example:

  .. code-block:: toml

     [[hooks.scripts]]
     event = "session.end"
     command = "scripts/save-context.sh"
     timeout = 30
     priority = 10

  Commands receive ``GPTME_HOOK_EVENT``, ``GPTME_LOGDIR``, ``GPTME_WORKSPACE``,
  and the current ``GPTME_MODEL`` in their environment. For ``session.end``,
  commands keep the startup workspace as their working directory so relative
  script paths do not select files from another conversation's checkout.
  Global end hooks receive the ended conversation's workspace in
  ``GPTME_WORKSPACE`` (falling back to the startup workspace if it is gone);
  project end hooks receive the startup workspace. Use ``GPTME_WORKSPACE``
  explicitly for workspace-specific data, or change directory inside a trusted
  script after it has started. A failure or timeout is logged and does not alter
  the session result.


  .. warning::

     ``context_cmd`` and project ``hooks.scripts`` commands are executed with shell
     interpretation. Review ``gptme.toml`` before running gptme in untrusted
     repositories. Trust-on-first-use approval hashes those command strings, not
     the files they point at. See :doc:`security` for the trust model.

- ``rag``, a dictionary to configure the RAG tool. See :ref:`rag` for more information.
- ``plugins``, a dictionary to configure plugins for this project. See :doc:`plugins` for more information. Example:

  .. code-block:: toml

      [plugins]
      paths = ["./plugins", "~/.config/gptme/plugins"]
      enabled = ["my_project_plugin"]

  Omit ``enabled`` to load all discovered plugins. ``enabled = []`` loads none. See :doc:`plugins`.

- ``agent``, a dictionary for agent-specific settings. This is primarily used by autonomous agents like gptme-bob. Example:

  .. code-block:: toml

      [agent]
      name = "Bob"
      avatar = "assets/avatar.png"  # Path to avatar image (relative to workspace)
      color = "#e5a50a"  # Color for the agent's name in the CLI and TUI

  Options:

  - ``name``: The agent's name, used in system prompts and identification.
  - ``avatar``: Path to an avatar image (relative to workspace) or URL. Used by gptme-webui, gptme-server, and multi-agent UIs to display the agent's profile picture.
  - ``color``: Color for the agent's name (and message border in the TUI): hex, ``"rgb(r,g,b)"``, or a color name (Rich or, with the TUI installed, CSS). ``GPTME_AGENT_COLOR`` overrides it. An invalid value is ignored with a warning.

- ``env``, a dictionary of environment variables to set for this project. These take precedence over global config but are overridden by shell environment variables.
- ``mcp``, MCP server configuration for this project. See :ref:`mcp` for more information.
- ``lessons``, extra lesson directories for this project. Relative paths are resolved against the active workspace. The CLI takes the workspace from ``--workspace`` or ``GPTME_WORKSPACE``, defaulting to the directory gptme is started from. The special value ``@log`` uses the chat log's ``workspace`` entry, which may be a symlink to an existing project workspace rather than a separate directory. A new chat uses the resulting path. A resumed chat keeps its saved workspace unless you pass ``--workspace`` (``--workspace .`` moves it to the launch directory) or ``GPTME_WORKSPACE`` names another directory. ``~`` is not expanded here, and missing directories are skipped silently. A directory outside the workspace is ignored until you approve the project (see :doc:`security`). See :doc:`lessons` for the lesson format. Example:

  .. code-block:: toml

      [lessons]
      dirs = ["lessons", "/opt/shared-lessons"]

- ``subagent``, subagent execution settings. ``max_concurrent`` caps how many subagents run at once; excess subagents queue until a slot frees up. Resolution order: the ``GPTME_SUBAGENT_MAX_CONCURRENT`` environment variable, then this setting, then ``min(8, cpu_count)``. Example:

  .. code-block:: toml

      [subagent]
      max_concurrent = 4

  ``drain_timeout`` (seconds, default ``0``) sets how long a non-interactive run
  waits for subagents it spawned that are still running when its prompt queue is
  exhausted (ordinary final text). The wait is event-driven, never polls the
  model, and is one fixed window per session: each terminal result (success,
  failure, timeout, clarification) is delivered once and permits a continuation,
  while progress updates neither generate nor extend the window, and delegating
  new work does not reset it. Children still running when the window closes are
  cancelled with a warning. ``0`` exits immediately, cancelling them with a
  warning. Explicit ``complete``, interrupts and errors never wait. Interactive
  CLI/TUI sessions ignore this setting. Resolution order: the
  ``GPTME_SUBAGENT_DRAIN_TIMEOUT`` environment variable, then this setting.

- ``context``, context management settings. ``budget`` sets when compaction triggers, as a fraction of the model context window (``0 < x <= 1``) or an absolute token count; see :doc:`context-compression` for how it layers with the CLI flag, environment variable, and per-model config. ``enabled`` turns on fresh context mode (default ``false``; set here, it takes precedence over ``GPTME_FRESH``, which in turn overrides ``[context] enabled`` in the user config), ``[context.selector]`` tunes how relevant files are selected, and ``scout_model`` names a cheap model that picks relevant files before each user turn of at least 20 words (unset disables the pre-pass). In the default append-only context mode that count includes inline ``@path`` attachments, whose text is expanded into the message before the pre-turn hook runs, so ``Review @notes.txt`` can trigger a scout call when the file adds enough words. With fresh context mode enabled (``enabled = true``) the attachment stays a file reference and its text is added only when the request is sent, so only what is written in the message counts. Example:

  .. code-block:: toml

      [context]
      budget = 0.85
      enabled = true
      scout_model = "openai/gpt-4.1-mini"

      [context.selector]
      strategy = "hybrid"  # "rule", "llm" or "hybrid"
      max_candidates = 20
      max_selected = 5

- ``plugin``, per-plugin configuration under ``[plugin.<name>]`` tables. gptme passes these through without validation; each plugin reads its own table from ``config.project.plugin`` (and ``config.user.plugin`` for the global config). Example:

  .. code-block:: toml

      [plugin.my_project_plugin]
      api_url = "http://localhost:8080"

See :class:`gptme.config.ProjectConfig` for the API reference.

.. _project-config-local:

Local overrides (``gptme.local.toml``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can create a ``gptme.local.toml`` file next to ``gptme.toml`` to override or extend the project config with values you don't want to commit to version control (e.g. secrets for MCP servers, personal env vars).

The merging behavior is the same as for the :ref:`global local config <global-config-local>`: dictionaries merge recursively, MCP servers merge by name, and scalar values in the local file override the main file.

.. tip::

    Add ``gptme.local.toml`` to your ``.gitignore`` to keep secrets out of version control.

.. _agent-instruction-files:

Agent instruction files (``AGENTS.md``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At startup, gptme loads agent instruction files (``AGENTS.md``, ``CLAUDE.md``,
``COPILOT.md``, ``GEMINI.md``, ``.github/copilot-instructions.md``,
``.cursorrules``, ``.windsurfrules``) from the gptme config directory
(``~/.config/gptme/``, or ``$XDG_CONFIG_HOME/gptme/`` if ``XDG_CONFIG_HOME`` is
set) and from every directory between your home directory and the workspace,
most general first.

During a session, instructions follow you: when the working directory changes
(for example after a ``cd`` in the shell tool), or a file tool reads or writes a
path in another directory, gptme loads any instruction files for that directory
that are not in context yet. This way a subdirectory or another project's own
rules apply when the assistant works there. Each load adds a short visible line
naming the file, such as ``Loaded agent instructions from ~/proj/AGENTS.md``.

There is one exception. Instruction files inside a different
:doc:`agent <agents>` workspace are never loaded mid-session. An agent workspace
is a directory whose ``gptme.toml`` has an ``[agent]`` section, and its
``AGENTS.md`` usually defines that agent's identity. Loading it because of a
``cd`` would hand the session another agent's persona and rules. Instead, gptme
adds a short notice, once per workspace:

.. code-block:: text

    Entered ~/alice, which is agent workspace 'Alice'; its instructions were not
    loaded (it defines a different agent identity than this session's 'Bob'). ...

The rule:

- A workspace belongs to the session when it is the session workspace, the
  session's agent workspace, a parent directory of either, or declares the
  same agent name (for example a worktree or clone of the same agent).
- Any other agent workspace is foreign, including every agent workspace when
  the session itself is not an agent. Files anywhere inside a foreign workspace,
  including nested projects, are skipped.
- Directories without an agent ``gptme.toml`` keep loading as usual.

To work with another agent's rules deliberately, read its ``AGENTS.md``
explicitly, or start a session in that workspace.


.. _chat-config:

Chat config
-----------

The chat configuration file stores configuration options for a particular chat.
It is used to store the model, toolset, tool format, and streaming/interactive mode.

``watch_autowake`` (default on) controls whether a child-agent result or fired
watch may resume an idle CLI, TUI, or server conversation without another
prompt. It also controls whether a finished background shell job may resume
its idle server session. Set it to ``false`` to disable these automatic resumes;
shell completions then stay queued for a later step. Progress updates never
start generation. Non-interactive shutdown uses ``[subagent] drain_timeout``.
With ``watch_autowake = false``, results arriving in that window are recorded
without a continuation.

The chat configuration file is stored as ``config.toml`` in the chat log directory (i.e. ``~/.local/share/gptme/logs/2025-04-23-dancing-happy-walrus/config.toml``). It is automatically generated when a new chat is started and loaded when the chat is resumed, applying any overloaded options passed through the CLI.

See :class:`gptme.config.ChatConfig` for the API reference.

.. _environment-variables:

Environment Variables
---------------------

Besides the configuration files, gptme supports several environment variables to control its behavior:

.. rubric:: Feature Flags

- ``GPTME_CHECK`` - Enable ``pre-commit`` checks (default: true if ``.pre-commit-config.yaml`` present, see :ref:`pre-commit`)
- ``GPTME_CHAT_HISTORY`` - Enable cross-conversation context (default: false)
- ``GPTME_COSTS`` - Enable cost reporting for API calls (default: false)
- ``GPTME_SESSION_BUDGET_USD`` - Optional per-session cost budget in USD. When set, gptme warns once the current session crosses ``GPTME_BUDGET_WARN_PCT`` of the budget.
- ``GPTME_SESSION_BUDGET_TOKENS`` - Optional per-session token budget. Counts input, output, cache-read, and cache-creation tokens.
- ``GPTME_BUDGET_WARN_PCT`` - Percentage of the configured session budget that triggers the warning (default: 80).
- ``GPTME_AUTO_INCLUDE_PATHS`` - Restore legacy implicit local-path inclusion in prompts (default: false). Otherwise use explicit ``@path`` attachments; see :ref:`prompt-attachments`.
- ``GPTME_DISABLE_PATH_INCLUDE`` - Disable all text-discovered local paths and URLs, including explicit ``@path`` attachments (default: false). Overrides ``GPTME_AUTO_INCLUDE_PATHS``; configured prompt files and existing message attachments remain independent.
- ``GPTME_FRESH`` - Enable fresh context mode (default: false). Overrides ``[context] enabled`` in the user config, but not in ``gptme.toml``.
- ``GPTME_CHECK_CLAIMS`` - When a final answer says tests pass, names a file it saved or shows an output, and the tool results do not back it, the model gets one correction step. Set to ``0`` to turn this off. A tool result that the model writes itself is always removed.
- ``GPTME_BREAK_ON_TOOLUSE`` - Interrupt generation when tool use occurs in stream. Default is model-dependent: ``false`` for capable models that support parallel tool calls (e.g. claude-sonnet-4-6, gpt-4o), ``true`` for others. Set to ``0`` to force parallel tool calls, ``1`` to force single tool call per response. In the markdown tool format, a reply that asks to see something and then changes a file ends before that change unless this is ``0``: the calls above it run first, so the change is written with their results known.
- ``GPTME_PATCH_RECOVERY`` - Return the whole file in the error for a non-matching patch, instead of the closest lines (default: false)
- ``GPTME_SUGGEST_LLM`` - Enable LLM-powered prompt completion (default: false)
- ``GPTME_TUI_DISPLAY_THINKING`` - Show model thinking in the :doc:`TUI <tui>` at startup (default: false; toggle at runtime with ``/display thinking``). Display only; does not affect reasoning.
- ``GPTME_TUI_DISPLAY_HIDDEN`` - Show hidden messages (sent to the model but normally not displayed, e.g. token/time notices) in the :doc:`TUI <tui>` at startup (default: false; toggle at runtime with ``/display hidden``)
- ``GPTME_TUI_DISPLAY_HIGHLIGHT`` - Syntax-highlight commands in tool-call titles and output summaries in the :doc:`TUI <tui>` (default: true; toggle at runtime with ``/display highlight``)
- ``GPTME_TUI_DISPLAY_GROUPING`` - Show each agent turn as one block in the :doc:`TUI <tui>`, with each tool's output indented under the call that ran it (default: true; toggle at runtime with ``/display grouping``)

.. rubric:: API Configuration

- ``LLM_API_TIMEOUT`` - Set the timeout in seconds for LLM API requests (default: 600). Must be a positive number of seconds (e.g., "600", "1800"); ``0``, negative values and ``nan`` are rejected at startup, and ``inf`` disables the timeout. Useful for local LLMs that may take longer to respond.
- ``ANTHROPIC_BASE_URL`` - Override the Anthropic API host (shell or ``[env]`` in config). Does not prefix the model name. ``LLM_PROXY_URL`` wins when both are set, and prefixes ``anthropic/`` for generic proxies.
- ``LLM_PROXY_URL`` - Send requests for supported providers through an LLM proxy. See :ref:`endpoint-overrides` for which providers honour it.
- ``LLM_PROXY_API_KEY`` - API key for the proxy. When set, gptme sends it instead of the provider's own key (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ...).
- ``GPTME_MAX_TOKENS`` - Output token limit for ``openrouter/`` and ``gptme/`` models, which require one (default for OpenRouter: the model's maximum output, capped at 1/8 of its context window (but never capped below 16000, so a model with a smaller own limit gets that limit) and at 32000, or 16000 if unknown; the 32000 ceiling keeps the OpenRouter reasoning budget, which scales with ``max_tokens`` when ``GPTME_THINKING_EFFORT`` is set, from growing on ordinary calls, so set ``GPTME_MAX_TOKENS`` to go higher; for ``gptme/``, the model's maximum output, or 4096 if unknown). On OpenRouter, a key that cannot afford the default request is retried once at the size it can afford. An explicit ``GPTME_MAX_TOKENS`` or ``--max-tokens`` is not lowered. Must be a positive integer. Other providers ignore it.
- ``GPTME_LLM_MAX_RETRIES`` - Number of attempts (including the first) for a failing LLM request (default: 11). Retries use exponential backoff capped at 60s per wait, giving a ~5 minute window so a brief upstream rate-limit or outage does not end a long session. Provider SDK-level retries are disabled so this is the only retry loop.
- ``GPTME_THINKING_EFFORT`` - Named reasoning effort level for reasoning models (default: unset, the provider default applies). Case-insensitive. Accepted levels depend on the provider that serves the request: Anthropic ``low``, ``medium``, ``high``, ``xhigh``, ``max``; OpenAI ``none``, ``minimal``, ``low``, ``medium``, ``high``, ``xhigh``, ``max``; OpenRouter ``none``, ``minimal``, ``low``, ``medium``, ``high``, ``xhigh``, ``max``; Moonshot Kimi K3 ``low``, ``high``, ``max`` (K3.2 Flash also ``medium``, ``xhigh``). Non-reasoning models and other providers ignore it; a level the active provider does not accept raises an error before the request is sent. The applied level is recorded on each assistant message as ``metadata.reasoning_effort``. See :ref:`reasoning-effort`.
- ``GPTME_REASONING_BUDGET`` - Anthropic extended-thinking budget in tokens (default: 16000). Ignored when ``GPTME_THINKING_EFFORT`` is set.
- ``GPTME_REASONING`` - Force Anthropic extended thinking on (``1``) or off (``0``) regardless of the model default.
- ``GPTME_ANTHROPIC_FAST_MODE`` - Enable Anthropic fast mode for the Anthropic provider (default: false). When enabled, requests set ``speed: "fast"`` for up to ~2.5x higher output tokens/sec at premium pricing — a research preview available on Claude Opus 4.8+. Requires an org with fast-mode access; otherwise the API returns an error. Off by default, so it never affects standard usage. Useful for latency-sensitive callers (e.g. gptme-voice).

.. rubric:: Browser Configuration

- ``GPTME_BROWSER_CDP_URL`` - Connect the Playwright browser backend to an existing Chromium-compatible browser over Chrome DevTools Protocol instead of launching Playwright's bundled Chromium. Example: ``http://127.0.0.1:9222``. Start Chrome/Chromium with ``--remote-debugging-port=9222`` to enable this.
- ``GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT`` - Optional opt-in (``1``) for a trusted, dedicated hosted CDP session that only supports its provider-owned default context. CDP uses isolated contexts by default.
- ``GPTME_BROWSER_MAX_OUTPUT_CHARS`` - Page characters kept from an oversized browser text result (page Markdown, ARIA snapshot, console log, PDF extract) before it reaches the model (default: 100000, about 25k tokens). The head and tail are kept; when a conversation directory is active the full text is saved under ``tool-outputs/browser/``. The limit counts retained page content only: the omission notice and saved-file path are added on top, so the returned text is slightly longer than the limit.

.. rubric:: Tool Output and Context

- ``PRUNE_TOOL_OUTPUT`` - Shorten long ``shell`` and ``read`` outputs to the lines relevant to the latest user message, chosen by a model (default: false; same as ``--prune-tool-output``). Skipped when the message asks for the full output.
- ``PRUNE_TOOL_OUTPUT_THRESHOLD_TOKENS`` - Minimum output size in tokens before pruning is tried (default: 500).
- ``PRUNE_TOOL_OUTPUT_MODEL`` - Model that chooses which lines to keep (default: the summary model for the default model, see ``[models].summary``; otherwise the chat model).
- ``GPTME_AUTOCOMPACT_KEEP_HEAD`` - Number of messages at the start of the conversation that auto-compaction never removes (default: 2).
- ``WATCH_IDLE_MAX`` - In non-interactive runs, how many seconds an otherwise idle session waits for pending background jobs (default: 1800). On timeout the model is told which jobs are still pending; later completions are still reported.

.. rubric:: Paths

- ``GPTME_LOGS_HOME`` - Override the default logs folder location
- ``GPTME_RUN_KIND`` - What new conversations are for: ``eval``, ``test`` or ``work``. Saved as ``run_kind`` in the conversation's ``config.toml``, so that tools reading the logs can leave evals and tests out. ``gptme-eval`` sets it to ``eval``.

All boolean flags accept "1", "true" (case-insensitive) as truthy values.

Variables that can be set in ``[env]`` also accept a ``GPTME_`` prefix in the
shell, which wins over the bare name: ``GPTME_LLM_PROXY_URL`` works like
``LLM_PROXY_URL``. In ``[env]`` itself, write the bare name:
``AUTOCOMPACT_KEEP_HEAD``, not ``GPTME_AUTOCOMPACT_KEEP_HEAD``.

.. rubric:: Externally Enforced Session Deadlines

Runners that terminate a session after a wall-clock limit can expose that budget
through ``GPTME_SESSION_START`` and ``GPTME_SESSION_DEADLINE``. Both must be
ISO-8601 timestamps with a UTC offset (for example, ``2026-01-01T12:00:00Z`` and
``2026-01-01T12:15:00Z``). The time-awareness hook then reports remaining time
after tools at 70% and 90% of that budget, instead of its elapsed-time milestones.
The last warning asks the agent to send any owed reply and save a handoff before
committing. These notices do not enforce or extend the deadline; the runner
still owns termination, and a long-running tool can cross both thresholds before
returning. In that case only the highest crossed warning is emitted.

``GPTME_TIME_NOTICE_FRACTIONS`` overrides the thresholds with comma-separated
fractions in ``(0, 1]`` (for example, ``0.5,0.8``). Warnings are recorded in the
conversation log and suppressed across resume for the same start/deadline pair.
A new runner budget starts a new warning schedule. Missing or invalid settings
retain the default elapsed-time notices.

.. rubric:: Persistence Budget

``--persist DURATION`` (or ``GPTME_PERSIST=2h``) gives a non-interactive run a
time budget, for example ``90m``, ``2h`` or ``1h30m``. While budget remains, a
``complete`` call is answered with a pushback that states the remaining time and
asks the agent to re-check its work against the original request, instead of
ending the session. The instruction is recorded in the conversation log so later
tool calls and resume still see it. It is a harness policy, so it works with
every provider and is separate from reasoning effort.

Pushback stops, and ``complete`` is accepted, when the budget is spent, when the
agent calls ``complete`` again without running any other tool in between (it
checked and nothing is left), or after ``GPTME_PERSIST_MAX_PUSHBACKS`` earlier
attempts (default 5). The budget runs from the last human message, so a new
message renews it. It does not set the deadline reminders described above,
because those count from process start and the persistence budget counts from
the last human message; a runner that wants both sets ``GPTME_SESSION_DEADLINE``
itself. The budget is not enforced as a hard limit: a run that never calls
``complete`` is unaffected. Interactive sessions (including ``-y`` and server/web
conversations) and subagents (thread or subprocess mode) are never pushed back,
even when they inherit the variable, so a human or a delegated task can finish. Pushback
needs the session log to record its attempts; when none is available it is
skipped. An unparseable ``GPTME_PERSIST`` (for example ``soon``) is ignored with
a warning so it cannot break unrelated commands; ``--persist`` on the command
line still rejects a bad duration.

.. rubric:: CLI Options via Environment Variables

All CLI options can also be set via environment variables with the ``GPTME_`` prefix.
The variable name is derived from the parameter name in uppercase.

Common examples:

- ``GPTME_MODEL`` - Set the model. Unlike ``--model``, it doesn't replace the model
  saved with a resumed conversation, see :ref:`how-model-selection-works`
- ``GPTME_TOOL_FORMAT`` - Set the tool format. Unlike ``--tool-format``, it doesn't replace the
  format saved with a resumed conversation (unless ``--model`` switches the model in
  the same command), see :doc:`tool-formats`
- ``GPTME_WORKSPACE`` - Set the workspace (equivalent to ``--workspace``)
- ``GPTME_TOOL_ALLOWLIST`` - Set allowed tools. Unlike ``--tools``, it applies to a resumed conversation
  for that run only, and the saved tools stay as they are

CLI arguments take precedence over environment variables, which take precedence over config file values,
except that a resumed conversation keeps its saved model and tool format over ``GPTME_MODEL`` and
``GPTME_TOOL_FORMAT``, unless ``--model`` switches the model.

Cross-Conversation Context
~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``GPTME_CHAT_HISTORY=true`` is set, gptme will automatically include summaries from recent conversations in new chat sessions, providing continuity across conversations.

**What it includes:**

- Summaries of the 5 most recent substantial conversations (4+ messages)
- The initial user request from each conversation
- Last meaningful assistant response from each conversation
- Filters out test conversations and very short interactions

**Limits:** only the newest 20 non-test conversations are examined, and at most
five summaries are taken from them; gptme does not look further back. A run of
short conversations can therefore leave a new conversation with no summaries at
all, because the four-message minimum is applied only to those 20 candidates.

**Benefits:**

- Better continuity for ongoing projects and work
- Understanding of user preferences and communication style
- Context for follow-up questions without manual references
- Awareness of previous technical discussions and solutions

The context is automatically included as a system message when starting new conversations, enabling much better continuity without needing to manually reference previous conversations or maintain persistent notes.
