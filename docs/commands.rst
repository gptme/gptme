:audience: user

Commands
========

This page documents all available slash commands in gptme.
Commands are entered by typing a forward slash (``/``) followed by the command name.

For CLI arguments and options, see the :doc:`gptme CLI reference <cli/gptme>`.

Overview
--------

gptme provides two types of commands:

1. **Built-in commands** - Core commands always available
2. **Tool commands** - Commands registered by enabled tools

To see available commands in your session, use ``/help``.

.. note::
   Some commands are only available when their corresponding tool is enabled.
   Use ``/tools`` to see which tools are currently active.


Built-in Commands
-----------------

Conversation Management
~~~~~~~~~~~~~~~~~~~~~~~

/log
^^^^

Show the conversation log.

.. code-block:: text

   /log           # Show visible messages
   /log --hidden  # Include hidden system messages

The TUI already shows the conversation, so ``/log --hidden`` there does the same as
``/display hidden on``.

/edit
^^^^^

Edit the conversation in your default editor.

Opens the conversation as TOML in ``$EDITOR``, allowing you to modify, delete, or reorder messages.
After saving and closing, the edited conversation is loaded.

The pre-edit conversation is preserved in the conversation's ``branches/`` directory
as ``<branch>-edit-<n>.jsonl`` (for example, ``branches/main-edit-0.jsonl`` for the
first edit on ``main``). Removing a message from the edited conversation does not
remove it from that backup.

.. code-block:: text

   /edit

/undo
^^^^^

Remove the last message(s) from the conversation, then wait for your next message.
Your messages, the assistant's and tool results each count as one. A number larger
than the conversation goes back to its start; gptme's own instructions stay. Files changed by
tools stay changed unless you take them back when asked.

.. code-block:: text

   /undo      # Undo last message
   /undo 3    # Undo last 3 messages

If the undone turns changed files with gptme's own file tools (save, append,
patch, patch_many, morph, hashline edit), ``/undo`` names them and offers to take
them back too (answer ``d`` to see the differences first; the TUI's dialog shows
them at once); without a terminal it only names them. Files go back only with a
whole turn: a plain ``/undo`` that removes only its last message says which
``/undo N`` takes all of it back. A file you changed since is not overwritten
unless you say so, and a file gptme created is removed. Commands and MCP tools
that may have changed files are named, because they can't be taken back. So are
edits from before a ``/fork``, whose earlier versions stay with the original
conversation.

In the web UI and the desktop app, the line under an answer says how many files
it changed, shows the differences, and has "Take back" and "Put back".

Which one to use: ``/undo`` takes back one turn's file edits in any folder;
``/checkpoint`` returns a clean git repository to a commit; ``/snapshot`` (a
plugin) records the whole folder, including what commands changed.

/rename
^^^^^^^

Rename the conversation.

.. code-block:: text

   /rename new-name    # Rename to specific name
   /rename My budget   # The name may contain spaces
   /rename             # Interactive mode, enter empty for auto-generate
   /rename auto        # Auto-generate name using LLM

/fork
^^^^^

Create a copy of the current conversation with a new name.

.. code-block:: text

   /fork my-experiment
   /fork My experiment    # The name may contain spaces

You continue in the copy, and the original can be opened in another terminal. If the
conversation keeps its files in its own folder (``-w @log``), the copy gets its own
copy of them.

/delete
^^^^^^^

Delete a conversation by ID.

**Alias:** ``/rm``

.. code-block:: text

   /delete              # List recent conversations with IDs
   /delete abc123       # Delete conversation with ID abc123
   /delete --force xyz  # Delete without confirmation (-f also works)
   /delete -- --force notes  # Confirm deletion of the literal ID "--force notes"

Only a leading ``--force`` or ``-f`` skips confirmation. After the command
and optional flag or ``--`` terminator, surrounding whitespace is trimmed
while spaces inside the ID are preserved. For example,
``/delete draft --force`` asks to delete the ID ``draft --force``.

.. note::
   Cannot delete the currently active conversation. Start a new conversation first.

/summarize
^^^^^^^^^^

Generate an LLM-powered summary of the conversation.

.. code-block:: text

   /summarize

/btw
^^^^

Ask a quick side question without derailing the conversation.

.. code-block:: text

   /btw what was the name of that config file again?

The model answers using the current conversation as context, but neither the
question nor the answer is added to the conversation log, and no tools are
offered or executed (a tool block in the answer is shown but not run). Useful
for clarifying something mid-task without polluting the context.

/replay
^^^^^^^

Replay tool operations from the conversation.

Useful for:

- Re-executing code blocks after making manual changes
- Restoring state (like todo lists) when resuming a conversation
- Debugging tool behavior

.. code-block:: text

   /replay              # Interactive: choose last, all, or tool name
   /replay last         # Replay only the last assistant message with tool uses
   /replay all          # Replay all assistant messages
   /replay todo         # Replay all operations for a specific tool
   /replay shell        # Run all shell commands of the conversation again

Only the assistant's own tool calls are replayed; the tool examples in the
system prompt are not.

/export
^^^^^^^

Export the conversation to a file, HTML unless the name says otherwise, from the terminal client. This command
is not available in server mode; use the Web UI's conversation export instead.
The page holds what the chat shows, including the output of tools. Hidden messages,
such as the system prompt with your profile and project files, are left out.

.. code-block:: text

   /export                   # Export to <conversation-name>.html
   /export my-chat.html      # Export to specific filename
   /export ~/my chat.html    # ~ and spaces work, without quotes
   /export my-chat.md        # Markdown; .jsonl writes one message per line

It asks before it overwrites a file that isn't an earlier HTML export of gptme.


Model & Token Management
~~~~~~~~~~~~~~~~~~~~~~~~

/model
^^^^^^

Show the current model or switch to a different one.

.. code-block:: text

   /model                    # Show current model info (price, context, capabilities)
   /model openai/gpt-4o      # Switch to specific model
   /model anthropic          # Switch to provider's default model

The model change is persisted to the conversation's config file.

/models
^^^^^^^

List the models available from your configured providers.

.. code-block:: text

   /models
   /models anthropic    # Only this provider

/tokens
^^^^^^^

Show token usage and cost information.

**Alias:** ``/cost``

Displays:

- Session costs (current session usage)
- Conversation costs (all messages)
- Breakdown by input/output tokens

These figures come from the usage the provider reports for each request. If
none has been recorded yet (for example with a local model that reports no
usage), use ``/context`` for an estimated token breakdown instead.

.. code-block:: text

   /tokens

/context
^^^^^^^^

Show a retained-log token breakdown, plus last provider-reported input when available.

The role/type counts are the on-disk log, not the next provider request.
Request preparation may prune that log. Last provider input is historical.

.. code-block:: text

   /context


Tools & Information
~~~~~~~~~~~~~~~~~~~

/tools
^^^^^^

Manage and inspect tools in the current session.

.. code-block:: text

   /tools              # List loaded tools (with hint about unloaded ones)
   /tools --all        # Show all available tools, including unloaded
   /tools <name>       # Show detailed info for a specific tool
   /tools load <name>  # Load a tool into the current conversation
   /tools load <file>  # Load your own tool from a Python file

The ``/tools load`` subcommand lets you add tools mid-conversation without restarting.
When a tool is loaded, its system prompt is injected as a message so the assistant
becomes immediately aware of the new capability.

.. code-block:: text

   /tools load browser    # Enable the browser tool mid-session
   /tools load screenshot # Add screenshot capability
   /tools load ./hello.py # Add a tool you wrote yourself

Tab completion is available for tool names.

/rag
^^^^

Search your RAG index and add the top results to the conversation as context.

Requires `gptme-rag <https://github.com/gptme/gptme-contrib/tree/master/packages/gptme-rag>`__ to be installed and an
indexed workspace. See :ref:`rag`.

.. code-block:: text

   /rag how does authentication work?

/doctor
^^^^^^^

Run system diagnostics to check gptme health.

Checks for common issues such as missing dependencies, misconfigured providers,
and tool availability. Run this when something feels off or after a fresh install.

.. code-block:: text

   /doctor

/help
^^^^^

Show the help message with available commands and keyboard shortcuts.

.. code-block:: text

   /help


Providers & Account
~~~~~~~~~~~~~~~~~~~

/account
^^^^^^^^

Show account status and set up API providers.

**Alias:** ``/creds``

Use this to check which providers are configured or run the interactive setup
wizard to add or change a provider (Anthropic, OpenAI, OpenRouter, etc.).

.. code-block:: text

   /account               # Show configured providers and active one
   /account list          # Same as above
   /account setup         # Interactive: choose and configure a provider
   /account setup openrouter    # Set up OpenRouter via OAuth
   /account setup anthropic     # Set up Anthropic with an API key


Skills
~~~~~~

/skills
^^^^^^^

Browse and read the skills and lessons available in the current workspace.

.. code-block:: text

   /skills                     # Show help
   /skills list                # List available skills
   /skills all                 # List skills and lessons together
   /skills read <name>         # Read a skill or lesson without invoking it

The output of ``/skills``, ``/lesson``, ``/mcp`` and ``/compact`` stays in the
conversation, but the model does not reply to it. Your next
message can refer to it.

/skill:<name>
^^^^^^^^^^^^^

Invoke a skill: its instructions are sent as your next prompt, and the assistant
starts working on them right away. Anything after the skill name is passed to the
skill as arguments.

Each skill is also available as a bare ``/<name>`` shortcut, unless that name is
already taken by a command or a loaded tool — ``/skill:<name>`` always works.

.. code-block:: text

   /skill:review src/app.py    # Invoke the "review" skill with an argument
   /review src/app.py          # Same, via the bare shortcut

Tab completion lists available skills. See :doc:`skills` for writing skills and
how arguments are substituted.


Session Control
~~~~~~~~~~~~~~~

/exit
^^^^^

Exit gptme, saving the conversation.

.. code-block:: text

   /exit

/restart
^^^^^^^^

Restart the gptme process, or reopen the conversation in another interface.

Without an argument, restarts the current interface. Useful for:

- Applying configuration changes
- Reloading tools after code modifications
- Recovering from state issues

.. code-block:: text

   /restart
   /restart tui    # continue this conversation in the TUI (gptme-tui)
   /restart cli    # continue this conversation in the plain CLI
   /restart web    # continue this conversation in the web UI

The conversation keeps its model, tools and workspace when switching. For
``/restart tui``, the :doc:`TUI <tui>` needs to be installed (``gptme[tui]``).

``/restart web`` needs a running :doc:`gptme-server <server>` that serves
the :doc:`web UI <webui>`. gptme looks for it at ``http://127.0.0.1:5700``,
or at the address in ``GPTME_SERVER_URL`` (or ``GPTME_SERVER_HOST`` and
``GPTME_SERVER_PORT``). Since the server requires a token by default, set
``GPTME_SERVER_TOKEN`` to the server's token (``gptme-server token`` shows
it), or start the server with that variable set. gptme first checks that the
server can open the conversation. If it can, gptme exits and opens the
conversation in your browser, signed in with the token. If it can't, gptme
tells you why and stays open.

/clear
^^^^^^

Clear the terminal screen.

**Alias:** ``/cls``

.. code-block:: text

   /clear


Advanced
~~~~~~~~

/impersonate
^^^^^^^^^^^^

Add a message as if it came from the assistant.

Useful for guiding the conversation or testing tool behavior.

.. code-block:: text

   /impersonate I'll help you with that task.
   /impersonate          # Interactive mode: enter text at prompt

/setup
^^^^^^

Run the gptme setup wizard.

Configures:

- Shell completions (bash, zsh, fish)
- Configuration file
- Project-specific settings

.. code-block:: text

   /setup

/plugin
^^^^^^^

Manage gptme plugins. Shows both folder plugins and installed packages that
register a ``gptme.plugins`` entry point, and whether ``[plugins] enabled``
allows each one.

.. code-block:: text

   /plugin list           # List discovered plugins and their status
   /plugin info <name>    # Show details about a plugin

/checkpoint
^^^^^^^^^^^

Manage workspace checkpoints for recovery.

Records the current git HEAD as a named checkpoint so you can diff or restore
the workspace to that state later — useful before letting the assistant make
large-scale changes or when experimenting with destructive operations.

Requires a git workspace to be configured for the session (``--workspace``).

.. code-block:: text

   /checkpoint create                  # Record a checkpoint at current HEAD
   /checkpoint create --include-dirty  # Allow a dirty workspace; records HEAD only
   /checkpoint list                    # List all recorded checkpoints
   /checkpoint diff <id>               # Diff current state vs a checkpoint
   /checkpoint restore <id>                    # Restore workspace to a checkpoint
   /checkpoint restore <id> --include-dirty    # Restore even with uncommitted changes (discards them, deletes untracked files)

The ``<id>`` can be a checkpoint number (1-based index) from ``/checkpoint list`` or a HEAD SHA prefix.

/snapshot
^^^^^^^^^

Manage fine-grained workspace snapshots for rollback and agent tree-search.

Records **any** workspace state — committed or dirty — into a side-git shadow
repository.  Snapshots are created automatically before and after each mutating
tool call when the ``auto_snapshots`` plugin is enabled (or
``GPTME_AUTO_SNAPSHOTS=1``), giving agents a full timeline of changes they can
roll back to.

This is **different** from ``/checkpoint``:

- ``/checkpoint`` records a clean git HEAD; requires a committed working tree by
  default.

- ``/snapshot`` records any state (including uncommitted changes) into a
  dedicated shadow repo.  No clean-tree requirement.

A folder in the workspace that already was a git repository with commits when
snapshots first saw it is not saved; ``create`` and ``restore`` name such folders.
A repository without commits is saved like any other folder. It still is after its
first commit if a snapshot had already saved a file from it; otherwise it counts as
a repository with commits.

Requires a workspace to be configured for the session (``--workspace``).

.. code-block:: text

   /snapshot create [label]     # Record current workspace state (default label: "manual")
   /snapshot list [--limit N]   # List recent snapshots, newest first (default: 20)
   /snapshot restore <sha>      # Roll back workspace to a snapshot
   /snapshot diff <sha>         # Show diff between current workspace and a snapshot

The ``<sha>`` is the short SHA shown by ``/snapshot list``.

Restoring removes files made since the snapshot and names them. It saves the
workspace first and prints the command that undoes it. Files that were ignored
by ``.gitignore`` when the snapshot was made are kept. Files come back byte for
byte: git's line-ending, encoding and filter settings don't apply to snapshots.
Workspaces that already had snapshots when this changed (January 2027) still use
them.

**Example — agent tree-search**:

.. code-block:: text

   /snapshot create before-attempt-1
   # ... let the agent make changes ...
   /snapshot list
   # output:
   # SHA        Label
   # ----------------------------------------
   # ab1234     before-attempt-1
   /snapshot restore ab1234           # roll back; try a different approach

/backtrack
^^^^^^^^^^

Rewind the **conversation** to a named checkpoint or message index.

Saves named markers in the conversation log so you can undo a bad exchange and
retry with a corrective hint.  Unlike ``/checkpoint`` and ``/snapshot``, this
does **not** touch filesystem state — only the in-memory message log is
rewound.  Use ``/checkpoint`` or ``/snapshot`` if you also need to restore
files.  gptme's own instructions always stay: ``/backtrack 0`` goes back to the
start of the conversation.

.. code-block:: text

   /backtrack mark [label]             # Save current position as a checkpoint (auto-label if omitted)
   /backtrack list                     # List saved checkpoints
   /backtrack <label|N>                # Rewind to checkpoint label or message index N
   /backtrack <label|N> --reason TEXT  # Rewind and inject a corrective context message

Named markers verify the saved conversation prefix before rewinding. A marker
from a divergent branch, edited history or different compacted view is refused;
an inherited branch with identical prefix content can use it. Markers retain this
identity after reload. Duplicate labels resolve to the most recent marker, even
when an older one would match.

Older markers without content identity cannot be verified. Re-mark the intended
position, or deliberately use a numeric index to rewind the active log without a
named-content check. A refused named rewind leaves messages unchanged and does
not emit a successful backtrack summary.

**Example**:

.. code-block:: text

   /backtrack mark before-tool-run     # save checkpoint
   # ... assistant makes a wrong tool call ...
   /backtrack list
   # output:
   #   #  Label             Index  Timestamp
   #   1  before-tool-run      12  2026-06-14 10:23:45
   /backtrack before-tool-run --reason "The file path was wrong; try /tmp/foo.txt instead"


Tool Commands
-------------

These commands are provided by tools and are only available when the tool is enabled.

/commit (autocommit)
~~~~~~~~~~~~~~~~~~~~

Ask the assistant to review staged changes and create a git commit.

The assistant will:

1. Check ``git status`` and ``git diff --staged``
2. Propose a commit message following Conventional Commits
3. Create the commit (with confirmation)

.. code-block:: text

   /commit

.. note::
   Enable auto-commit on every message by setting ``GPTME_AUTOCOMMIT=true``.

/compact (autocompact)
~~~~~~~~~~~~~~~~~~~~~~

Manually trigger conversation compaction to reduce context size.

.. code-block:: text

   /compact             # LLM-powered summarization (default)
   /compact summarize   # Same as above (creates a RESUME.md and restarts context)
   /compact trim        # Rule-based trim (strips reasoning, truncates large tool outputs)

Two strategies are available:

- **summarize** (default) — LLM-powered: asks the model to produce a ``RESUME.md``
  capturing key decisions, open tasks, and relevant file paths, then starts a fresh
  context from that summary. More thorough but requires a model call.
  Generic summarization sends attachment paths and recorded text observations,
  not binary attachment contents, so accumulated screenshots do not inflate the
  request with base64 data. Originals remain on disk, and attachments in the
  retained recent history are unchanged. The summary cannot recover visual details
  that were never described in the transcript; reopen the referenced files when needed.

- **trim** — rule-based: strips old reasoning blocks, truncates massive tool
  results, and compresses long assistant messages. Fast and deterministic; no LLM call.
  Trim only runs when the rule-based heuristic determines it is worthwhile, and
  leaves the conversation unchanged if it would free nothing.

.. deprecated::
   ``/compact auto`` and ``/compact resume`` are deprecated aliases for ``trim``
   and ``summarize`` respectively. They still work but will emit a warning.

.. note::
   Auto-compaction happens automatically when tool outputs exceed size thresholds.

/lesson (lessons)
~~~~~~~~~~~~~~~~~

Manage the lessons system for contextual guidance.

.. code-block:: text

   /lesson                    # Show help
   /lesson list               # List all lessons
   /lesson list tools         # List lessons in a category
   /lesson search <query>     # Search lessons by keyword
   /lesson show <name>        # Show a specific lesson
   /lesson refresh            # Refresh lessons from disk

For more on lessons, see :doc:`lessons`.

/pre-commit (precommit)
~~~~~~~~~~~~~~~~~~~~~~~

Manually run pre-commit checks on the repository. Needs ``pre-commit`` or
``prek`` on your ``PATH``; without either, the command does not exist.

.. code-block:: text

   /pre-commit

.. note::
   Pre-commit checks run automatically after file modifications when
   a ``.pre-commit-config.yaml`` exists. Control with ``GPTME_CHECK=true/false``.

/mcp (mcp)
~~~~~~~~~~

Manage Model Context Protocol (MCP) servers.

.. code-block:: text

   /mcp search <query>        # Search for MCP servers
   /mcp info <name>           # Show info about a server
   /mcp list                  # List loaded servers
   /mcp load <name>           # Load/start an MCP server
   /mcp unload <name>         # Unload/stop an MCP server

Loaded servers can also expose resources, prompts, and roots:

.. code-block:: text

   /mcp resources list <server>          # List a server's resources
   /mcp resources read <server> <uri>    # Read a resource
   /mcp templates list <server>          # List resource templates
   /mcp prompts list <server>            # List a server's prompts
   /mcp prompts get <server> <prompt>    # Get a prompt
   /mcp roots list [server]              # List configured roots
   /mcp roots add <server> <uri> [name]  # Add a root (e.g. file:///path/to/project)
   /mcp roots remove <server> <uri>      # Remove a root

For more on MCP, see :doc:`mcp`.


Tool Shortcuts
--------------

You can execute tool code directly using slash commands with the tool's language tag:

.. code-block:: text

   /shell ls -la              # Execute a shell command
   /ipython 2 + 2             # Execute Python code
   /py print("hello")         # Same as above

This is equivalent to writing a code block:

.. code-block:: markdown

   ```shell
   echo hello
   ```


Keyboard Shortcuts
------------------

These shortcuts work in the interactive prompt:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Shortcut
     - Description
   * - ``Ctrl+X Ctrl+E``
     - Edit the current prompt in your editor (``$EDITOR``)
   * - ``Ctrl+J``
     - Insert a newline without executing (for multi-line input)
   * - ``Ctrl+C``
     - Cancel current input or interrupt running operation
       (the text of a stopped reply stays in the conversation)
   * - ``Ctrl+D``
     - Exit gptme (same as ``/exit``)
   * - ``Tab``
     - Auto-complete commands, paths, and filenames
   * - ``Up/Down``
     - Navigate command history


Command Registration
--------------------

Tools can register custom commands using the ``commands`` parameter in ``ToolSpec``:

.. code-block:: python

   from gptme.tools import ToolSpec
   from gptme.commands import CommandContext

   def my_command(ctx: CommandContext):
       ctx.manager.undo(1, quiet=True)  # Remove the command from log
       print(f"Arguments: {ctx.args}")
       # Optionally yield Message objects

   tool = ToolSpec(
       name="mytool",
       desc="My custom tool",
       commands={
           "mycommand": my_command,
       },
   )

See :doc:`custom_tool` for more on creating tools with commands.
