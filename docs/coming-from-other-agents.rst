:audience: user

.. _coming-from-other-agents:

Coming from Claude Code, Codex or Cursor
========================================

If your project already has files for another coding agent, gptme uses most of
them as they are. This page lists what happens to each file, and what gptme
does with the commands you may type out of habit.

Files in your project
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Your file
     - What gptme does with it
     - To take it over
   * - ``AGENTS.md``, ``CLAUDE.md``, ``GEMINI.md``,
       ``.github/copilot-instructions.md``, ``.cursorrules``,
       ``.windsurfrules``
     - Read at start into the agent instructions, from your home directory down
       to the workspace. See :ref:`agent-instruction-files`.
     - Nothing to do.
   * - ``@file`` imports inside ``CLAUDE.md`` (such as ``@AGENTS.md``)
     - Kept as written, not resolved. ``AGENTS.md`` itself is read anyway.
     - Nothing to do for ``AGENTS.md``; for other files, copy the text in.
   * - ``.cursor/rules/*.mdc`` with ``alwaysApply: true``
     - In context before the first reply, in every conversation.
     - Nothing to do.
   * - ``.cursor/rules/*.mdc`` with ``globs``
     - Added when the conversation mentions what the globs cover (``*.ts``
       matches "typescript").
     - Nothing to do.
   * - ``.cursor/rules/*.mdc`` with neither (manual rules)
     - Listed by path, not loaded. The assistant can read one when asked.
     - Mention it, or set ``alwaysApply: true``.
   * - ``~/.claude/skills``, ``~/.agents/skills``
     - Used as skills. See :doc:`skills`.
     - Nothing to do.
   * - ``.claude/skills``, ``.agents/skills`` in the project
     - Used as skills (Markdown instructions only; no scripts run on load).
     - Nothing to do.
   * - ``.claude/agents``, ``.codex/rules``, ``.codex/skills``
     - Not used.
     - See :doc:`agents` and :doc:`skills`.
   * - ``.codex/config.toml`` in the project (approval and sandbox settings)
     - Not used. A project cannot change what gptme asks before running
       something.
     - Your own ``~/.config/gptme/config.toml``. See :doc:`config`.
   * - MCP servers in ``~/.claude.json``, ``~/.codex/config.toml``,
       ``~/.cursor/mcp.json``, Claude Desktop
     - Found and offered; each server starts only after you confirm it.
       See :ref:`mcp`.
     - ``/mcp list``, then ``/mcp load NAME``.
   * - Project ``.mcp.json``
     - Offered only if you enabled its servers in your own Claude Code settings.
       The start line says "not loaded" either way, because a server starts only
       after ``/mcp load``.
     - Enable them there, or use ``[mcp]`` in ``gptme.toml``.
   * - Project ``.cursor/mcp.json``
     - Not used.
     - ``[mcp]`` in ``gptme.toml``, which goes through project trust.
   * - Earlier Cursor and Codex conversations
     - Searchable.
     - ``gptme-util chats search --all-agents QUERY``

If two instruction files disagree, gptme does not pick one for you: they are
all in context and the model decides, not always the same way. Remove the
contradiction, or keep the rule in one file.

What you type by habit
----------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Typed
     - In gptme
   * - ``@file``
     - Works the same; Tab completes the name.
   * - ``/compact``, ``/clear``, ``/model``, ``/help``
     - Work. See :doc:`commands`.
   * - ``/mcp``
     - Lists the MCP servers, like ``/mcp list``.
   * - ``/init``
     - gptme already reads the files above. ``gptme-init`` in a shell creates an
       ``AGENTS.md`` for a new project.
   * - ``/resume``
     - Start gptme with ``gptme --resume`` for the last conversation in this
       directory, or ``gptme --name NAME`` for another one.
   * - ``!command``
     - Runs that exact command with the shell tool. The assistant sees the output
       but does not reply until you write something; with ``/shell command`` it
       replies at once. Commands that change something still ask first. Only for
       a single line in the terminal; anything else that starts with ``!`` is
       text.
   * - ``# remember this``
     - Goes to the model as text and is not kept. Put lasting rules in
       ``AGENTS.md``.
   * - Shift+Tab, Esc twice
     - Do nothing.
