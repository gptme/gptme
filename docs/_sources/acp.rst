:audience: user

.. _acp:

ACP
===

Use gptme from an editor such as Zed or a JetBrains IDE through the
`Agent Client Protocol (ACP) <https://agentclientprotocol.com/>`_.
Your editor launches gptme as a subprocess and communicates with it over
standard input and output. You can follow the response as it streams,
review tool calls, approve edits, and reopen saved conversations.

Installation
------------

Configure your editor to run ``uvx gptme-acp``. The
`gptme-acp package <https://pypi.org/project/gptme-acp/>`_ installs
``gptme[acp]`` and provides the agent command.

For a persistent installation, run ``pipx install gptme-acp`` and use
``gptme-acp`` as the command with no arguments. If you already have
``gptme[acp]`` installed, use ``gptme-acp`` or ``python -m gptme.acp``
from that environment.

Editor Integration
------------------

**Zed**

Add this entry to your Zed settings, merging it into any existing
``agent_servers`` object. Then start a gptme thread in the Agent Panel.
See `Zed's external agent settings <https://zed.dev/docs/ai/external-agents>`_.

.. code-block:: json

    {
      "agent_servers": {
        "gptme": {
          "type": "custom",
          "command": "uvx",
          "args": ["gptme-acp"]
        }
      }
    }

**JetBrains IDEs**

In `AI Assistant's ACP settings <https://www.jetbrains.com/help/ai-assistant/acp.html>`_,
add gptme to ``agent_servers`` in ``~/.jetbrains/acp.json``. Use the path
to your ``uvx`` executable for ``command`` and ``["gptme-acp"]`` for ``args``.
Select gptme in AI Chat.

Configuration
-------------

Configure your :doc:`provider <providers>` before starting the agent.
gptme reads its :doc:`standard configuration <config>` and the environment
the editor passes to the subprocess. To choose a model and restrict the
built-in tools, for example, put the following in ``~/.config/gptme/config.toml``:

.. code-block:: toml

    [models]
    default = "anthropic/claude-sonnet-4-6"

    [env]
    TOOL_ALLOWLIST = "read,patch,save"

Use ``/tools`` in the chat to see which tools are available. The editor
can also supply :ref:`MCP <mcp>` servers for an individual session.

Tool calls and permissions
--------------------------

The editor receives a separate update for each tool call, with its status
and output. A rejected call is marked as failed and does not run.

- **Default** asks the editor for permission when a tool needs confirmation.
  You can allow or reject the call once, or remember the decision for that
  kind of tool call in the current session.
- **Auto** skips permission prompts. Use it only when you trust the agent
  to run the available tools without asking, including file edits and shell
  commands.

Sessions
--------

Start a new chat for each task. Several chats can share the same workspace
without sharing conversation history. gptme saves conversations on disk,
so you can reopen a thread after restarting the editor.

When you reopen a thread, the editor receives the visible user and assistant
messages in order. The replay excludes hidden messages, system prompts, and
tool output. Cancelling a turn stops further generation and tool calls.
It does not undo changes a tool has already made.

Protocol Methods
----------------

For ACP client developers, the main requests and notifications are:

``initialize``
    Advertises ``loadSession`` and ``sessionCapabilities.list``.

``session/new``
    Creates a fresh conversation in ``cwd`` and returns its session ID.

``session/list``
    Lists active and saved conversations. Pass ``cwd`` to filter by workspace.

``session/load``
    Restores a conversation by ID and replays its history through
    ``session/update`` before responding. Supply the session's MCP servers
    when reopening a saved conversation, just as for ``session/new``.

``session/set_mode``
    Switches between ``default`` and ``auto`` for the session.

``session/prompt``
    Streams assistant text and tool activity through ``session/update``.
    Each ``tool_call`` starts with status ``in_progress``. A
    ``tool_call_update`` with the same ID reports ``completed`` or ``failed``
    and carries the tool's output. The prompt response includes a stop reason.

``session/request_permission``
    Sent by the agent to ask the client to approve or reject a tool call.

``session/cancel``
    Interrupts the current turn. The pending prompt returns ``cancelled``.
    The worker checks for cancellation between tokens, tool calls, and steps.

Troubleshooting
---------------

**The editor cannot start gptme**

    Check that the editor can find ``uvx`` or ``gptme-acp`` on its path.
    Use an absolute path if the editor starts with a different environment
    from your shell.

**The agent starts but does not respond**

    Check the provider credentials available to the editor and inspect the
    agent's standard error for diagnostics. Running ``gptme-acp`` directly
    in a terminal waits for ACP messages on standard input.

**A tool does not run**

    Check ``/tools``, the session's permission decisions, and the workspace's
    file permissions. See :doc:`tools` for individual tool requirements.
