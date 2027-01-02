:audience: user

.. _acp:

ACP
===

The `Agent Client Protocol (ACP) <https://agentclientprotocol.com/>`_
connects a **client** that sends prompts and displays results to an
**agent** that runs the model and tools. A client can be a terminal UI,
an editor, or a script. See the `directory of ACP clients
<https://agentclientprotocol.com/get-started/clients>`_ for examples.

gptme can play either role. Launch ``gptme-acp`` from a client to stream
replies, review tool calls, approve edits, and reopen conversations.
To drive an agent from your own application, see `Use gptme as a Python client`_.

Run gptme as an agent
---------------------

Configure your client to run ``uvx gptme-acp``. If it takes separate
settings, use ``uvx`` as the command and ``gptme-acp`` as its sole argument.
The client starts a subprocess and communicates over standard input and
output. The
`gptme-acp package <https://pypi.org/project/gptme-acp/>`_ installs
``gptme[acp]`` and provides the agent command.

For a persistent installation, run ``pipx install gptme-acp`` and use
``gptme-acp`` as the command with no arguments. If you already have
``gptme[acp]`` installed, use ``gptme-acp`` or ``python -m gptme.acp``
from that environment.

Editor examples
---------------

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
the client passes to the subprocess. To choose a model and restrict the
built-in tools, for example, put the following in ``~/.config/gptme/config.toml``:

.. code-block:: toml

    [models]
    default = "anthropic/claude-sonnet-4-6"

    [env]
    TOOL_ALLOWLIST = "read,patch,save"

Use ``/tools`` in the chat to see which tools are available. The client
can also supply :ref:`MCP <mcp>` servers for an individual session.

Tool calls and permissions
--------------------------

The client receives a separate update for each tool call, with its status
and output. A rejected call is marked as failed and does not run.

- **Default** asks the client for permission when a tool needs confirmation.
  You can allow or reject the call once, or remember the decision for that
  kind of tool call in the current session, for example all file edits. For an
  MCP tool, or another tool without such a kind, the decision is remembered for
  that tool only. The question contains what
  will run or be written, the file's name, and a warning when the call looks risky
  (see :doc:`security`).
- **Auto** skips permission prompts. Use it only when you trust the agent
  to run the available tools without asking, including file edits and shell
  commands.

Sessions
--------

Start a new chat for each task. Several chats can share the same workspace
without sharing conversation history. gptme saves conversations on disk,
so you can reopen a thread after restarting the client.

When you reopen a thread, the client receives the visible user and assistant
messages in order. The replay excludes hidden messages, system prompts, and
tool output. Cancelling a turn stops further generation and tool calls.
It does not undo changes a tool has already made. Your next message continues
the same conversation. If the stopped command is still running, gptme waits
for it to end first.

Long chats are compacted as in the terminal: gptme summarizes older messages
when the chat gets close to the model's context window. Checks that you have
turned on, such as pre-commit, run at the end of each turn. If they fail, the
chat shows the output and the model gets to fix it.

Use gptme as a Python client
----------------------------

Install ``gptme[acp]`` in your Python environment and configure your model
in ``~/.config/gptme/config.toml``. The SDK passes a limited environment
to the subprocess. To forward specific variables such as a provider API
key, use the client's ``env`` dictionary.

This script starts
``gptme-acp`` in the current directory, sends a prompt, and prints the
reply as it arrives. Send another prompt with the same session ID to
continue the conversation.

.. code-block:: python

    import asyncio
    from pathlib import Path

    from gptme.acp import GptmeAcpClient


    def on_update(session_id, update):
        if update.session_update == "agent_message_chunk":
            print(getattr(update.content, "text", ""), end="", flush=True)


    async def main():
        async with GptmeAcpClient(
            workspace=Path.cwd(), on_update=on_update, auto_confirm=False
        ) as client:
            session_id = await client.new_session()
            await client.prompt(session_id, "What is a Python context manager?")


    asyncio.run(main())

To launch another ACP agent, pass its executable as ``command`` and its
arguments as ``extra_args``, for example ``command="opencode", extra_args=["acp"]``.
The agent manages its own models, tools, and saved sessions.

.. warning::

    Only launch agents you trust. The built-in Python client automatically
    approves permission requests by default. The example sets
    ``auto_confirm=False`` to decline them. This does not sandbox the
    subprocess or restrict the client's file read and write callbacks.
    For interactive approval, pass a ``client_factory`` that supplies your
    own ``request_permission`` and ``session_update`` handlers.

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
    The session stays usable: the next ``session/prompt`` continues it with the
    same folder, MCP servers, mode, and remembered permissions.

Troubleshooting
---------------

**The client cannot start gptme**

    Check that the client can find ``uvx`` or ``gptme-acp`` on its path.
    Use an absolute path if the client starts with a different environment
    from your shell.

**The agent starts but does not respond**

    Check that provider credentials reach the agent subprocess. If your
    Python client reads the key from the environment, pass it to the agent
    through the client's ``env`` dictionary. Inspect the agent's standard error
    for diagnostics. Running ``gptme-acp`` directly in a terminal waits for ACP
    messages on standard input.

**A tool does not run**

    Check ``/tools``, the session's permission decisions, and the workspace's
    file permissions. See :doc:`tools` for individual tool requirements.
