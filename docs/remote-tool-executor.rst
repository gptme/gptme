:audience: power-user

Remote tool executor
====================

By default ``gptme-server`` runs the ``shell`` and ``ipython`` tools as
subprocesses (or in-process) with the server's uid, filesystem and environment.
An approved tool call can therefore read anything the server process holds, such
as its bearer token or an LLM proxy key.

The remote tool executor is an opt-in execution boundary: the tools run in a
separate *executor* process, typically in a second container, with its own
environment and without the server's secrets. It is off by default; the CLI and
an unconfigured server behave exactly as before.

Setup
-----

Run the executor where the tools should run, with only the environment the tools
should see::

    python -m gptme.tools.remote_executor \
        --socket /run/gptme-tools/exec.sock \
        --workspace-root /workspace

Point the server (or CLI) at it::

    GPTME_TOOL_EXECUTOR=unix:///run/gptme-tools/exec.sock gptme-server

The server is the client; the executor only listens and never calls back. Share
the socket through a volume mounted into both containers, and mount the workspace
at the **same absolute path** in both, since the server sends its session
workspace path as the command's working directory. The socket is created with
mode ``0600`` (``--mode`` changes it); make sure only the server can reach it.

What runs remotely
------------------

- ``shell``: foreground commands, in a persistent per-conversation shell in the
  executor (working directory and exports persist across calls). The timeout is
  enforced by the executor.
- ``ipython``: cells run in a per-conversation Jupyter kernel in the executor, so
  Python is not evaluated in the server interpreter. The executor needs the
  ``kernel`` extra (``ipykernel``, ``jupyter_client``). Functions the server
  registers for the kernel (for example ``subagent``) are not available there.

Confirmation, the denylist and output formatting stay on the server; only the
approved command or cell crosses the socket. Cancelling a call (Ctrl+C, or an
interrupted server request) closes the connection, and the executor then kills
the running command or interrupts the cell.

Not yet routed through the executor, and therefore still running with the
server's privileges: background shell jobs (refused while the executor is
configured, rather than run locally), browser, tmux, computer use, and the other
tools. The docker and wasmtime sandbox backends for python still take precedence
when configured.

Wire format
-----------

Length-prefixed JSON: a 4-byte big-endian length followed by a UTF-8 JSON object,
one request and one response per connection. The kernel RPC in
``python_kernel`` is a host-to-kernel bridge that carries pickled calls to host
functions, which is the wrong shape to expose across a trust boundary, so it is
not reused.

What this does and does not close
---------------------------------

- It closes: a tool process reading the server's environment or process memory
  (``GPTME_SERVER_TOKEN``, ``LLM_PROXY_API_KEY``, ...) because it shares the
  server's uid, container or ``/proc``.
- It does not address prompt injection that uses the tools legitimately: a tool
  can still do whatever the executor's own environment and workspace allow.
- It does not help if the server process itself is compromised.
- It is not a sandbox. Anyone who can write to the socket can run commands as the
  executor user.
