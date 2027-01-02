:audience: user

.. _server:gptme-webui:

Web
===

The gptme web UI (`gptme-webui <https://github.com/gptme/gptme/tree/master/webui>`_)
is the richest way to work with gptme and your :doc:`agents <agents>`: a chat
interface that shows what the agent is doing and what it produced, rather than a
transcript alone.

.. image:: ../media/screenshots/webui.png
   :alt: The gptme web UI showing a conversation with a Python code block and its output
   :width: 100%

Alongside the conversation it renders **artifacts** the agent created, **panels**
that tools declare at runtime (sandboxed iframes and live apps with their own
lifecycle), **browser and computer previews** of what the agent sees, tool
activity, and a branch map of the conversation. You can create and manage
persistent agents from it, and watch a full desktop through the integrated
computer-use view (see :doc:`howto/computer-use`).

An app the agent starts is reachable through the server's authenticated
``/preview/<port>/`` proxy, so live previews work the same whether you run
``gptme-server`` yourself (see :doc:`server`), use the :doc:`app`, or sign in to
:doc:`gptme.ai <cloud>` — hosted instances additionally get each preview on its
own URL. (Originally a `standalone repo <https://github.com/gptme/gptme-webui>`_,
now merged into the main gptme repository.)

Features
--------

- Streaming responses, with tool calls and their output shown inline
- Artifact and panel surfaces: previews of what the agent made and what its tools expose
- Integrated computer-use view
- Create and manage persistent :doc:`agents <agents>`
- Conversation history, search, branching, and export
- Mobile-friendly responsive design and dark mode

On your phone's home screen
---------------------------

The web UI can be installed as an app with its own icon and window. Open it on the
phone and choose *Install app* or *Add to Home screen* in the browser's menu (Chrome)
or the share menu (Safari). Chrome offers this only for pages served over ``https``
or from ``localhost``, so a server on another machine needs a certificate first (see
:doc:`server`). The app needs the server to be reachable; nothing works offline.

Functions sidebar
-----------------

Functions shows a timestamped observation of this conversation's last generation:
registered tools, which were loaded, and which were exposed as native callable
schemas. A registered MCP tool is not necessarily enabled. Disabled entries show
the known reason; dotted MCP names retain their canonical spelling alongside the
provider-safe native alias. Markdown/XML tool formats can use loaded tools without
sending native callable schemas.

Before the first generation, or after a server restart, the palette is unknown.
ACP-backed conversations report observations as unavailable: the subprocess owns
its toolchain, so the server cannot verify it or reuse an earlier in-process palette.
Tool-affecting saved configuration changes mark the previous snapshot stale until
another generation runs; naming and sampling edits do not. Refresh, reconnect,
and periodic updates pick up new observations; a snapshot
is never a live connection or trust check. The panel does not enable tools, connect
MCP servers, or change approval policy. On restricted servers, an explicit server
``--tools`` selection supplies the defaults for new chats. MCP tools must be named
individually in that list: presets, globs and hints do not opt MCP tools into
new-chat defaults. Unrestricted defaults still exclude MCP tools unless selected
for the chat.

Running it
----------

The modern UI is bundled in gptme release packages. Run ``gptme-server`` and
open http://localhost:5700.

Each new chat works in an empty folder of its own, not in your project. To work on a
project, start ``gptme-server`` in its folder, then
click **New folder** under the message box and choose the project before you send the
first message. Any other folder can be entered under **Options → Workspace**.

A server that should start new chats in one folder, such as an agent's workspace,
takes ``gptme-server --default-workspace DIR``. **Options → Workspace** then names
that folder, and there is no **New folder** button.

.. note::

   Release packages ship the modern UI, which ``gptme-server`` serves from
   ``gptme/server/webui-dist``. A source checkout without ``make bundle-webui``
   has no UI to serve: the API keeps working and the browser routes explain how
   to build or point at one. From the repository root, build it with
   ``(cd webui && npm run build) && make bundle-webui``, or set
   ``GPTME_WEBUI_DIR`` to an existing build.

Frontend development
--------------------

See the `gptme-webui README <https://github.com/gptme/gptme/tree/master/webui>`_.
When Vite runs separately on port 5701, allow that development origin:

.. code-block:: bash

    gptme-server --cors-origin 'http://localhost:5701'

.. note::

    **Cross-origin UIs and localhost (Chrome 142+).** When a web UI served from
    another origin connects to a ``gptme-server`` on ``localhost``, recent
    Chromium browsers gate the connection behind a *Local Network Access*
    permission prompt. That check runs *before* CORS headers are evaluated, so
    ``--cors-origin`` is necessary but not sufficient — you must also click
    **Allow**. Serving the UI from the server's own origin (the default) or from
    a local origin such as ``http://localhost:5701`` avoids the prompt.
