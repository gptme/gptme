:audience: power-user

.. _mcp:

MCP
===

gptme works as both an MCP **client** (consuming external MCP servers) and an MCP **server** (exposing gptme tools to Claude Desktop, Cursor, and other MCP clients).

Your first server
-----------------

This connects gptme to `DeepWiki <https://deepwiki.com/>`_, a free service that
answers questions about public GitHub repositories. It needs no account and
installs nothing. Run this in a terminal and answer ``y``:

.. code-block:: bash

    gptme-util mcp add --from-url https://mcp.deepwiki.com/mcp

It worked when you see this:

.. code-block:: text

    ✅ Added 'deepwiki' to ~/.config/gptme/config.toml
    ✅ Enabled MCP
    🔌 Testing deepwiki...
    ✅ Connected successfully!
    📋 Available tools (3):

Then ask something that needs it:

.. code-block:: bash

    gptme "Use deepwiki: how does gptme/gptme decide which tools to load?"

gptme shows the question it wants to send and waits for you: press Enter to allow
it. Every new conversation can use the server from now on. DeepWiki is run by
another company and receives those questions, so keep private things out of them.

To take it out again, run ``gptme-util mcp remove deepwiki``. For more servers, see
`Adding and removing servers`_. If you already use some in Claude Code, Codex,
Cursor or Claude Desktop, see `Servers from other MCP clients`_.

Managing MCP Servers
--------------------

Adding and removing servers
~~~~~~~~~~~~~~~~~~~~~~~~~~~

You do not need to edit TOML to connect a server:

.. code-block:: bash

    # By exact registry ID (find one with `gptme-util mcp search <query>`)
    gptme-util mcp add com.microsoft/microsoft-learn-mcp

    # Any HTTP server; `--header NAME` asks for the value without echoing it
    gptme-util mcp add --from-url https://example.com/mcp --header Authorization

    # Remove it again, along with its stored secrets
    gptme-util mcp remove microsoft-learn-mcp

``add`` asks "Add and start <command or URL>?" before changing anything.
Registry packages use only ``npx`` (npm) or ``uvx`` (PyPI), pinned to the
package version declared by the registry; entries without an exact package
version or with another runtime must be configured by hand.

It then writes the server to your user ``config.toml``, enables MCP if needed,
and tests the connection. If user ``config.toml``, ``config.local.toml``, or
operator ``config.runtime.toml`` defaults explicitly disable MCP, it asks
separately before enabling it globally, including trusted project servers in
other workspaces. Declining that prompt preserves the global disable and saves
the new server without starting it, even if the current project enables MCP.
The local name is derived from the ID or URL; pass ``--name`` to choose one.

Some servers need an API key or token, and ``add`` asks for it. You get it from
whoever runs the server, usually in the account settings on their website.
Values you are asked for, and ``--header`` values, are stored in
``~/.config/gptme/credentials.toml``, not in ``config.toml``. They are only sent
to the server definition they were entered for: if you change its URL, command
or non-secret settings, remove and add it again. A server of the same name in a
project's ``gptme.toml`` does not receive them.

Some registry entries need command arguments, or put a secret in the URL.
``add`` refuses those and you configure them by hand.

From the web UI or the server API
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The web UI's server settings (**Global MCP settings**) has an **Add a server**
form for the same flow: enter a registry ID or a URL, review the command or URL
it shows, fill in the values it asks for, then **Add and test**. Typed values
go to the server's ``credentials.toml`` as above. Removing a server in the
editor and saving also deletes its stored values and OAuth token.

Other clients can use the API behind it:

- ``POST /api/v2/user/config/mcp/servers`` with ``registry_id`` or ``url``
  (plus optional ``headers``, ``name``). Without ``confirm: true`` nothing is
  written: the response shows the command or URL and lists ``inputs``. Send the
  answers as ``values`` (keyed by each input's ``key``) with ``confirm: true``
  and the preview's ``preview_id`` to add the server. Confirmation returns
  HTTP 409 with a new preview if the plan changed (including URL variables);
  review that preview and confirm again with its ID. If MCP was disabled on purpose, it is only enabled with
  ``enable: true`` (the preview reports ``enable_needs_confirmation``).
- ``POST /api/v2/user/config/mcp/servers/<name>/test`` connects and lists the
  server's tools. It uses only the user config, never a project's servers.
- ``DELETE /api/v2/user/config/mcp/servers/<name>`` is ``mcp remove``.

Checking servers
~~~~~~~~~~~~~~~~

.. code-block:: bash

    # List all configured MCP servers and check their health
    gptme-util mcp list

    # JSON listing of configured and imported servers (no connection tests)
    gptme-util mcp list --json

    # Test connection to a specific server
    gptme-util mcp test server-name

    # Show detailed information about a server
    gptme-util mcp info server-name

These commands help you verify that your MCP servers are properly configured and accessible.

Configuration
-------------

You can configure MCP in your :ref:`global-config` (``~/.config/gptme/config.toml``) file:

.. code-block:: toml

    [mcp]
    enabled = true
    auto_start = true

    [[mcp.servers]]
    name = "my-server"
    enabled = true
    command = "server-command"
    args = ["--arg1", "--arg2"]
    env = { API_KEY = "your-key" }

    # HTTP MCP Server example
    [[mcp.servers]]
    name = "http-server"
    enabled = true
    url = "https://example.com/mcp"
    headers = { Authorization = "Bearer your-token" }

    # Legacy SSE MCP server example (URL ends in /sse, so SSE is auto-detected)
    [[mcp.servers]]
    name = "sse-server"
    enabled = true
    url = "https://example.com/sse"

HTTP servers use the streamable-HTTP transport by default. A URL whose path ends
in ``/sse`` (the conventional FastMCP SSE endpoint) is connected over the legacy
SSE transport instead. For an SSE endpoint at any other path, set
``transport = "sse"`` explicitly; ``transport`` is ignored for stdio servers.

The same ``[mcp]`` settings are supported in :ref:`project-config`
(``gptme.toml`` in your workspace) and per-conversation configuration.
For example, a project's ``gptme.toml`` can enable its own server:

.. code-block:: toml

    [mcp]
    enabled = true

    [[mcp.servers]]
    name = "project-server"
    command = "server-command"
    args = ["--arg1"]

Servers from all configuration layers are combined. For servers with the same
name, conversation settings take precedence over project settings, which take
precedence over global settings. The winning entry replaces the others whole:
fields from a lower layer's entry are not merged into it. ``gptme-util mcp info``
prints which layer supplied a server (``Source:``) and which layers it
overrides. The ``enabled`` and ``auto_start`` settings follow the same precedence.

A local server starts in the conversation's workspace, so relative paths in
``command`` and ``args`` are relative to it, also when you resume the
conversation from another directory.

Run ``gptme-util mcp list``, ``gptme-util mcp test project-server``, or
``gptme-util mcp info project-server`` from the workspace directory to inspect
and test the merged global and project configuration. Before connecting to a
project-defined server, these commands ask for confirmation and show the target
command or URL (credentials in an HTTP URL — userinfo and query/fragment
parameter values — are redacted). Declining or
supplying no input skips the connection; ``mcp test`` exits unsuccessfully. Connecting to a stdio server runs its configured command,
so approve only project servers you trust.

The ``/mcp load`` confirmation also shows which layer defines the server and the
command (or URL) it would start, with the load's overrides applied. Command
arguments and environment values are masked by the rules in
`What confirmations mask`_; a configured URL keeps its path, with userinfo and query/fragment
values masked. A server that an earlier load added or changed with an override is
labelled as such, not as coming from a config file. If the definition or the
load's override changes between that confirmation and the load, the load is
refused and has to be requested again.

Servers from other MCP clients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you already configured MCP servers in another client, gptme finds them
without any extra setup. It reads:

- **Claude Code**: user-scope servers in ``~/.claude.json`` (or
  ``$CLAUDE_CONFIG_DIR/.claude.json``) and local-scope servers for the current
  workspace. Servers you disabled for the project in Claude Code's ``/mcp`` are
  skipped. Project ``.mcp.json`` servers are discovered only if you enabled them
  in the matching project record in your user-owned ``.claude.json``
  (``enabledMcpjsonServers`` or ``enableAllProjectMcpServers``). This only allows
  discovery; it does not approve starting them in gptme.
  Servers bundled with plugins you installed and enabled at user scope
  (``enabledPlugins`` in ``~/.claude/settings.json``) are listed as
  ``plugin_<plugin>_<server>``. Plugins enabled only by a project's
  ``.claude/settings.json`` are not imported, so a repository cannot add one.
- **Codex**: ``[mcp_servers]`` in ``~/.codex/config.toml`` (or ``$CODEX_HOME``),
  including ``bearer_token_env_var`` and ``env_http_headers``.
- **Cursor**: ``~/.cursor/mcp.json``. ``${workspaceFolder}`` and
  ``${workspaceFolderBasename}`` refer to gptme's workspace. They are not
  expanded in ``command`` (a server using them there is skipped), but they are
  in ``args`` and ``env``: an entry such as
  ``python ${workspaceFolder}/server.py`` runs a file from the workspace, so
  check the ``/mcp load`` confirmation before accepting it.
- **Claude Desktop**: ``claude_desktop_config.json`` in the platform config
  directory.

These servers are **discovered, not started**. They never connect when gptme
starts; they are listed by ``/mcp list`` and ``gptme-util mcp list`` with the
file they came from, and connect only when you load one with
``/mcp load <name>`` (which also works when ``[mcp] enabled = false``) or check
it with ``gptme-util mcp test <name>``. The ``/mcp load`` confirmation shows the
file the server came from and the expanded command and arguments (or the URL's
origin). The preview is for the person approving the load, so values substituted
from the environment are shown: any argument may be what an interpreter or
package runner is asked to run. Credentials in arguments and other environment
values are masked by the rules in `What confirmations mask`_.

Generated Claude plugin paths stay readable before the directories exist.
``gptme-util mcp list --json`` is
the machine-readable form: names, types and sources only, no commands, env,
headers or URLs, and it does not connect. A server defined in gptme's own config
always wins over one with the same name from another client, and gptme's own
MCP server is never imported into itself. Imported entries are kept in memory
only: gptme does not copy them, or any secrets in their ``env`` or
``headers``, into its config or conversation files.

At session start the agent is told the *names* (and source client) of up to 20
imported servers, so it knows it can ``/mcp load`` one on demand. These are
serialized as untrusted JSON metadata in a separate user-role message, not as
system instructions. Entries longer than 512 serialized characters are omitted
rather than renamed; ``/mcp list`` shows the remaining servers. Commands, URLs
and env are never included.

Starting an imported server always takes a person. When the agent asks to load
one, you are asked to approve it, and the load is **refused** when nobody
answers: in non-interactive and ``--no-confirm`` runs, while auto-confirm is
active, over ACP, and in subagents. Typing ``/mcp load <name>`` yourself counts
as approval. ``gptme-util mcp test <name>`` shows the imported source and
command (or redacted HTTP target), then asks before connecting; declining,
pressing Enter or supplying no input does not start it. This requires an
interactive terminal: piped input, even ``y``, cannot approve an imported
connection. To use such a server in unattended runs, define it in gptme's own
config.

Repository ``.mcp.json`` servers require a separate human review of the raw
repository definition before their first load. The review also shows the
expanded launch command. Approval is pinned to the exact definition and its
project directory; changing any definition field requires another review.
A typed ``/mcp load`` or a prior server-client approval cannot skip this review.
An override cannot grant trust to a repository definition: review it without
overrides first. Even after review, every load still needs a person, so stored
trust never enables auto-confirm or unattended execution. That per-load prompt
also defaults to **No** for a repository server: trust covers the definition, not
the scripts or packages it launches, which a ``git pull`` can change.
gptme-server cannot show the repository review, so review the definition in a
terminal before loading the server there. ``gptme-util mcp test``
also asks separately to trust the raw definition, after its terminal-only
connection prompt.

Only the ``.mcp.json`` in the directory named by the nearest matching Claude
Code project record is read. A nested repository file cannot inherit a parent
record's approval. The file must be a regular file of at most 1 MiB; anything else
is ignored. Unapproved, disabled or unsupported project entries do not
hide your same-named user servers. Names must be 1–64 plain ASCII letters,
digits, dots, underscores or hyphens, starting with a letter or digit. Environment
references in repository commands, URLs or headers are rejected rather than
expanded; args and env references are shown at review time. Relative paths run
from the directory supplying the reviewed ``.mcp.json``, including reconnects.
Imported provenance
and secret hiding remain in effect after unloading a server.

Some things do not carry over:

- **Logins.** An HTTP server that another client signed in to with OAuth
  (for example one added with ``claude mcp add --transport http``) goes
  through gptme's own OAuth flow (see *OAuth for HTTP servers* below) the first time it is loaded.
  gptme does not read other clients' stored tokens.
- **claude.ai connectors** (Gmail, Google Drive, ...) belong to your claude.ai
  account rather than a local config file, so they cannot be imported.
- **Cursor project files** (``.cursor/mcp.json``) are not imported. Use a
  ``gptme.toml`` ``[mcp]`` section, which goes through project trust.
- Plugin servers packaged as MCP bundles (``.mcpb``), or that need a plugin
  option (``${user_config.KEY}``), are skipped.
- WebSocket servers and ``headersHelper`` are not supported yet.

Set ``GPTME_MCP_IMPORT`` (environment, or ``MCP_IMPORT`` under ``[env]`` in
``config.toml``) to control this: ``0`` turns importing off, ``1`` (or unset)
imports from every client, and a
comma-separated list such as ``claude-code,codex`` limits it to those clients
(``claude-code``, ``codex``, ``cursor``, ``claude-desktop``).

Note that the per-server ``enabled = false`` setting works the same way for
gptme's own servers: a disabled server does not connect at startup, and
``/mcp load <name>`` starts it on demand.

Management Tool
---------------

gptme includes a powerful MCP management tool that allows you to discover and dynamically load MCP servers during a conversation.

Commands
~~~~~~~~

The ``mcp`` tool provides the following slash-commands:

- ``/mcp search [query]``: Search for MCP servers across registries
- ``/mcp info <server-name>``: Get detailed information about a specific server
- ``/mcp load <server-name>``: Dynamically load an MCP server into the current session
- ``/mcp unload <server-name>``: Unload a previously loaded MCP server
- ``/mcp list``: List all currently configured and loaded MCP servers

When a registry remote needs a manual URL or HTTP headers, use its full
registry ID (for example, ``io.github.example/server``) with the JSON load
override. Provide each required header that has no applicable default. Header
names are matched case-insensitively, with explicit entries taking precedence.
A URL that fills a registry hostname template may inherit static headers
explicitly marked non-secret. Credential and variable-derived headers are not
carried to a new origin. A URL outside the registered origin or hostname template
inherits no headers. Use a standalone name for an independent URL, including
when repointing an already loaded registry entry to another origin.

It also exposes ``/mcp resources list|read``, ``/mcp templates list``,
``/mcp prompts list|get``, and ``/mcp roots list|add|remove``.

Once loaded, the server's tools will be available as ``<server-name>.<tool-name>`` in the conversation.

Configuration Options
~~~~~~~~~~~~~~~~~~~~~

- ``enabled``: Enable/disable MCP support globally
- ``auto_start``: Automatically start MCP servers when needed
- ``servers``: List of MCP server configurations

  - ``name``: Unique identifier for the server
  - ``enabled``: Enable/disable individual server
  - ``command``: Command to start the server (for stdio servers)
  - ``args``: List of command-line arguments (for stdio servers)
  - ``url``: HTTP endpoint URL (for HTTP servers)
  - ``headers``: HTTP headers dictionary (for HTTP servers)
  - ``transport``: ``"sse"`` to force the legacy SSE transport for an HTTP server (auto-detected for URLs ending in ``/sse``); otherwise streamable HTTP is used
  - ``env``: Environment variables for the server

OAuth for HTTP servers
~~~~~~~~~~~~~~~~~~~~~~

Some HTTP servers gate access with OAuth instead of a static token. When such a
server answers ``401`` with a ``resource_metadata`` challenge, gptme runs the MCP
authorization-code flow (PKCE) against the authorization server it advertises,
including dynamic client registration and token refresh:

- the authorization URL is printed and opened in a browser when one is available,
- the redirect is captured on a loopback port (``127.0.0.1``), as RFC 8252
  requires for native clients; later sessions reuse the registered port, or
  register again when it is taken,
- the issued token and client registration are cached per server under
  ``mcp-oauth/`` in the config directory, in a ``0600`` file,
- an expired token is renewed without the browser, also in a later session and in
  one that cannot open a browser, for as long as the server accepts the refresh,
- a read-only cache (a read-only mount, or a folder this user cannot write) still
  serves a valid token; renewing one there fails with an error naming the folder,
  before the refresh token is spent,
- a cache file that briefly fails to read (a disk or network-mount error) is read
  again; if it keeps failing, the request fails with an error saying so, and the
  cache is left unchanged instead of starting a new sign-in. This does not mean
  its tokens are still valid: once the file is readable, the next request reuses
  a newer sign-in saved by another session, or asks for a new one if needed.

An ``Authorization`` value in ``[mcp.servers.headers]`` always wins over the
flow, so existing static-token setups keep working unchanged. Set
``GPTME_MCP_OAUTH=0`` to disable the flow entirely.

A session that cannot open a browser (server mode, CI) fails with an actionable
error instead of waiting for a redirect: authorize once interactively to fill the
cache, or keep using static headers.

Sessions sharing the cache sign in and renew one at a time. A session that needs
to renew while another one waits for approval in the browser waits at most 60
seconds, then fails with an error naming the other session's process ID: approve
or cancel that sign-in, then try again, and the waiting session uses the new
sign-in. A session whose token still works never waits for another session.
Requests of one session to the same server still go one at a time; a request
queued behind a slow tool call waits for it, and that time is not counted.

Limit: a token is renewed only at the endpoint recorded when it was issued. If a
sign-in server answers its token endpoint with a redirect, that recorded address never
matches, so you sign in again each session (nothing is sent elsewhere).
A cache whose recorded endpoint is damaged or was edited by hand into something
other than an ``http(s)://`` address is treated the same way: gptme logs a warning,
never sends the refresh token, and signs you in again, which records the endpoint anew.

Some servers do not support dynamic client registration and expect an OAuth app
you create in their developer settings. Register it with the redirect URI
``http://127.0.0.1:<port>/callback``, then configure it on the server:

.. code-block:: toml

    [[mcp.servers]]
    name = "example"
    url = "https://mcp.example.com/mcp"
    oauth_client_id = "your-client-id"
    oauth_redirect_port = 33418
    # Optional, for confidential clients (user config only):
    oauth_client_secret_env = "EXAMPLE_OAUTH_CLIENT_SECRET"

gptme then uses that client instead of registering one. Cached access and refresh
tokens work even when another session holds the redirect port; opening the browser
for a new authorization requires that port to be free.

For confidential clients, put the server definition in your **user config**. The
URL, command, arguments, non-secret environment/header values, client id, redirect
port and secret variable name must match that user entry before gptme reads the
variable. A project or conversation definition cannot independently choose a
process environment variable to transmit. The client secret is never cached on
disk. Static-client tokens use a separate cache from dynamically registered
clients, so removing ``oauth_client_id`` returns to dynamic registration.

Large tool results
~~~~~~~~~~~~~~~~~~

A tool result longer than 100,000 characters (about 25k tokens) is cut to its head and tail
before it reaches the model. When a conversation directory is active, the full text is saved
under ``tool-outputs/`` and the omission marker names the file. Set
``GPTME_MCP_MAX_OUTPUT_CHARS`` to change the limit. The limit counts the kept content; the
omission notice and file path are added on top of it.

MCP Server Examples
-------------------

The package examples below use ``<version>`` as a placeholder, not a recommended
release. Replace it with an exact version you have reviewed before running them.
For an ``npx`` package, ``npm view <package> versions`` lists the published ones; for a
``uvx`` package, look them up on `PyPI <https://pypi.org/>`_;
see `Pinning and updating servers`_ for the limits of this protection.

SQLite Server
~~~~~~~~~~~~~

The SQLite server provides database interaction and business intelligence capabilities through SQLite. It enables running SQL queries, analyzing business data, and automatically generating business insight memos:

.. code-block:: toml

    [[mcp.servers]]
    name = "sqlite"
    enabled = true
    command = "uvx"
    args = [
        "--with", "mcp<2",
        "mcp-server-sqlite==<version>",
        "--db-path",
        "/path/to/sqlitemcp-store.sqlite"
    ]

``--with "mcp<2"`` is needed because the last release of this server
(2025.4.25) does not start with version 2 of the MCP library, which ``uvx`` would
otherwise install.

The server provides these core tools:

Query Tools:

- ``read_query``: Execute SELECT queries to read data
- ``write_query``: Execute INSERT, UPDATE, or DELETE queries
- ``create_table``: Create new tables in the database

Schema Tools:

- ``list_tables``: Get a list of all tables
- ``describe_table``: View schema information for a specific table

Analysis Tools:

- ``append_insight``: Add business insights to the memo resource

Resources:

- ``memo://insights``: A continuously updated business insights memo

The server also includes a demonstration prompt ``mcp-demo`` that guides users through database operations and analysis.

Chrome DevTools Server
~~~~~~~~~~~~~~~~~~~~~~

The `Chrome DevTools MCP server <https://github.com/ChromeDevTools/chrome-devtools-mcp>`_ exposes Chrome DevTools Protocol capabilities — DOM inspection, network traffic analysis, JavaScript console, performance profiling, and Lighthouse audits — directly as MCP tools.

Requires Node.js and ``npx``.

.. code-block:: toml

    [[mcp.servers]]
    name = "chrome-devtools"
    enabled = true
    command = "npx"
    args = ["-y", "chrome-devtools-mcp@<version>"]

The server provides tools across several categories:

- **Navigation**: ``navigate_page``, ``new_page``, ``close_page``, ``select_page``
- **Inspection**: ``take_snapshot``, ``take_screenshot``, ``evaluate_script``
- **Network**: ``list_network_requests``, ``get_network_request``
- **Console**: ``list_console_messages``, ``get_console_message``
- **Performance**: ``performance_analyze_insight``, ``lighthouse_audit``
- **Automation**: ``click``, ``type_text``, ``fill_form``, ``hover``, ``drag``

Useful flags:

- ``--headless`` — run without a visible window (server environments)
- ``--isolated`` — clean browser state per session
- ``--slim`` — navigation and screenshots only (lightweight)

For example, to run headless with an isolated browser profile:

.. code-block:: toml

    [[mcp.servers]]
    name = "chrome-devtools"
    enabled = true
    command = "npx"
    args = ["-y", "chrome-devtools-mcp@<version>", "--headless", "--isolated"]

Kling AI Server (remote, OAuth)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Kling AI <https://kling.ai/>`_ runs an official remote MCP server for its video and
image generation (Official MCP Registry ID: ``io.github.klingai-dev/kling-ai``). It is a
streamable-HTTP server protected by OAuth 2.1, so it needs no local install and no static
API key:

.. code-block:: toml

    [[mcp.servers]]
    name = "kling"
    enabled = true
    url = "https://kling.ai/mcp/plugin"

An unauthenticated request to this endpoint returns ``401`` with a ``resource_metadata``
challenge, which starts the flow described in `OAuth for HTTP servers`_ above: on first
use gptme prints the authorization URL (and opens it in a browser when it can), you sign in
to your Kling account, and the token is cached for later sessions. Run the first
connection from an interactive session, then check it with ``gptme-util mcp test kling``.

Do not set an ``Authorization`` header for this server, since a header overrides the OAuth
flow. Generation uses your Kling account's credits. Kling also publishes a
`Claude plugin with a SKILL.md pack <https://github.com/klingai-tech/claude-plugin>`_ and a
`setup guide <https://kling.ai/app/mcp/guide>`_; see :doc:`skills` for how gptme loads skills.

Running MCP Servers
-------------------

Each server provides its own set of tools that become available to the assistant.

MCP servers can be run in several ways:

- Using package managers like ``npx``, ``uvx``, or ``pipx`` for convenient installation and execution
- Running from source or pre-built binaries
- Using Docker containers

.. warning::
    Be cautious when using MCP servers from unknown sources, as they run with the same privileges as your user.

You can find a list of available MCP servers in the `example servers <https://modelcontextprotocol.io/examples>`_ and MCP directories like `MCP.so <https://mcp.so/>`_.

Pinning and updating servers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``npx``, ``uvx``, ``uv tool run``, ``pipx run``, ``pnpm dlx``, and ``docker run``
(or ``podman``/``nerdctl``) install a package or image into a local cache when it
is first needed, and may refresh that cache later. An unversioned or ``@latest``
spec, an empty cache, or a re-pulled tag can bring in a newer release, which then
runs with your user's privileges. Review the source and release before allowing
it to execute; pinning does not protect against a release that is already unsafe.

Pin an exact version in hand-written entries, and update it deliberately. The
examples below are placeholders, not recommendations: replace ``<version>`` and
``<digest>`` with a release you have reviewed.

.. code-block:: toml

    [[mcp.servers]]
    name = "sqlite"
    command = "uvx"
    args = ["--with", "mcp<2", "mcp-server-sqlite==<version>", "--db-path", "/path/to/store.sqlite"]

    [[mcp.servers]]
    name = "chrome-devtools"
    command = "npx"
    args = ["-y", "chrome-devtools-mcp@<version>"]

    [[mcp.servers]]
    name = "tool"
    command = "docker"
    args = ["run", "-i", "--rm", "ghcr.io/example/server@sha256:<digest>"]

An exact top-level version (``==1.2.3`` or ``@1.2.3``) pins only the package you
name. Its transitive dependencies are not locked, and an exact version does not
guarantee trust or reproducibility. Docker tags are mutable, even version-like
ones; only a full ``@sha256:`` digest is immutable. Git sources should name a full
commit hash, not a branch.

``gptme-doctor`` checks stdio servers launched with ``npx``, ``uvx``,
``uv tool run``, ``pipx run``, ``pnpm dlx``, or ``docker``/``podman``/``nerdctl``
``run`` or ``create``. It warns about unpinned launches: ``@latest``, no version,
ranges such as ``^1.2`` or ``>=``, branch refs, and all image tags (including
numeric tags). The check is offline and best-effort: only known options before
the server command are parsed; server arguments are not launcher options.
Other recognized launcher syntax gets a warning that the launch cannot be
verified. Local package inputs and requirements files are not verified either.
Ordinary local binaries, ``python -m``, HTTP servers, and recognized local-project
``run`` commands (``uv run``, ``npm run``, ``pnpm run``, ``yarn run``, ``bun run``)
are out of scope and are not checked. For ``uv run``, this exemption requires a
direct local command operand; remote script URLs and options after ``run`` remain
unverified and warn. Project dependencies, lockfiles and inline script metadata
are not inspected; no warning for these commands does not establish that their
dependencies are pinned.

``gptme-util mcp add`` pins registry packages to the version the registry declares.
The examples elsewhere on this page use the same ``<version>`` placeholders; pin
them before use.

Pinning stabilizes explicit source selection; review updates deliberately and
use a lockfile or a reviewed immutable environment when you need dependency
reproducibility. The diagnostic never starts a server and changes no MCP
approval policy. Server output is still untrusted input; see :doc:`security`.

What confirmations mask
-----------------------

This is the reference for which arguments and environment values the ``/mcp load``
confirmation hides. As a rule, a value that could be code about to run is shown, even
if it may also be a secret. ``gptme-util mcp list``, ``test`` and ``info`` do not follow
these rules: they show the arguments of a configured server as they are.

Arguments
~~~~~~~~~

In the arguments it masks only credentials: the
value of a credential flag, the value in a whole argument such as
``API_KEY=...`` or ``Authorization: ...``, the password fields of a connection
string (see below), and URL userinfo and credential-named query parameters.

Without a space after the colon, a ``name:value`` argument is
masked only if the last word of the name is such a word or ``auth``, so the tag
of an image like ``vault-token-mcp:2.1.0`` stays visible.

A credential flag has a word such as ``token``, ``key``,
``secret``, ``password``, ``cookie`` or ``authorization`` in its name, or ends
in ``auth`` (``--github-token x``, ``--openai-api-key=x``, ``--basic-auth x``).
It also does not end in a word such as ``file``, ``path``, ``command``,
``script``, ``process``, ``stdin`` or ``id``, and does not start with ``no``,
``skip``, ``disable``, ``require``, ``use``, ``enable``, ``without``,
``allow``, ``with`` or ``ask``. ``auth`` anywhere else does not count
(``--auth-hook`` is shown). Words are matched whole, so fused names count only
if gptme lists them (``--apitoken``, ``--secretkey``, ``--dbpassword``).

Nothing else inside a longer argument is masked, and neither is the command
itself, the operand of a code flag such as ``-c`` or ``-e``, or a value that
starts with ``-`` or contains whitespace (other than after ``Bearer``,
``Basic`` or ``Token``), a backtick or one of ``( ) ; { } | & $ < >``. A
``-D`` system property is masked only in its ``-Dname=value`` form. A
``NAME=value`` argument is masked if any word of the name is a credential word
or ``auth`` (``AUTH_HEADER=...``), unless the last word says the value is
something else (``TOKEN_COMMAND``; not ``url``, ``uri`` or ``header``). An
upper-case name whose last word ends in ``PASSWORD``, ``PASSWD``, ``TOKEN`` or
``SECRET`` also counts (``PGPASSWORD=...``), as do a few short ones such as
``DBPASS``.

A private key is masked only as the value of such a flag or name: on
its own, or under any other name, it is shown, since a key block has room for
text that is not part of the key. The preview can therefore show a secret rather than hide code.

Environment values
~~~~~~~~~~~~~~~~~~

Environment settings
that make a process load or execute code, such as ``NODE_OPTIONS``,
``JAVA_TOOL_OPTIONS``, ``PYTHONPATH``, ``BASH_ENV``, ``LD_*``, ``DYLD_*`` and
askpass programs, are never masked, including any credentials inside them,
whether they are set in ``env`` or as a ``NAME=value`` argument.

Package sources
(``NPM_CONFIG_REGISTRY``, ``UV_INDEX``, ``UV_DEFAULT_INDEX``, ``UV_INDEX_URL``,
``UV_EXTRA_INDEX_URL``, ``UV_FIND_LINKS``, ``PIP_INDEX_URL``,
``PIP_EXTRA_INDEX_URL``, ``PIP_FIND_LINKS``, ``BUN_CONFIG_REGISTRY``,
``YARN_NPM_REGISTRY_SERVER``) are shown
with only URL userinfo and credential-named query parameters masked.

Other
``env`` values are hidden unless they may be code by the same rule as above,
they are the workspace path or a path below it (then shown even under
credential-like names) or the load overrides ``env``. A credential-like name
whose last word says the value is something else, as for flags
(``TOKEN_COMMAND``, ``KEY_FILE``, ``API_KEY_HELPER``), is shown too, except when
that word is ``url``, ``uri`` or ``header``, whose value can be the secret
itself.

Private keys and connection strings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two secret shapes are recognised before these ``env`` rules, but never in a
code-loading or package-source key:

- **Private keys.** Under a credential-like name, a value that consists only of
  well-formed PEM blocks (the ``-----BEGIN`` line, optional ``Proc-Type`` and
  ``DEK-Info`` lines, base64 lines and the matching ``-----END`` line; newlines
  may be written as a literal ``\n``) is hidden. If the last word says the value
  is something else (``KEY_FILE``, ``GOOGLE_APPLICATION_CREDENTIALS``), it is
  hidden only if it parses as a private key, and it is always shown if that word
  says the value is run (``TOKEN_COMMAND``, ``AUTH_HOOK``, ``AUTH_PLUGIN``).
- **Connection strings.** The value of a ``password``, ``sslpassword``, ``pwd``,
  ``accountkey``, ``sharedaccesskey``, ``secret`` or ``token`` field is masked,
  under a credential-like name or a key with a word such as ``DSN``,
  ``CONNECTION`` or ``DB``, unless the last word says the value is something
  else. The whole value has to be ``name=value`` fields, separated either by
  ``;`` (``Server=db;Password=...``) or by spaces (``host=db password=...``),
  with no newline, backtick or one of ``| & $ ( ) < >``. A quoted or braced
  password is shown if it may be code: if it holds a character other than
  letters, digits and ``. _ - + / = @ : ! % ^ * ~ # , ? [ ]`` (spaces are allowed
  inside quotes, ``,`` is not allowed inside braces). A single word is also
  shown if it starts with ``-`` or looks like a path a shell would run: it
  starts with ``./``, ``/`` or ``~/`` (``password="./run.sh"``), except an
  absolute value holding ``+`` or ``=``, which is taken as base64.
  ``password="abc/def"`` and ``password="secret.txt"`` are masked. A quoted
  value with several words is shown if any word starts with ``-``, contains a
  ``/`` or ends in a short file extension (``password="sh evil.sh"``); other
  passphrases are masked (``password="sek rit"``). With ``;``, an unquoted
  password is masked whatever characters it holds (``Password=p#ss,word``) and
  shown if it contains whitespace. Quotes in any other field leave the whole
  string visible, password included, if they hold anything outside that set
  (``Server="it's";Password=...``); ``Server="my db";Password=...`` is masked.

An argument that is a connection string as a whole is masked too, whatever its
name, unless the name says the value is run or it is the operand of a code flag.
``password=x ./run.sh`` is not a connection string: it may be a command line, so
all of it is shown.

Cleaning old conversation snapshots
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Older versions copied the global MCP servers, credentials included, into each
conversation's ``config.toml``. Current versions no longer do this and clean a
conversation when it is saved, but a conversation you never reopen keeps its old
copy. ``strip-secrets`` cleans those on request:

.. code-block:: bash

    # Preview: names the files, servers and key names; prints no values, writes nothing
    gptme-util mcp strip-secrets ~/.local/share/gptme/logs

    # Write the changes
    gptme-util mcp strip-secrets --apply ~/.local/share/gptme/logs

You must name the directories to clean; it never runs on its own. Each
directory is a folder of conversations or one conversation. It reads, but never
changes, your user and project config and starts no MCP server. Servers in
``config.local.toml`` or ``config.runtime.toml`` count as globals too, since the
user config is loaded with those layers merged.

A server is cleaned only if it matches a server in your *current* user or
project config by name, command, arguments, URL, transport and non-secret
settings. A row that only repeats the global server is removed, so the global
definition applies from then on. A row whose ``enabled`` differs from the global
server stays, with its secret env/header values dropped. Other settings and the
rest of the file are left as they are.

Servers that hold credentials but do not match are listed and left alone: a
server only that conversation has, or one whose global definition has since
changed or been removed. A stored credential cannot be told apart from an
intentional one, so decide those yourself.

Running it again changes nothing. A file that is edited while the command runs is
skipped, not overwritten. A symlinked conversation subdirectory or
``config.toml`` inside a named directory is skipped, so a link cannot redirect a
write outside the directories you named; the output names what was skipped. A
directory you name yourself is resolved as given. Your user config is refused
even if you name its directory. A UTF-8 byte order mark is accepted and kept.

A file the command cannot read or check is reported as ``unverified``: it is not
UTF-8, its TOML does not parse, its ``chat.workspace`` cannot be resolved, its
project config fails to load (including a ``gptme.toml`` that exists but cannot be
read), or a directory you named cannot be listed. Such a file may still hold credentials, so the
command exits non-zero for it, as it does when a planned write fails or a file
changed during the run. Skipped symlinks and servers left alone do not change the
exit code, so read the summary too. Stop gptme first, and pause any tool that syncs the
directory: an older synced copy can bring the removed values back, and removing
a row changes which server the conversation starts.

Only env and header values whose names look like secrets are recognised.
Credentials in ``args``, in a URL or in a conversation's own ``[env]`` table are
not looked at and not reported.

It covers the files under the directories you name. It does not touch backups,
sync history or other machines. Revoke any credential that may have been
exposed, whether or not you clean up.

gptme as an MCP Server
-----------------------

gptme can expose its own tools (shell, Python REPL, file read/save, browser, etc.) as an MCP server so that Claude Desktop, Cursor, and other MCP clients can use them directly.

Quick start for Claude Desktop — add to ``claude_desktop_config.json`` (``~/Library/Application Support/Claude/`` on macOS, ``%APPDATA%\Claude`` on Windows):

.. code-block:: json

    {
      "mcpServers": {
        "gptme": {
          "command": "gptme-mcp-server",
          "args": ["--tools", "shell,ipython,save,read"]
        }
      }
    }

Then restart Claude Desktop. The ``shell``, ``ipython``, ``save``, and ``read`` tools will appear in Claude's tool menu.

Running the server manually:

.. code-block:: bash

    # Standalone entrypoint (recommended for Claude Desktop)
    gptme-mcp-server --tools shell,ipython,save,read

    # Or via gptme-util (equivalent)
    gptme-util mcp serve --tools shell,ipython,save,read

Options:

- ``--profile``: Tool preset. ``default`` exposes ``shell,ipython,save,append,read``, which suits clients without a shell such as Claude Desktop. ``agent`` exposes ``ask_model,search_chats`` for coding agents (Claude Code, Codex, Cursor), which already have their own shell and file tools; see below.

- ``--tools``: Comma-separated tool names to expose; overrides ``--profile``. ``subagent`` and ``mcp`` are always excluded.

- ``--workspace DIR``: Working directory for all tool operations (default: current directory).

- ``--log-level``: Log level sent to stderr (``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``).

**Registering it in a client.** ``gptme-util mcp install`` adds the server to Claude Code, Codex,
Cursor or Claude Desktop, with an absolute path so that GUI clients find it:

.. code-block:: bash

    gptme-util mcp install --client claude-code
    gptme-util mcp install --client codex --client cursor

Coding agents get the ``agent`` profile described below and Claude Desktop the default tools; pass
``--tools`` to choose others. For Claude Code the server is registered for all projects and can be
turned off per project in ``/mcp``; use ``--scope local`` for the current project only. Running the
command again updates the executable but keeps the existing tool/profile selection unless you
pass ``--tools`` explicitly. ``gptme-util mcp uninstall --client ...`` removes it. Only a server
named ``gptme`` that runs gptme is changed. If you added server arguments such as ``--workspace``
or ``--log-level``, or launcher options such as ``--with``, ``--python`` or a pinned package
version, install refuses to overwrite them; update that entry in the client's configuration instead.
Other entry fields are preserved. Restart Claude Desktop to pick up a change.

**For coding agents.** Claude Code, Codex and Cursor already have a shell and file tools, so
the default set would only add a second shell that bypasses the host's permission rules. Use the
``agent`` profile instead, which exposes things they cannot do (``mcp install`` does this for you):

.. code-block:: bash

    claude mcp add gptme -- gptme-mcp-server --profile agent

- ``ask_model``: run one prompt through any model gptme is configured for (``model`` as
  ``provider/model``) and return the answer, for a second opinion, a cross-check or cheap fan-out.
  The model has no tools and cannot see your files, and the prompt is sent to that provider.
  Bounded: prompt up to 100,000 characters, ``max_tokens`` up to 8,000 (default 2,000),
  ``timeout`` up to 600 s (default 120 s), answer truncated at 20,000 characters with the model's
  reasoning left out, and at most 4 timed-out calls still running in the background.
  A reasoning model spends ``max_tokens`` on thinking too, so keep the default even when you want
  a one-word answer; a small cap can leave no room for the answer. Asking costs a round trip, so it
  pays off when the other model is the point (a different family, a local or custom model), not for
  a decision the calling agent can make itself. The prompt must carry everything the model needs,
  so for decisions that need files, tools or follow-up, use your client's own subagent instead.
- ``search_chats``: search past gptme conversation logs and return the matching excerpts. Bounded:
  up to 20 conversations, output truncated at 20,000 characters. The scan goes newest first and stops
  after 30 s, returning what it found and saying that older conversations were not searched.

The server is **session-backed**: one persistent gptme session per MCP connection, so the bash shell
retains state, the Python REPL keeps variables, and file operations share a consistent working directory
across multiple tool calls.
