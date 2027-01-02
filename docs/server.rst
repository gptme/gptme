:audience: power-user

Server
======

``gptme-server`` serves the :doc:`web UI <webui>` and the REST API. This page covers
running and hosting it; see :doc:`webui` for the interfaces it serves.

Installation
------------

To use gptme's server capabilities, install with server extras:

.. code-block:: bash

    # --force also adds the extra to an existing install
    pipx install --force 'gptme[server]'

Start the server, then open http://localhost:5700:

.. code-block:: bash

    gptme-server

The server and modern web UI share one origin by default, so no separate
frontend process or CORS configuration is required.

For more CLI options, see the :doc:`CLI reference <cli/gptme-server>`.

A2A behind an authenticated proxy
---------------------------------

The Agent2Agent card is at ``/.well-known/agent-card.json`` and JSON-RPC
``SendMessage`` / ``GetTask`` at ``/api/a2a``. That endpoint needs the same
bearer authentication as the rest of the server API, with peer-header trust on
or off. ``X-A2A-Peer-Grant-Id`` and ``X-A2A-Owner`` only say who the caller is;
they do not replace the bearer token.

The proxy must route peer traffic only to ``/api/a2a`` and
``/.well-known/*``. Never route a peer to ``/api/v2/*`` or any other server
route: a peer that reaches ``/api/v2/*`` with the owner token has full owner
power, including approving its own tools.

For an isolated ingress that authenticates peers, overwrites their headers,
and prevents direct access to the server, operators may explicitly enable:

* ``GPTME_A2A_PUBLIC_URL=https://host/api/v1/instances/<id>``: explicit public
  base URL for card discovery. When set, the card advertises
  ``<that>/api/a2a`` and ignores the request origin, WSGI mount and
  ``X-Forwarded-Prefix``. Operators behind a TLS-terminating proxy should set
  this rather than relying on forwarded headers, which are not trusted for the
  origin. Startup validation requires ``https`` (``http`` is allowed only for
  loopback hosts), no query or fragment, and no ``.``/``..`` path segments.
* ``GPTME_TRUST_PROXY_HEADERS=true``: use ``X-Forwarded-Prefix`` for card
  discovery. It must match ``/api/v1/instances/<id>`` with one ASCII
  alphanumeric/underscore/hyphen ID segment. Invalid or conflicting mounts
  return HTTP 400. Genuine WSGI ``SCRIPT_NAME`` mounts work independently.
  This does not enable forwarded-host or forwarded-protocol trust.
* ``GPTME_A2A_TRUST_PEER_HEADERS=true``: trust the proxy's
  ``X-A2A-Peer-Grant-Id`` (1–128 ASCII alphanumeric/underscore/hyphen
  characters). A peer can read/resume only its own tasks. Requests without a
  valid peer grant must carry the explicit owner identity header
  ``X-A2A-Owner``: set to ``1`` by default, or to the value of
  ``GPTME_A2A_OWNER_TOKEN`` when that variable is configured. A request with
  neither identity, both identities, a malformed peer grant, or an invalid
  owner marker is rejected instead of falling back to owner access. The proxy
  must strip both ``X-A2A-Peer-Grant-Id`` and ``X-A2A-Owner`` from
  client-supplied headers, set the peer grant on peer requests, and set the
  owner marker/credential on owner requests. Owner authorization does not
  reassign a peer-owned task: resuming that task through A2A still acquires
  capacity against its original grant, including when the owner resumes it.
* ``GPTME_A2A_OWNER_TOKEN``: optional separate owner credential checked in
  ``X-A2A-Owner`` instead of the default ``1`` marker. It is only consulted
  when ``GPTME_A2A_TRUST_PEER_HEADERS`` is enabled.
* ``GPTME_A2A_MAX_ACTIVE_TASKS_PER_GRANT``: positive integer, default ``1``.
  A SQLite ledger in the logs root atomically reserves capacity before work
  starts. Timeout/disconnect, tool approval and continued background work do
  not release capacity. A terminal resume reacquires a slot. Completion is
  reconciled from the worker's terminal event, not an idle HTTP connection.
  Tool execution is not auto-approved: the instance owner must approve waiting
  tools through the normal server UI/API. Registered peer sessions awaiting
  approval are retained by idle cleanup so owner approval can finish the task.
  Peers cannot approve their own tools through A2A. A terminal task that is busy
  with an unrelated owner turn rejects peer resume before reserving capacity.

Both trust switches default off. Never enable peer-header trust on a server
reachable outside the authenticating proxy. This is not a replacement for
network isolation, proxy authentication, scopes or grant revocation. Peer work
uses the instance's existing execution permissions and budget.

All A2A requests consult ``a2a-reservations.sqlite3`` for ownership consistency,
including instance-owner requests with peer-header trust disabled. Reads do not
take the ledger write lock, so GetTask polls do not contend with writers. Writes (reserve/release/repair and schema
initialization when needed) take a bounded ``BEGIN IMMEDIATE`` lock; contention
can delay or reject owner requests as well as peer requests. Keep the logs root
and ``a2a-reservations.sqlite3`` on durable local storage. Active reservations
survive restart and fail closed when worker completion is unknown; creating a
viewer session is not completion evidence. Operators must verify a stopped task
before explicitly releasing its retained reservation with
``gptme-server a2a-repair <task-id> [--grant-id <grant-id>]``. There is no
automatic TTL release of active reservations. Released rows have a retention
bound: rows inactive for more than 30 days, and a grant's older released rows
beyond 10,000, are pruned during writes, while active reservations are never
auto-pruned. A pruned task loses its A2A ownership record and is denied through
A2A (fail closed), while the owner retains normal API access. Missing/corrupt
ownership records deny A2A access for both peers and the instance owner rather
than exposing another task or bypassing reservation accounting. The owner
retains normal conversation access through the non-A2A API for inspection and
repair. SQLite operational failures (such as a busy or read-only ledger) instead
return an internal error; callers must not treat storage unavailability as proof
that a task is missing. An invalid/nonpositive
active-task limit fails peer admission closed with an internal error; operators
must correct that environment setting before retrying. This change does not
enable any platform peer grants or alter egress policy.

.. _server-preview-guidance:

Teaching agents about app previews
----------------------------------

The server proxies authenticated HTTP and WebSocket requests at
``/preview/{port}/`` to ``127.0.0.1:{port}``. Allowed ports are 1024-65535 except
5700 (the server) and 5900 (raw VNC). This does not start an app or provision
noVNC. WebSocket forwarding requires a supported raw-socket WSGI transport.
Validate the complete upgrade path, not just raw-socket availability, before
advertising WebSocket/HMR or noVNC support.

Operators can advertise that capability through
:ref:`config.runtime.toml and named prompt fragments <global-config-runtime>`,
without editing user preferences or selecting a different agent profile.
Only install the fragment when the deployment actually supports the described
preview routes and interface.

The following example assumes the webui and instance server share an origin
and the instance is mounted at the origin root:

.. code-block:: toml

    [prompt.fragments]
    live_app_preview = '''
    This deployment exposes authenticated live app previews in the webui.
    Bind development apps to 127.0.0.1 on ports 1024-65535 except 5700/5900.
    They are reachable at /preview/{port}/ relative to the instance server URL.
    The proxy removes /preview/{port} before it forwards, so an app must load
    its files through relative URLs. A Vite dev server cannot; build instead:
    vite build --base=./
    vite preview --host 127.0.0.1 --port 5173 --strictPort --base=./
    WebSockets are supported by this deployment's proxy transport.
    If noVNC is running on 6080, use the computer preview panel; its
    /preview/6080/vnc.html URL includes the proxied websockify path parameter.
    Verify the app is responding before describing it as running.
    In the webui, if unsandboxed ipython is available, return this Message as
    the final expression (do not print JSON) to register a live_app panel:
    ```ipython
    from gptme.message import Message
    Message("system", "App preview ready.", metadata={"panel_hints": [{
        "id": "app-preview-5173",
        "kind": "live_app",
        "title": "App preview",
        "url": "/preview/5173/",
        "status": "running",
        "sandbox": ["allow-scripts", "allow-forms"]
    }]})
    ```
    Use a new ID for a new declaration; duplicate IDs do not update status.
    Tell the user to open/refresh the Panels sidebar. If Message passthrough
    or the webui is unavailable, give the preview link without claiming panel
    registration. Never disable sandboxing just to register a panel.
    '''

The panel convention is ``Message.metadata.panel_hints``; ``live_app`` entries
use ``url`` (not ``src``) and need ``status="running"`` to display the iframe.
The unsandboxed IPython tool passes a returned ``Message`` through to the
conversation log. Its Docker/Wasmtime execution modes do not. Printing a
descriptor, writing a Markdown link, or posting metadata to the message-create
API does not register a panel. Status is declarative, not automatic health
monitoring, and duplicate IDs are first-wins. The panel list refreshes on load
or manual refresh.

.. important::

    Operators must substitute the actual **browser-visible instance prefix**
    into panel URLs and user links. For example, a same-origin
    server mounted at ``/instances/example`` needs
    ``/instances/example/preview/5173/``, not just ``/preview/5173/``. This path
    is illustrative, not a cloud routing API.

    Relative iframe URLs currently resolve against the **webui origin**, not
    its configured server base URL. The panel allowlist rejects non-loopback
    absolute URLs, so a remote absolute URL is not a workaround for a separately
    hosted webui. Such a topology needs an independently designed resolver;
    do not weaken the sandbox or allowlist. The existing computer preview
    component builds noVNC URLs from the server base URL and supplies the full
    prefixed ``websockify`` path.

Deployment startup owns atomic/idempotent runtime-file generation, the public
URL/prefix, and knowledge of which tools and preview services are available.
It must separately verify authenticated HTTP, WebSockets/HMR, noVNC if
provisioned, actual panel rendering, and preservation of user config across
restarts. Core config/prompt support alone does not establish cloud deployment
readiness or public/shareable previews.

Self-Hosting with Docker Compose
--------------------------------

For a self-contained deployment, a ``docker-compose.yml`` is included at the
repository root. It builds a lean image (``scripts/Dockerfile.selfhost``,
gptme + the ``server`` extra only — no Node/agent tooling) and runs
``gptme-server`` with persistent volumes for config and conversation logs.

.. code-block:: bash

   # Clone the repository
   git clone https://github.com/gptme/gptme.git
   cd gptme

   # Configure: at least one provider key is required
   cp .env.example .env
   $EDITOR .env

   # Build and start the server
   docker compose up --build

Building the web UI takes about 1 GB of memory. On a server with no more than
that, add swap first.

The server listens on http://localhost:5700.

The modern web UI is bundled at the same origin — just open
http://localhost:5700 in a browser. Being same-origin, it needs no CORS setup
(you will still need the server token; see below).

To point a separately hosted web UI at this server instead, uncomment the
Compose ``command`` and set ``CORS_ORIGIN`` to that UI's origin — a cross-origin
setup needs it.

Key ``.env`` settings:

- ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` / ``OPENROUTER_API_KEY`` / ``REQUESTY_API_KEY`` — at least one is required. For another provider, add its key under ``environment:`` in an override file (see below); a key that is only in ``.env`` does not reach the container.
- ``MODEL`` — default model, for example ``openrouter/anthropic/claude-sonnet-5.5``.
- ``GPTME_SERVER_TOKEN`` — auth token. The server enables auth by default when bound to ``0.0.0.0`` (as in the container), so set this and configure the web UI with the same value. If left blank, a token is auto-generated at startup — find it with ``docker compose logs``.
- ``CORS_ORIGIN`` — only needed for a separately hosted web UI; uncomment the Compose ``command`` and set this to that UI's origin.
- ``GPTME_SERVER_PORT`` — host port to publish (the container always listens on 5700). ``127.0.0.1:5700`` publishes it on loopback only.

Config, credentials and conversations (with their default workspaces) are in the
two named volumes and survive an update. Anything else the agent writes in the
container, such as a repository cloned to ``~/projects``, is gone when the
container is recreated. To keep it, create a directory that belongs to uid 1000, the
container's user (``mkdir projects && sudo chown 1000:1000 projects``), and mount it.
Compose reads your own additions from ``docker-compose.override.yml``, so
``docker-compose.yml`` stays unchanged for updates:

.. code-block:: yaml

   services:
     gptme-server:
       environment:
         GEMINI_API_KEY: ${GEMINI_API_KEY}   # a provider not listed above
       volumes:
         - ./projects:/home/gptme/projects

To update, pull and rebuild:

.. code-block:: bash

   git pull
   docker compose up --build -d

.. _server-https:

Production Deployment: nginx Reverse Proxy
------------------------------------------

The docker-compose setup above publishes the server on a plain HTTP port
(``5700`` by default). For a public-facing deployment you should put it behind a
reverse proxy that terminates TLS and forwards requests to the container. The
example below uses nginx with a Let's Encrypt certificate.

.. warning::

   Do **not** expose the raw ``5700`` port to the internet. Bind the published
   port to loopback so only the proxy can reach it. In ``.env``:

   .. code-block:: bash

      GPTME_SERVER_PORT=127.0.0.1:5700

   Also set ``GPTME_SERVER_TOKEN`` to a strong value — the proxy handles TLS,
   but the token is what authenticates each request.

**1. Obtain a TLS certificate** with certbot (one-time, then auto-renewed):

.. code-block:: bash

   sudo apt install certbot python3-certbot-nginx
   sudo certbot certonly --nginx -d gptme.example.com

.. note::

   The ``--nginx`` plugin handles the ACME HTTP challenge through nginx
   itself, so you do **not** need to stop nginx first (unlike
   ``--standalone``, which binds its own listener to port 80 and fails
   when nginx is already running).

**2. nginx site config** (``/etc/nginx/sites-available/gptme``):

.. code-block:: nginx

   # Pass WebSocket upgrades on (voice calls); other requests keep an empty
   # Connection header.
   map $http_upgrade $connection_upgrade {
       default upgrade;
       ""      "";
   }

   server {
       listen 80;
       server_name gptme.example.com;
       # Redirect all HTTP to HTTPS
       return 301 https://$host$request_uri;
   }

   server {
       listen 443 ssl;
       server_name gptme.example.com;

       ssl_certificate     /etc/letsencrypt/live/gptme.example.com/fullchain.pem;
       ssl_certificate_key /etc/letsencrypt/live/gptme.example.com/privkey.pem;

       # Restrict to TLS 1.2/1.3 with strong ciphers (Mozilla "intermediate" profile)
       ssl_protocols TLSv1.2 TLSv1.3;
       ssl_ciphers ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256:ECDHE-ECDSA-AES256-GCM-SHA384:ECDHE-RSA-AES256-GCM-SHA384:ECDHE-ECDSA-CHACHA20-POLY1305:ECDHE-RSA-CHACHA20-POLY1305:DHE-RSA-AES128-GCM-SHA256:DHE-RSA-AES256-GCM-SHA384;
       ssl_prefer_server_ciphers off;

       # nginx refuses request bodies over 1 MB by default, which is less than
       # most photos. gptme-server has its own limit of 256 MiB for uploads.
       client_max_body_size 256m;

       location / {
           proxy_pass http://127.0.0.1:5700;
           proxy_set_header Host              $host;
           proxy_set_header X-Real-IP         $remote_addr;
           proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
           proxy_set_header X-Forwarded-Proto $scheme;

           # gptme-server streams responses over Server-Sent Events
           # (text/event-stream). Disable proxy buffering and use long
           # read timeouts so streamed tokens are flushed to the client
           # immediately rather than buffered until the response completes.
           proxy_buffering    off;
           proxy_cache        off;
           proxy_read_timeout 3600s;
           proxy_http_version 1.1;
           proxy_set_header   Upgrade    $http_upgrade;
           proxy_set_header   Connection $connection_upgrade;
       }
   }

**3. Enable the site and reload nginx:**

.. code-block:: bash

   sudo ln -s /etc/nginx/sites-available/gptme /etc/nginx/sites-enabled/
   sudo nginx -t        # validate config
   sudo systemctl reload nginx

The server and bundled UI are now reachable together at
``https://gptme.example.com``. If you instead use a separately hosted UI such
from another origin, set ``CORS_ORIGIN`` in ``.env``
to that UI's origin and enable the Compose ``--cors-origin`` command.

.. note::

   The ``proxy_buffering off`` and long ``proxy_read_timeout`` settings are the
   important part: without them nginx buffers the SSE stream and the chat appears
   to hang until each full response is ready, instead of streaming token by
   token.

   ``X-Forwarded-Proto`` matters too: the server uses it to mark the auth
   cookie ``Secure`` and to recognize ``https://`` requests from the bundled UI
   as same-origin. Keep ``Host`` set to the hostname (and port, if it is not
   the default) that browsers use, or cookie-authenticated uploads from the UI
   are rejected as cross-origin.

**Serving under a sub-path.** To host the UI at ``https://host.example/chat/``
next to other things on the same host (dashboard at ``/``, shared wildcard
certificate and auth), build the UI with its mount point and let the proxy strip
the prefix:

.. code-block:: bash

    cd webui && VITE_BASE_PATH=/chat/ npm run build
    GPTME_WEBUI_DIR=$PWD/dist gptme-server

A ``/chat/`` build only works through the proxy: it requests its assets under
``/chat/``, which the server itself does not serve, so opening
``http://localhost:5700`` directly shows a blank page.

The build prefixes its assets, icons and worklet with ``/chat/``, and the UI
discovers its server at ``/chat/api/v2`` on the page's own origin, so no manual
server setup is needed. The default build (no ``VITE_BASE_PATH``) is mounted at
``/``, so ``chat.gptme.org``, the bundled server UI, Tauri and the extension are
unchanged. A relative base cannot work here: a deep link such as
``/chat/conversation/x`` would resolve ``./assets`` against the wrong directory.

The server sets its auth cookie at ``Path=/api/`` and ``Path=/preview/``. A
browser would not send those to ``/chat/api/`` or ``/chat/preview/``, so both
examples rewrite each cookie path onto the mount point (the two scopes stay
separate).

Server text-to-speech and transcription authenticate with that cookie, and the
server only accepts it from its own origin. So the proxy must pass ``Host``
through with its port. Caddy does this by default; in nginx use ``$http_host``,
because ``$host`` drops the port and these requests then fail with ``403`` on a
non-default port such as ``:8443``.

Caddy:

.. code-block:: text

    host.example {
        redir /chat /chat/
        handle_path /chat/* {
            reverse_proxy 127.0.0.1:5700 {
                header_down Set-Cookie "(.*)Path=/(api|preview)/" "${1}Path=/chat/${2}/"
            }
        }
    }

nginx (the trailing slashes on ``location`` and ``proxy_pass`` strip the prefix;
``$connection_upgrade`` comes from the ``map`` block in the example above):

.. code-block:: nginx

    location /chat/ {
        proxy_pass http://127.0.0.1:5700/;
        client_max_body_size 256m;
        proxy_buffering off;
        proxy_read_timeout 3600s;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection $connection_upgrade;
        proxy_set_header Host $http_host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cookie_path /api/ /chat/api/;
        proxy_cookie_path /preview/ /chat/preview/;
    }

In an installed app there is no address bar to get back to the rest of the host
with. Build with ``VITE_HOME_URL=/`` and ``VITE_HOME_LABEL=Dashboard`` to add a
link to it to the navigation (under *More* on a phone).

**Local-only access.** If you only want the server reachable from the host
itself (for example, behind a VPN or an SSH tunnel), skip the proxy entirely and
keep the default loopback bind — open an SSH tunnel from your client with
``ssh -L 5700:127.0.0.1:5700 user@host`` and use ``http://localhost:5700``.

Running as a systemd Service (pipx)
-----------------------------------

If you installed gptme directly with ``pipx`` rather than Docker, you can run
the server as a systemd service so it starts on boot and restarts on failure.
A ready-to-edit unit template ships at `scripts/gptme-server.service
<https://github.com/gptme/gptme/blob/master/scripts/gptme-server.service>`_.

The template runs the server as a dedicated ``gptme`` user, reads secrets from
``/etc/gptme/server.env``, binds loopback, and applies systemd hardening
(``ProtectSystem=strict``, ``NoNewPrivileges``, etc.). Install it with:

.. code-block:: bash

    # Dedicated service user + pipx install of the entrypoint
    sudo useradd --system --create-home --shell /usr/sbin/nologin gptme
    sudo -u gptme pipx install 'gptme[server]'

    # Pre-create config/data dirs (required: ProtectHome=read-only only bind-mounts
    # paths that already exist; gptme initialises them at import time, which fails
    # under the sandbox on a fresh install before any request is served)
    sudo -u gptme mkdir -p /home/gptme/.config/gptme \
                           /home/gptme/.local/share/gptme \
                           /home/gptme/.local/state/gptme

    # Secrets file (provider keys + GPTME_SERVER_TOKEN), not world-readable
    sudo install -d -m 750 -o gptme -g gptme /etc/gptme
    sudo install -m 640 -o gptme -g gptme /dev/null /etc/gptme/server.env
    sudoedit /etc/gptme/server.env   # add ANTHROPIC_API_KEY=... etc.

    # Download and install the unit (adjust User= and the ExecStart path)
    sudo curl -fsSL https://raw.githubusercontent.com/gptme/gptme/master/scripts/gptme-server.service \
        -o /etc/systemd/system/gptme-server.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now gptme-server

Tail logs with ``journalctl -u gptme-server -f``. Because the unit binds
``127.0.0.1``, pair it with the nginx reverse proxy above to expose it over TLS.
Set ``GPTME_SERVER_TOKEN`` in the env file to a stable secret so clients have a
persistent credential across restarts. This is **required for persistent
deployments**: if omitted the server generates a new random token at each startup,
invalidating any client already configured with the previous token.

The unit makes the file system read-only for the agent, except for gptme's own
directories (which hold the default workspaces) and a private ``/tmp``. A command
that writes elsewhere, such as ``git clone`` into ``~/projects``, fails with
"Read-only file system". Allow the directories it should work in:

.. code-block:: bash

    sudo -u gptme mkdir -p /home/gptme/projects
    sudo systemctl edit gptme-server
    # [Service]
    # ReadWritePaths=/home/gptme/projects
    sudo systemctl restart gptme-server

To update:

.. code-block:: bash

    sudo -u gptme pipx upgrade gptme
    sudo systemctl restart gptme-server

Security
--------

This section describes the security model of gptme-server and the threat vectors it is designed (and not designed) to address.

.. _server:auth-model:

Authentication Model
~~~~~~~~~~~~~~~~~~~~

gptme-server requires bearer authentication for capability-bearing API routes
regardless of bind address. Loopback is a transport boundary, not an identity
boundary: another local process must not gain shell and config access merely by
reaching ``127.0.0.1``. A small set of public routes remain unauthenticated: the
API root (``/api/v2``), version info (``/api/v2/version``), config metadata
(``/api/v2/config``), Prometheus metrics (``/api/v0/metrics``), the liveness
probe (``/api/v2/server/health``, which reports session counts, an overall
health level, and each slot's short ID, whether it is generating, and its
elapsed generation time when known), and the API documentation at
``/api/docs/``. Set ``GPTME_SERVER_TOKEN`` to a fixed value;
if unset the server generates one and prints it at startup.

- ``GPTME_DISABLE_AUTH`` disables bearer checks entirely
  regardless of bind address. Use only behind an authenticated ingress.

.. warning::

   An authorized API client (anyone who can reach the server with a valid
   token) can execute arbitrary shell
   commands through the agent. There is no additional sandboxing at the
   API layer. The security boundary is **access to the server**, not any
   individual endpoint.

.. _server:threat-model:

Host-header validation
~~~~~~~~~~~~~~~~~~~~~~

Bearer authentication is enabled for loopback and network binds alike. If an
operator explicitly disables authentication with ``GPTME_DISABLE_AUTH``, they can
still opt into Host-header validation with
``gptme-server serve --allowed-hosts gptme.local`` (comma-separated, or via
``GPTME_SERVER_ALLOWED_HOSTS``).

Request size limits
~~~~~~~~~~~~~~~~~~~

Request bodies are capped at 32 MiB (``GPTME_SERVER_MAX_JSON_BYTES``) unless
the route reads a multipart body, enforced while the body is read, so a chunked
request without ``Content-Length`` is cut off too, with a 413 before any
parsing. The
cap is keyed on the route, not on a ``Content-Type`` header a client chooses: a
JSON route reached with ``text/plain``, no ``Content-Type``, or a multipart one
is still capped, because those routes read the body to report malformed JSON.
The two routes that read a multipart body (workspace upload and audio
transcription) keep the 256 MiB request limit, as does the preview proxy, which
forwards arbitrary bodies to a local dev server.

A request may reference at most 1,000 attachment ``files``
(``GPTME_SERVER_MAX_ATTACHMENTS``), counted across all messages in it,
duplicates included; this covers creating a conversation with initial
messages, and posting a message. Editing a message bounds only the ``files``
list it actually changes: echoing a message's existing files while editing its
text stays allowed, even if that message predates the current limit. Over the
limit the request is rejected with 413 before anything is written or any
process-wide tool state is re-initialised.

These bound a single request body. They are not a limit on total server
memory: existing conversation logs and concurrent requests are not covered.

Threat Model
~~~~~~~~~~~~

The server is hardened against browser-originating attacks that apply to local
server access:

**1. Cross-Site Request Forgery (CSRF)**

A malicious web page cannot send credentialed cross-origin JSON requests
to the local server because the browser's CORS preflight blocks them: the
server does not return ``Access-Control-Allow-Origin`` headers for arbitrary
origins (only for the configured ``--cors-origin``).

Preflight alone is not enough. ``multipart/form-data`` and ``text/plain``
requests need no preflight, and the ``SameSite=Lax`` auth cookie is still sent
by *same-site* pages, which includes any other port on the same host (for
example an agent-started dev server on ``http://127.0.0.1:8888``). So every
state-changing request (``POST``/``PUT``/``PATCH``/``DELETE``) authenticated
only by the cookie is checked if it includes an ``Origin`` or ``Referer``.
The server checks ``Origin`` first and falls back to ``Referer`` if ``Origin``
is absent. If the source does not match the server's own origin or a named
``--cors-origin``, the server returns ``403``. Requests with neither source
header are allowed for non-browser clients. Requests with an
``Authorization`` header are also exempt from this check, since a forged
browser request cannot set one; an empty or invalid bearer token is rejected
rather than falling back to the cookie.

WebSocket connections to ``/preview/{port}/`` follow a similar rule, because
browsers apply no CORS to them: a handshake whose ``Origin`` is neither the
server's own nor a named ``--cors-origin`` gets ``403``. This also applies when
auth is disabled.

A preview page in a sandboxed iframe has no origin, so the browser sends no auth
cookie with the scripts, styles and WebSockets it asks for. To show one, a client
with the token calls ``POST /api/v2/preview/{port}/ticket`` and opens the returned
``path``, ``/preview/{port}/~ticket/{ticket}/``. The computer panel does this for
noVNC, and the Panels sidebar for ``live_app`` and ``iframe`` panels under
``/preview/``. An app cannot use ``~ticket/`` as its own path. Only what the page loads through relative URLs, or through a path it was
given, carries the ticket. Anyone who has that address can open that one port
(``GET``, ``HEAD`` and WebSockets, never ``/api/``) until the ticket has gone unused
for 10 minutes, 8 hours have passed, or the server restarts. The server's own request
and error logs leave the ticket out. A reverse proxy in front of it, or another WSGI
server that runs it, logs the full path.

**2. Clickjacking**

The bundled UI is served with ``X-Frame-Options: SAMEORIGIN`` and
``Content-Security-Policy: frame-ancestors 'self'`` (plus any named
``--cors-origin``), so other origins cannot frame an authenticated UI.

The public ``/api/docs/`` page loads Swagger UI from unpkg pinned with
Subresource Integrity and a restrictive Content-Security-Policy, so a
compromised CDN cannot run script on the origin that owns the auth cookie.

**3. DNS Rebinding**

A malicious site can re-resolve its hostname to ``127.0.0.1`` after the page
loads and thereby bypass CORS. Bearer authentication still blocks access to
capability-bearing routes because the page does not possess the token. If an
operator explicitly disables bearer auth, ``--allowed-hosts`` can add
Host-header validation as defense in depth.

**4. Other servers on the same host**

Browsers send cookies to *every port* on a host, so another local server
the user opens can receive the auth cookie. The cookie therefore never contains
the server token. It holds a signed value that expires after 24 hours, cannot be
renewed without the token, and is not accepted as a bearer or query token. The
``/preview/`` cookie does not authenticate ``/api/`` requests. A server that
captures the ``/api/`` cookie can still use it until it expires; changing
``GPTME_SERVER_TOKEN`` and restarting revokes it. Do not open untrusted local
servers under the same hostname as gptme-server; use a different hostname (for
example ``localhost`` for one and ``127.0.0.1`` for the other) to keep their
cookies apart.

**What is NOT in scope:**

- *An authorized client redirecting the agent to sensitive files:* An
  authorized API client can already run ``cat /etc/passwd`` through the
  agent. Restricting which directories the agent *starts* in adds no
  security boundary — the agent can navigate anywhere from there.

- *Protecting one user from another on a shared server:* gptme-server is
  single-user by design. Multi-user setups must gate access at the network
  or OS level.

- *A deliberately acting tool granting itself saved approval:* "Accept for this
  session" keeps its record outside the conversation log and config, so an
  accidental ``approval_policy = "session"`` write in ``config.toml`` cannot
  grant consent. It is **not a security boundary** against a tool running as
  the same user: that tool can read the conversation nonce, forge the record,
  or rewrite the installed gptme code. Closing this requires a separate user or
  a filesystem sandbox or container for tool processes. gptme does not enable
  that by default, so normal CLI and unsandboxed server behavior keeps the
  server user's access to logs, config, server state, and installed code.
  ``GPTME_SANDBOX`` does not close it: no backend confines file tools such as
  ``save``, ``append``, ``patch``, and ``read``, which run inside the server
  process (see :doc:`security`).

.. _server:workspace-patch:

Workspace PATCH Semantics
~~~~~~~~~~~~~~~~~~~~~~~~~

Conversations have a *workspace* — the directory the agent treats as its
working directory. The API exposes two operations that touch workspace:

- **PUT** ``/api/v2/conversations/<id>`` (create): accepts any
  ``workspace`` the client supplies, including paths outside the
  conversation's log directory. Rationale: an authorized client can already
  run arbitrary shell commands; workspace containment at creation adds no
  security boundary. Cloud pods and the workspace picker both rely on this
  to set a custom workspace on create.

- **PATCH** ``/api/v2/conversations/<id>/config`` (update): accepts the
  **round-trip of the already-persisted workspace** (the webui settings
  dialog sends the full config including workspace on every save), but
  **rejects any change that redirects the workspace outside the
  conversation's log directory**. Rationale: silently redirecting an
  existing agent's workspace mid-conversation to an arbitrary path is
  plausibly a confused-deputy attack vector and is never needed for
  legitimate updates. If the workspace must change, delete and recreate the
  conversation.

  .. warning::

     Deleting a conversation is **destructive**: its persisted message history
     is permanently removed. Export or back up conversation logs before
     deleting if you need to preserve them.

This creates an intentional asymmetry — create-any, re-target-never — to
minimize confused-deputy risk without breaking legitimate workflows.

REST API
--------

gptme-server provides a REST API for programmatic access to gptme functionality. This enables integration with custom applications and automation workflows.

The API endpoints support the core gptme operations including chat interactions, tool execution, and conversation management.

.. note::
   API documentation is available when running the server. Visit the server endpoint ``/api/docs/`` for interactive API documentation based on the OpenAPI spec (served at ``/api/docs/openapi.json``).

.. raw:: html

   <script>
   (function () {
     // The web UI sections moved to webui.html; forward old deep links.
     var moved = {
       "server-gptme-webui": 1,
       "gptme-webui-modern-web-interface": 1,
       "basic-web-ui": 1,
       "computer-use-interface": 1,
       "local-computer-use-advanced": 1
     };
     var raw = location.hash.slice(1);
     var id;
     try {
       id = decodeURIComponent(raw);
     } catch (e) {
       return;
     }
     if (id && moved[id] && !document.getElementById(id)) {
       location.replace("webui.html#" + id);
     }
   })();
   </script>
