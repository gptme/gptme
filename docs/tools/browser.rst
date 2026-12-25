:audience: power-user

Browser
=======

gptme includes a browser tool that lets the assistant load pages, read their
content, take screenshots, and interact with web pages.

.. automodule:: gptme.tools.browser
    :members:
    :noindex:

Backends
--------

Without a browser
~~~~~~~~~~~~~~~~~

Nothing to install. ``read_url`` fetches pages itself and turns them into
text (PDFs also need the ``docs`` extra). Text that a page builds with JavaScript is not there, and there is no
clicking or screenshots. The session's ``--allow-hosts`` rules apply to every
redirect.

``search`` uses the first of these that is set up: Perplexity
(``PERPLEXITY_API_KEY`` or ``OPENROUTER_API_KEY``), a browser backend, then the
web search of Anthropic, OpenAI or Gemini through ``ANTHROPIC_API_KEY``,
``OPENAI_API_KEY`` or ``GEMINI_API_KEY``. That last way makes one call to the
provider's small model, billed to that key, and returns its answer with the
pages it cites.

Playwright (recommended)
~~~~~~~~~~~~~~~~~~~~~~~~

Full browser automation with screenshots, ARIA snapshots, clicking, form
filling, and scrolling.

**Installation:** one command adds the ``browser`` extra, downloads the
browser, installs the system libraries it needs on Linux (with ``sudo`` if
they are missing), and starts the browser once to check that it works:

.. code-block:: bash

    gptme-util tools setup browser

To do it by hand:

.. code-block:: bash

    pipx install --force "gptme[browser]"
    # or
    uv tool install "gptme[browser]"

Then download the browser (about 110 MB). It has to match the Playwright version in
gptme's own environment: ``gptme-doctor`` prints the command, and so does gptme when it
first needs the browser.

Install `Pandoc <https://pandoc.org/installing.html>`_ where gptme runs if you
use ``read_url()`` to read HTML pages. Playwright loads the page and Pandoc
converts its HTML to Markdown.

Lynx
~~~~

Text-only fallback for basic page reading and web search.  No screenshot
support.

.. code-block:: bash

    # Ubuntu / Debian
    sudo apt install lynx
    # macOS
    brew install lynx

Engine configuration (``GPTME_BROWSER_ENGINE``)
-----------------------------------------------

The Playwright backend accepts these forms for ``GPTME_BROWSER_ENGINE``:

.. list-table::
   :header-rows: 1

   * - Value
     - Meaning
   * - ``chromium`` (default)
     - Playwright's bundled Chromium headless shell
   * - ``firefox``
     - Playwright's bundled Firefox
   * - ``/path/to/binary``
     - Custom executable at a filesystem path
   * - ``executable-name``
     - Executable resolved via ``$PATH`` (``shutil.which``)

Custom executables (path or name) are always launched with the **Firefox**
engine so they receive the same Playwright browser-context options.

Use Firefox instead of Chromium
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Useful for pages that detect and block headless Chromium.

.. code-block:: bash

    # the command from gptme-doctor, with firefox instead of chromium-headless-shell
    export GPTME_BROWSER_ENGINE=firefox
    gptme "read https://example.com"

Use a fingerprint-patched Firefox (anti-detection)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some pages fingerprint headless browsers even when Firefox is used.
A patched build such as `Camoufox <https://camoufox.com/>`__ or
`invisible-playwright <https://github.com/QIN2DIM/undetected-playwright>`__
is a drop-in replacement that passes most fingerprint checks.

**By absolute path:**

.. code-block:: bash

    export GPTME_BROWSER_ENGINE=/usr/local/bin/camoufox-runner
    gptme "read https://bot.sannysoft.com"

**By executable name on $PATH:**

.. code-block:: bash

    # Assuming camoufox is on your PATH
    export GPTME_BROWSER_ENGINE=camoufox
    gptme "screenshot https://example.com"

gptme detects that the value is not a named engine, resolves it via
``shutil.which``, and passes it to Playwright's ``executable_path=`` kwarg when
launching Firefox.

**Example: Camoufox setup**

.. code-block:: bash

    # Install Camoufox (fingerprint-patched Firefox)
    pip install camoufox
    python -m camoufox fetch           # downloads the patched Firefox binary

    # Point gptme at it
    export GPTME_BROWSER_ENGINE=$(python -m camoufox path)
    gptme "read https://example.com"

Use a custom executable path (``GPTME_BROWSER_EXECUTABLE_PATH``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``GPTME_BROWSER_EXECUTABLE_PATH`` to specify a custom browser executable
independently of engine selection. This is useful when you have a cached or
pre-built browser binary that you want to use with a specific engine.

.. code-block:: bash

    # Use a custom Chromium binary with the default engine
    export GPTME_BROWSER_EXECUTABLE_PATH=/path/to/chromium
    gptme "read https://example.com"

    # Use a custom Firefox binary
    export GPTME_BROWSER_ENGINE=firefox
    export GPTME_BROWSER_EXECUTABLE_PATH=/path/to/firefox
    gptme "screenshot https://example.com"

**Precedence:** Explicit constructor arguments take priority over environment
variables. ``GPTME_BROWSER_EXECUTABLE_PATH`` takes priority over the legacy
``GPTME_BROWSER_ENGINE`` path parsing.

**Notes:**

- The executable path applies to the selected engine (Chromium or Firefox).
- This setting is ignored when using CDP mode (``GPTME_BROWSER_CDP_URL``).
- No browser version compatibility is guaranteed; ensure your custom executable
  is compatible with the Playwright version in use.
- No automatic downloads or fallbacks occur if the path is missing or invalid.

CDP mode (``GPTME_BROWSER_CDP_URL``)
------------------------------------

Connect to an already-running Chromium-based browser over the Chrome DevTools
Protocol instead of launching a new one.  Useful when you want gptme to reuse an existing browser process.

.. code-block:: bash

    # Start Chrome/Chromium with remote debugging
    chromium --remote-debugging-port=9222

    # Connect gptme to it
    export GPTME_BROWSER_CDP_URL=http://127.0.0.1:9222
    gptme "read https://example.com"

For a hosted browser, supply the complete browser-level ``wss://`` URL as
``GPTME_BROWSER_CDP_URL`` instead of the local HTTP URL above. Load the URL
from your secret store if it contains credentials, and keep it out of shell
history, logs, and checked-in configuration.

If ``read_url()`` returns a Chrome error page, check whether the remote browser
can reach the target site. Connecting over CDP only establishes the control
connection to Chrome.

.. note::

   CDP only works with Chromium-based browsers.  ``GPTME_BROWSER_ENGINE``
   is ignored in CDP mode.

CDP connections use an isolated context by default, including over LAN or
container networks. For a trusted, dedicated hosted session that only
supports its default context, explicitly set
``GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT=1`` alongside the endpoint in the
process environment. Only the first conversation
may borrow that context. Navigation errors discard the affected tab; the same
conversation can open another. Explicitly closing the session retires the
lease because the provider can retain browser state. Start a fresh dedicated
provider session and gptme process to browse again after an explicit close.
Saving or restoring browser state is unsupported in this mode.

Session persistence (``GPTME_BROWSER_STORAGE_STATE``)
-----------------------------------------------------

Save login cookies and local storage so authenticated sessions persist across
restarts.

.. code-block:: bash

    # Log in once and save state
    gptme "open https://x.com/login and log in with user@example.com / hunter2, then save_browser_state ~/.config/gptme/twitter.json"

    # Reuse in the next session
    export GPTME_BROWSER_STORAGE_STATE=~/.config/gptme/twitter.json
    gptme "tweet 'hello from gptme'"

Environment variables
---------------------

.. list-table::
   :header-rows: 1

   * - Variable
     - Default
     - Description
   * - ``GPTME_BROWSER_ENGINE``
     - ``chromium``
     - Engine or executable: ``chromium``, ``firefox``, a path, or a name on ``$PATH``
   * - ``GPTME_BROWSER_EXECUTABLE_PATH``
     - *(unset)*
     - Custom executable path for the selected engine (independent of ``GPTME_BROWSER_ENGINE``)
   * - ``GPTME_BROWSER_CDP_URL``
     - *(unset)*
     - HTTP discovery address or browser-level WebSocket URL of an existing
       Chrome DevTools Protocol server
   * - ``GPTME_BROWSER_CDP_USE_DEFAULT_CONTEXT``
     - ``0``
     - Set to ``1`` only for a trusted, dedicated hosted browser whose
       provider-owned context the first conversation may borrow
   * - ``GPTME_BROWSER_STORAGE_STATE``
     - *(unset)*
     - Path to a Playwright storage-state JSON file for persistent sessions

FAQ
---


**Does the browser tool bypass CAPTCHAs?**

No. The Playwright backend is a real browser engine (headless Chromium or Firefox),
so it behaves the same as any headless browser — some CAPTCHAs will block it.
gptme does not currently expose a headed-mode toggle for the built-in Playwright
launcher. To improve success on sites that detect headless Chromium, try Firefox:

.. code-block:: bash

    # the command from gptme-doctor, with firefox instead of chromium-headless-shell
    export GPTME_BROWSER_ENGINE=firefox

You can also connect to an existing Chromium-compatible browser over Chrome
DevTools Protocol:

.. code-block:: bash

    chromium --remote-debugging-port=9222
    export GPTME_BROWSER_CDP_URL=http://127.0.0.1:9222

**Can I use a full GUI browser with extensions?**

Yes — via the :doc:`/howto/computer-use` Docker image, which runs a real Chromium
browser inside a VNC-accessible desktop. Extensions, GUI interaction, and anything
that needs a visible browser window all work there. See the :doc:`Computer tool <computer>` and
:doc:`/howto/computer-use` for setup details.

**Can I run the browser tool inside Docker?**

The standard Playwright backend works in Docker (headless mode, no display
required). For headed/GUI mode inside Docker, use the computer-use Docker image
which bundles a VNC server and a full desktop environment. See
:doc:`/howto/computer-use` for details.

**The page is blocking my scrape — what should I try?**

In order:

1. Switch backends: ``GPTME_BROWSER_ENGINE=firefox`` (different fingerprint than
   Chromium)

2. Connect to an existing Chromium browser:
   ``GPTME_BROWSER_CDP_URL=http://127.0.0.1:9222``

3. Use Anthropic native search (Claude models only):
   ``GPTME_ANTHROPIC_WEB_SEARCH=true``

4. Use the Computer tool with the VNC Docker image for full GUI browser control
