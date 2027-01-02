:audience: user

Getting Started
===============

This guide will help you get started with gptme.

.. important::

   gptme runs commands and edits files on your computer, with your permissions.
   With default confirmation settings at a terminal, it asks before it runs a command
   or changes a file, except for a short built-in list of commands such as ``ls``.
   It does **not** ask with ``-y`` (approve everything, you can still chat) or ``-n``
   (approve everything, exit when done), and not in most scripts, CI jobs and shells that
   another program types into. Who started it makes no difference, only where its input
   and output go: see :ref:`when-it-asks`. Saved confirmation settings and
   ``GPTME_NO_CONFIRM``/``GPTME_NON_INTERACTIVE`` can also disable asking.

   For a first try, use an empty folder or a copy of your files. The folder is only a
   starting point and doesn't lock gptme in; :doc:`Docker <docker>` does. More in
   :doc:`security`.

Installation
------------

The quickest way to install gptme is with the one-line installer:

.. code-block:: bash

    curl -sSf https://gptme.ai/install.sh | sh

This uses ``uv`` or ``pipx`` if you have one of them, and otherwise installs ``uv`` first,
so it also works on a machine without Python. It installs gptme with browser support.
Pass ``--help`` for options (``--dev``, ``--extras``, ``--no-extras``, ``--yes``).

Alternatively, install directly with ``pipx`` or ``uv``:

.. code-block:: bash

    pipx install gptme
    # or
    uv tool install gptme

If pipx is not installed, you can install it using pip:

.. code-block:: bash

    pip install --user pipx

If ``uv`` is not installed, you can install it using pip, pipx, or your system package manager.

.. note::

   To install the gptme desktop app on Windows, download and run the
   ``gptme_<version>_x64-setup.exe`` installer from the
   `latest GitHub release <https://github.com/gptme/gptme/releases/latest>`__.
   For command-line use on Windows, you can run gptme in WSL or :doc:`Docker <docker>`.

.. tip::

   Some gptme tools require additional system dependencies (playwright, tmux, gh, etc.).

   - :doc:`system-dependencies` — Python extras, browser binaries, source installs,
     and the system packages individual tools need.

.. toctree::
   :hidden:

   system-dependencies

Updating
~~~~~~~~

To see whether there is a newer version, run ``gptme-doctor``. To update, run the one-line
installer again. It finds out whether uv or pipx installed gptme:

.. code-block:: bash

    curl -sSf https://gptme.ai/install.sh | sh

Or update with the tool you installed gptme with:

.. code-block:: bash

    uv tool upgrade gptme
    # or
    pipx upgrade gptme

Your chats and settings stay as they are, and so do extras and packages you added. If you
installed gptme with a version limit, such as ``gptme<0.40``, uv stays within it.
What changed is in the :doc:`changelog <changelog>`.

Usage
-----

To start your first chat, simply run:

.. code-block:: bash

    gptme

This will start an interactive chat session with the AI assistant. With the
default confirmation settings in a terminal, gptme previews a command and asks
before running it, for example:

.. code-block:: text

    Execute shell? [Y/n/c/e/a/?]

Read the preview first: ``y`` or Enter runs it, ``n`` declines it, and ``?``
explains the other choices. A few commands, such as ``ls``, run without asking:
see :ref:`when-it-asks`.

If no :doc:`LLM provider <providers>` is configured in the environment or
:doc:`configuration <config>`, gptme first asks how you want to connect: a
browser sign-in (ChatGPT Plus/Pro, SuperGrok, OpenRouter), gptme.ai device
sign-in, a provider API key, or a custom OpenAI-compatible provider. Your
choice, and the default model for it, is saved in the configuration file.

If you already subscribe to ChatGPT Plus/Pro or SuperGrok, you can sign in directly — no separate API key purchase required. See :ref:`subscriptions` below.

If provider setup is missing or no longer works, run ``gptme-doctor --fix`` in
a terminal. It diagnoses the current configuration, offers the existing
provider setup flow, and checks the result once more. Provider checks validate
authentication without sending a paid completion; where a provider exposes
free quota metadata, doctor warns when that quota is exhausted. For read-only
diagnostics, run ``gptme-doctor`` or ``gptme-doctor --json`` without
``--fix``. ``--fix`` cannot be combined with ``--json``. When ``--fix`` is
piped or run outside a terminal, it skips the interactive provider setup but
still repairs a corrupted config file, keeping a timestamped backup.

For detailed usage instructions, see :doc:`usage`.

You can also try the :doc:`examples`.

Quick Examples
--------------

Here are some examples to get you started:

.. code-block:: bash

    # Create applications and games
    gptme 'write a web app to particles.html which shows off an impressive and colorful particle effect using three.js'
    gptme 'create a performant n-body simulation in rust'

    # Work with files and code
    gptme 'summarize this' @README.md
    gptme 'refactor this' @main.py
    gptme 'what do you see?' @image.png  # vision

    # Development workflows
    git status -vv | gptme 'commit'
    make test 2>&1 | gptme 'fix the failing tests'
    gptme 'implement this' https://github.com/gptme/gptme/issues/286

    # Chain multiple tasks
    gptme 'make a change' - 'test it' - 'commit it'

    # Resume conversations
    gptme -r

.. _when-it-asks:

When it asks
------------

This is what happens before a command runs or a file changes when you give gptme a
prompt on the command line, without ``-y``, ``-n`` or a setting that turns
confirmations off. "Terminal" means that gptme's output goes to one.

.. list-table::
   :header-rows: 1
   :widths: 65 35

   * - How you start it
     - What gptme does
   * - At a terminal, also as ``git diff | gptme '...'``, even if the pipe is empty
     - asks
   * - Empty pipe, output not to a terminal: ``git diff | gptme '...' > out.txt``
       when ``git diff`` prints nothing, many scripts and CI jobs
     - **goes ahead without asking**
   * - Input from an empty file or ``/dev/null``, even at a terminal
     - **goes ahead without asking**
   * - Text in the pipe, output not to a terminal
     - can't ask, so it declines what it would have asked about, and stops
   * - Typed at a terminal without a pipe, output to a file: ``gptme '...' > out.txt``
     - asks, but the question goes into the file, so it seems to hang. Use ``-n``

Without a prompt on the command line, text in the pipe becomes the prompt and the same
rows apply. If the pipe is empty too, gptme waits for you to type at a terminal, and
otherwise exits without doing anything.

**What runs without asking.** A short built-in list of shell commands, such as ``ls``,
``cat`` and ``grep``, runs without asking in every row, unless the rest of the line does
more. ``ls | head`` runs, while ``ls > files.txt``, ``ls && mkdir new`` and
``cat /etc/passwd`` ask. Other shell commands ask even if they only read, such as
``git status`` and ``curl``. The list is ``allowlist_commands`` in
`shell_validation.py <https://github.com/gptme/gptme/blob/master/gptme/tools/shell_validation.py>`__, and
``is_allowlisted`` in the same file checks the rest of the line.

Tools other than the shell have no such list. Saving or patching a file and running
Python ask every time, and reading a file doesn't ask. Some tools that do more than read,
such as the browser and your own :doc:`custom tools <custom_tool>`, don't ask either: see
:doc:`security`.

**What declining does.** gptme stops working on that prompt. Further prompts on the
command line (``gptme 'first' - 'second'``) still run. The exit status is ``0``, also
when something was declined, so a script can't tell from it: check the result itself.

In a script, say what you want: ``-n`` to go ahead, or ``--tools`` to limit what gptme
can use. ``-y`` skips the same questions, but at a terminal gptme then waits for your next
message, while ``-n`` exits when its prompts are done. More in :doc:`automation`.

.. _subscriptions:

Subscriptions (ChatGPT Plus/Pro, SuperGrok)
--------------------------------------------

If you already pay for a ChatGPT Plus/Pro or SuperGrok subscription, gptme can
use it directly — no separate API key purchase needed.

.. code-block:: bash

    # Authenticate with your ChatGPT Plus/Pro subscription (opens browser)
    gptme-auth openai-subscription

    # Authenticate with your SuperGrok subscription (reuses grok CLI token)
    gptme-auth grok-subscription

After sign-in, gptme automatically uses the subscription as the default provider.
You can also reach the same flow from the interactive setup wizard:

.. code-block:: bash

    gptme-onboard

See :doc:`providers-supported` for the full list of supported subscription providers and
per-model options.

.. _local-models:

Local Models (No API Key Required)
-----------------------------------

To run gptme without an API key, use a local model via `Ollama <https://ollama.com>`_:

.. code-block:: bash

    # Install Ollama (see https://ollama.com), then pull a model
    ollama pull llama3.1:8b

    # Run the server in the background or a separate terminal, with a context
    # window that gptme's instructions fit in (Ollama's default is too small)
    OLLAMA_CONTEXT_LENGTH=32768 ollama serve

    # Check that gptme can see the local server (probes /v1/models)
    gptme providers list

    # Use with gptme (for another server or port, set OPENAI_BASE_URL)
    gptme "hello" -m local/llama3.1:8b

.. important::

   **Raise the context window.** gptme's instructions and tools take about 11,000
   tokens. With less than 24 GB of VRAM, Ollama gives a model 4,096 and cuts off the
   rest without an error, so the model answers without having read the instructions.
   If Ollama already runs as an app or a service, set the window
   `there <https://docs.ollama.com/context-length>`_.

   The window needs memory too: at 32768 tokens about 4 GB, on top of the 5 GB for
   ``llama3.1:8b`` itself.

Very small models such as ``llama3.2:1b`` run on almost any machine, but they can't
handle gptme's tools: use one to check the connection, not to work with.

.. tip::

   Local models work well for simple tasks and private workflows. For complex multi-step
   coding work, API-based models (Claude, GPT-4o) give better results.

   If gptme shows an error about the summary model, configure ``model.summary`` in
   :doc:`config` to point to a local model, or pass ``-m local/MODEL_NAME`` to use the
   same model for both chat and summaries.

See :doc:`providers-supported` for Groq and all other built-in provider options, or :doc:`providers-custom`
for Ollama, vLLM, and custom server setup.

Free Cloud Providers (No Credit Card Required)
----------------------------------------------

Several cloud providers offer free tiers that work with gptme out of the box.

**OpenRouter** (recommended: one browser sign-in, no credit card)

OpenRouter aggregates free model tiers behind one API key. The ``:free`` catalog
**rotates** — last month's model id is often gone. Prefer the free router, and
pin a specific ``:free`` model only after you have confirmed it is still listed.

On a fresh install, start ``gptme`` and choose **OpenRouter** in the startup
provider setup. gptme opens the browser OAuth flow before entering the chat.
On an already configured installation, you can instead run
``/account setup openrouter`` inside a session.

.. warning::

   Both sign-in paths save gptme's recommended OpenRouter model as your default,
   and that model is **not free**: requests to it use OpenRouter credits. If
   setup drops you into a chat, exit it without sending
   a message. Then pass the free router explicitly with ``-m`` as shown below.
   Forgetting ``-m`` in a new session can consume your OpenRouter credits, or
   fail if your account cannot pay for the request.

To make the free router the default for new sessions, set ``default`` under
``[models]`` in ``~/.config/gptme/config.toml`` (edit the existing section if
present):

.. code-block:: toml

    [models]
    default = "openrouter/openrouter/free"

Explicit model flags, saved chat models, and environment/workspace model
settings can override this global default; see :ref:`how-model-selection-works`.

Then use the free router:

.. code-block:: bash

    # OpenRouter model id is openrouter/free
    gptme "hello" -m openrouter/openrouter/free

    # Pin a currently listed free model (catalog rotates)
    gptme "hello" -m openrouter/cohere/north-mini-code:free

The doubled ``openrouter/openrouter/free`` is intentional: gptme's
``<provider>/<model>`` split plus OpenRouter's own ``openrouter/free`` model id.
``-m openrouter/free`` sends ``model=free`` and 404s.

Verified 2026-08-28 (chat + gptme ``shell`` tool, shared free pool):

- ``openrouter/openrouter/free`` — 200k ctx, tools work. Recommended default.
- ``openrouter/cohere/north-mini-code:free`` — 256k ctx, tools work.

Shared-pool ``:free`` endpoints 429 often (Gemma 4 and GLM-5.2 did during the
same probe). Retry, pick another listed model, or add your own provider key at
https://openrouter.ai/settings/integrations. Omitting ``:free`` routes to paid
inference. Current catalog: https://openrouter.ai/models?max_price=0

**Google Gemini** (generous free quota, 1 M token context)

.. code-block:: bash

    # Get a free API key at https://aistudio.google.com/apikey (no credit card)
    export GEMINI_API_KEY="your-key"
    gptme "hello" -m gemini  # uses the current recommended Gemini model

**Groq** (fast, but the free plan is small)

.. code-block:: bash

    # Get a free API key at https://console.groq.com/keys (no credit card)
    export GROQ_API_KEY="your-key"
    gptme "hello" -m groq --system short -t shell,patch,save

Groq's free plan allows `8,000 tokens a minute and 100 requests a day
<https://console.groq.com/docs/rate-limits>`_. gptme's default instructions and tools use
nearly all of those tokens in the first message, so this command loads short instructions
and three tools (about 1,500 tokens). Every step gptme takes is a request. For longer work,
use a paid Groq plan or one of the providers above.

.. tip::

   Free cloud tiers give better results than local small models for most tasks, while still
   requiring zero spend. OpenRouter is the fastest path: one browser sign-in stores
   the key, then select the free router with ``-m openrouter/openrouter/free``
   (the saved default model is paid).

   For truly private workflows, prefer :ref:`local models <local-models>` or a self-hosted
   server. Cloud providers receive your prompts on their infrastructure.


Next Steps
----------

- Match your task to a safe execution surface with :doc:`howto/choose-workflow`
- Read the :doc:`usage` guide
- Try the :doc:`examples`
- Learn about available :doc:`tools`
- Explore different :doc:`providers`
- Use the :doc:`web UI <webui>`, served by the :doc:`server`

Support
-------

For any issues, please visit our `issue tracker <https://github.com/gptme/gptme/issues>`_.
