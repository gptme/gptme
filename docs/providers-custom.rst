:audience: power-user

Custom and Local Providers
==========================

This page covers **Ollama**, **LM Studio**, **vLLM**, and any other
OpenAI-compatible server — plus how to declare a reusable
``[[providers]]`` block in your config so gptme can find them by name.

For the full list of built-in providers and API keys, see :doc:`providers-supported`.

Ollama (local)
--------------

`Ollama <https://ollama.com/>`_ runs LLMs on your machine. gptme connects through
Ollama's OpenAI-compatible API.

**Quick start:**

.. code-block:: sh

    # Install Ollama (https://ollama.com/download)
    ollama pull llama3.2:3b
    OLLAMA_CONTEXT_LENGTH=32768 ollama serve

    OPENAI_BASE_URL="http://127.0.0.1:11434/v1" gptme 'hello' -m local/llama3.2:3b

.. important::

   Without ``OLLAMA_CONTEXT_LENGTH``, Ollama gives a model a window of 4,096 tokens on
   machines with less than 24 GB of VRAM. gptme's instructions and tools take about
   11,000. Ollama either refuses the prompt (HTTP 400) or cuts off what doesn't fit
   from the start without an error. If it already runs as an app or a service, set the
   window `there <https://docs.ollama.com/context-length>`_; ``ollama ps`` shows the
   one in use.

**Persistent config** (``~/.config/gptme/config.toml``):

.. code-block:: toml

    [env]
    OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
    MODEL = "local/llama3.2:3b"

Or use a named provider entry (see `Configuration`_ below):

.. code-block:: toml

    [[providers]]
    name = "ollama"
    base_url = "http://127.0.0.1:11434/v1"
    default_model = "llama3.2:3b"

Then: ``gptme 'hello' -m ollama/llama3.2:3b``

**Model name format:** The name after ``local/`` (or ``ollama/``) must match
``ollama list`` exactly, including the ``:tag`` suffix.

.. code-block:: sh

    ollama list
    gptme 'hi' -m local/llama3.2:3b       # correct
    gptme 'hi' -m local/llama3.2          # wrong if the tag is 3b, not latest

**Common errors:**

+---------------------------+----------------------------------+------------------------------------------+
| Error                     | Cause                            | Fix                                      |
+===========================+==================================+==========================================+
| Connection refused :11434 | Ollama not running, or your      | ``ollama serve``, or set                 |
|                           | server is another one            | ``OPENAI_BASE_URL`` to its address       |
+---------------------------+----------------------------------+------------------------------------------+
| Unknown model X (warning) | Model not in gptme's known list  | Harmless; the model still works          |
+---------------------------+----------------------------------+------------------------------------------+
| Answers miss the question | Ollama's default window is too   | ``OLLAMA_CONTEXT_LENGTH=32768 ollama     |
| ("read only 2,050 of      | small and cut off gptme's        | serve``, or the setting in the app       |
| about 11,000 tokens")     | instructions                     |                                          |
+---------------------------+----------------------------------+------------------------------------------+
| "does not support tools"  | Model has no native tool calls   | ``gptme --tool-format markdown``         |
+---------------------------+----------------------------------+------------------------------------------+
| "process has terminated:  | Not enough memory for the model  | A smaller model, or a window of 16384    |
| signal: killed"           | and its context window           | instead of 32768                         |
+---------------------------+----------------------------------+------------------------------------------+
| Tool use fails or loops   | Window too small (see above), or | Use 7B+ (e.g. ``llama3.1:8b``, Mistral)  |
|                           | model too small for tool format  |                                          |
+---------------------------+----------------------------------+------------------------------------------+

.. note::

   Models under ~7B parameters rarely follow gptme's tool protocol reliably.
   For agent-style work, prefer at least ``llama3.1:8b`` or ``mistral:7b-instruct``.

**Verify tool use is working:**

After setup, run a real tool call to confirm the full stack works (not just text):

.. code-block:: sh

    OPENAI_BASE_URL="http://127.0.0.1:11434/v1" \
      gptme 'list the files in the current directory' -m local/llama3.1:8b

If gptme runs a shell command and shows real filenames, tool calling works. If the
model just *describes* what it would do without executing anything, the model is
too small or not following the tool protocol — try a larger or more capable model.

LM Studio (local)
-----------------

`LM Studio <https://lmstudio.ai/>`_ is a desktop app for running models locally.
It exposes an OpenAI-compatible server that gptme connects to directly.

**Quick start:**

1. Download `LM Studio <https://lmstudio.ai/>`_ and open it

2. In the **Models** tab, download a 7B+ instruction model
   (e.g. *Llama 3.1 8B Instruct Q4_K_M* — a good balance of speed and tool use)

3. Open the **Local Server** tab (``↔`` icon), load the model, and click **Start Server**

.. code-block:: sh

    # Default server address — no API key required
    OPENAI_BASE_URL="http://localhost:1234/v1" gptme 'hello' -m local/lmstudio

**Named provider config** (``~/.config/gptme/config.toml``):

.. code-block:: toml

    [[providers]]
    name = "lmstudio"
    base_url = "http://localhost:1234/v1"
    default_model = "local-model"

Then: ``gptme 'hello' -m lmstudio``

.. note::

   LM Studio's server serves whichever model is currently loaded, regardless of
   the model name sent in requests. The ``default_model`` value is required by
   gptme's provider resolution — any string works as a placeholder since LM
   Studio ignores the model name in requests (and echoes it back in responses).

**Common errors:**

Connection refused :1234
  **Cause:** Server not started
  **Fix:** Open LM Studio → Local Server → Start

"This is too long for the model", already at the first message
  **Cause:** The model's context window is smaller than gptme's instructions, about
  11,000 tokens
  **Fix:** Give it 32768 or more: **My Models** → gear icon next to the model, or
  ``lms load <model> --context-length 32768``

Empty or broken responses
  **Cause:** No model loaded in server tab
  **Fix:** Load a model before starting the server

Tool use fails or loops
  **Cause:** Model too small for tool format
  **Fix:** Use a 7B+ instruction-tuned model; or try a different tool format (``gptme --tool-format xml``)

Auto-discovery
---------------

``gptme providers list`` probes well-known local OpenAI-compatible endpoints and
reports what it finds — including candidates that are not running:

- Ollama: ``GET http://127.0.0.1:11434/v1/models``
- LM Studio: ``GET http://127.0.0.1:1234/v1/models``

Detection is an HTTP GET of the real ``/v1/models`` path (the OpenAI models
list), not a port-open check and not Ollama's native ``/api/tags``. A process
listening on the port that is not OpenAI-compatible is listed with a reason
rather than silently skipped.

Auto-discovery never writes config. Use ``gptme providers add`` (or a
``[[providers]]`` block) to persist a provider. Disable probes with
``GPTME_NO_LOCAL_DISCOVERY=1`` or ``gptme providers list --no-discover``.

.. code-block:: sh

    gptme providers list
    gptme providers list --json

Remote endpoints
----------------

Any OpenAI-compatible remote endpoint works as a named ``[[providers]]`` entry,
for example a model gateway run by your organisation:

.. code-block:: toml

    [[providers]]
    name = "mygateway"
    base_url = "https://llm.example.com/v1"
    api_key_env = "MYGATEWAY_API_KEY"
    default_model = "my-model"

.. code-block:: sh

    MYGATEWAY_API_KEY="your-key" gptme "hello" -m mygateway/my-model

.. warning::

   A provider sees everything gptme sends it, including your code, command output
   and any secrets in them, and its responses decide which commands gptme proposes
   to run. Only use an operator you would trust with that access.

This page does not list hosted gateways, because a listing would read as an
endorsement. To share an integration for one, publish a provider plugin: see
:doc:`providers-integration`.

vLLM and OpenAI-compatible servers
-----------------------------------

Any server exposing ``/v1/chat/completions`` works with the ``local/`` prefix or a
named ``[[providers]]`` entry.

**Example (vLLM):**

.. code-block:: sh

    python -m vllm.entrypoints.openai.api_server \
      --model meta-llama/Llama-3.1-8B-Instruct \
      --port 8000

    OPENAI_BASE_URL="http://localhost:8000/v1" \
      gptme 'hello' -m local/meta-llama/Llama-3.1-8B-Instruct

vLLM rejects tool calls unless it is started with ``--enable-auto-tool-choice`` and the
``--tool-call-parser`` for your model
(`vLLM docs <https://docs.vllm.ai/en/latest/features/tool_calling.html>`__). Without
them, add ``--tool-format markdown`` to the ``gptme`` command.

**Example (llama.cpp):**

.. code-block:: sh

    # -c is the context window: gptme's instructions alone take about 11,000 tokens
    llama-server -m model.gguf -c 32768 --port 8080

    OPENAI_BASE_URL="http://localhost:8080/v1" gptme 'hello' -m local/model

**Or as a named provider entry:**

.. code-block:: toml

    [[providers]]
    name = "vllm"
    base_url = "http://localhost:8000/v1"
    default_model = "meta-llama/Llama-3.1-8B-Instruct"

.. code-block:: sh

    VLLM_API_KEY="none"   # vLLM often needs no auth
    gptme 'hello' -m vllm/meta-llama/Llama-3.1-8B-Instruct

**Tokenizer in airgapped environments**

gptme may fetch the OpenAI ``cl100k_base`` tokenizer to count tokens. Offline, that
can time out with errors mentioning ``openaipublic.blob.core.windows.net``.

When the fetch fails, gptme falls back to a character-based estimate
(~4 chars/token) in both source and PyPI installs. The fetch is bounded by
``GPTME_TIKTOKEN_TIMEOUT`` (default 5 seconds); set it to ``0`` to skip
tiktoken entirely and always use the estimate.

Pre-caching tiktoken while online is an optimisation, not a requirement: it
avoids the first-use stall and the character-based fallback. Counts can still
be approximate for local models without a matching tiktoken encoding.

.. code-block:: sh

    pip install tiktoken
    python3 -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

.. note::

   The fallback keeps gptme working offline, but the character-based estimate is
   approximate — it can be noticeably off near context limits or when comparing
   token costs.

Configuration
-------------

Add custom providers to ``~/.config/gptme/config.toml``:

.. code-block:: toml

    [[providers]]
    name = "vllm-local"
    base_url = "http://localhost:8000/v1"
    default_model = "meta-llama/Llama-3.1-8B"

    [[providers]]
    name = "azure-gpt4"
    base_url = "https://my-azure-endpoint.openai.azure.com/openai/deployments"
    api_key_env = "AZURE_API_KEY"
    default_model = "gpt-4"

**Configuration fields:**

================== ======== ====================================================
Field              Required Description
================== ======== ====================================================
``name``            Yes      Provider identifier used in model selection
``base_url``        Yes      Base URL for the OpenAI-compatible API
``api_key``         No       API key directly in config (not recommended)
``api_key_env``     No       Environment variable name containing the API key
``default_model``   No       Default model when only provider name is specified
``tool_format``     No       Provider-wide tool format: ``tool`` (native),
                             ``markdown`` or ``xml``. The first-start setup sets
                             it from the selected local model's capabilities
================== ======== ====================================================

**API key resolution order:**

1. ``api_key = "key-here"`` (not recommended for security)
2. ``api_key_env = "MY_API_KEY"``
3. ``${PROVIDER_NAME}_API_KEY`` (e.g. ``VLLM_API_KEY`` for a provider named ``vllm``)

If none of these gives a key, gptme takes the server for one that needs no key, such as
Ollama, LM Studio or a server on your own network. So for a provider that does need a
key, always set ``api_key_env``, even to the name that gptme would try by itself. gptme
can then tell you that the key is missing, instead of sending requests that the server
refuses.

To check the address and the key:

.. code-block:: sh

    gptme-util providers test azure-gpt4

**Listing configured providers:**

.. code-block:: sh

    gptme-util providers list

Setting a default model
-----------------------

**Environment variable:**

.. code-block:: sh

    export MODEL="local/llama3.2:3b"
    gptme 'hello'

**Global config** (recommended — see :doc:`config`):

.. code-block:: toml

    [models]
    default = "ollama/llama3.2:3b"

**Project config** (``gptme.toml`` in the repo root):

.. code-block:: toml

    [env]
    MODEL = "local/llama3.2:3b"

Backward compatibility
----------------------

The existing ``local`` provider continues to work using the ``OPENAI_BASE_URL``
and ``OPENAI_API_KEY`` environment variables. No changes are required for
existing configurations.

Related discussions
-------------------

Community threads and issues that motivated this page:

- `Ollama setup <https://github.com/gptme/gptme/discussions/177>`_
- `Llama 3.1 70B <https://github.com/gptme/gptme/discussions/178>`_
- `vLLM tokenizer timeouts <https://github.com/gptme/gptme/discussions/559>`_
- `Custom providers feature request <https://github.com/gptme/gptme/issues/673>`_
- `Requesty provider support <https://github.com/gptme/gptme/issues/514>`_
- `AI/ML provider support <https://github.com/gptme/gptme/issues/548>`_
- `Chutes provider support <https://github.com/gptme/gptme/issues/555>`_
