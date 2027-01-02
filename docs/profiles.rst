:audience: power-user

Agent Profiles
==============

A profile is a named preset for an agent. It combines:

- a **system prompt** addition that sets the agent's role and focus,
- a **tool allowlist** that limits which tools are loaded, and
- **behavior rules** such as read-only or no network access.

Use a profile to run a restricted session, or to give a :doc:`subagent <tools/subagent>` a
clear role.

Using a profile
---------------

Start a session with a profile, and list or inspect the available profiles:

.. code-block:: bash

    gptme --agent-profile explorer "summarize how authentication works in this repo"

    gptme-util profile list
    gptme-util profile show explorer

Subagents take a profile too:

.. code-block:: python

    subagent("reviewer", "Review the PR diff for correctness issues", profile="verifier")

Tool restrictions are hard-enforced in the CLI (``--agent-profile``) and for
subagents in thread mode: only the allowed tools are loaded, so the model can't
call the others. ``read_only`` is enforced too: it drops the tools that can write
(``save``, ``patch``, ``append``, ``shell``, ``ipython``, ``computer`` and others), even
if the profile lists them. It stays in force when you continue the conversation in the web
UI, the TUI or an editor. ``no_network`` is soft: it is expressed in the system
prompt, not enforced at the tool level.

``--tools`` changes the profile's tools for a session. ``--tools +chats`` adds to the
profile's list, ``--tools=-chats`` removes a tool it names, and an exact list replaces it.
A subtraction is rejected if a surviving glob can still select that tool, or a
hint or tool-file selector makes its removal uncertain. Use exact tool names in
that case; the CLI does not silently retain a requested exclusion.
A profile that omits ``tools`` uses the default tools, so ``+tool`` and ``-tool``
still add to and remove from the defaults. An explicit ``tools = []`` starts
with no tools instead. A profile's list can itself be relative to the defaults,
such as ``["-shell"]``; ``--tools +watch`` then gives the defaults without
``shell`` and with ``watch``. A bare ``--tools +`` keeps either starting selection
unchanged; a bare ``--tools -`` is invalid. If the profile's list is a preset
such as ``["read-only"]``, a relative option expands it first: ``--tools=-read``
removes ``read`` and saves the resulting empty list. The saved profile name
remains unchanged, so its behavior rules still apply when the conversation is
resumed without ``--agent-profile``. A ``read_only`` profile still drops the
tools that can write:

.. code-block:: bash

    gptme --agent-profile isolated --tools +chats "find where we discussed this file"

``gptme-server serve --default-profile`` applies only the profile's system prompt to
new conversations. Limit the server's tools with its own ``--tools`` option.

Built-in profiles
-----------------

.. list-table::
   :header-rows: 1
   :widths: 15 30 20 35

   * - Profile
     - Tools
     - Behavior
     - Use case
   * - ``default``
     - All
     -
     - The standard gptme experience
   * - ``developer``
     - All
     -
     - Full development capabilities
   * - ``explorer``
     - ``read``, ``chats``
     - Read-only, no network
     - Read-only exploration of a codebase
   * - ``researcher``
     - ``browser``, ``read``, ``screenshot``, ``chats``
     - Read-only
     - Web research without modifying local files
   * - ``verifier``
     - ``read``, ``chats``
     - Read-only, no network
     - Review and verify other agents' work from code and recorded output
   * - ``isolated``
     - ``read``
     - Read-only, no network
     - Processing potentially untrusted content
   * - ``computer-use``
     - ``computer``, ``browser``, ``vision``, ``ipython``, ``shell``, ``jobs``
     -
     - UI automation: structured browser interaction for web, screenshots for native apps
   * - ``browser-use``
     - ``browser``, ``screenshot``, ``vision``, ``ipython``, ``shell``, ``jobs``
     -
     - Web browsing and testing

Run ``gptme-util profile show <name>`` to see a profile's full system prompt.

Profiles for subagents
----------------------

A subagent's profile is resolved in this order:

1. An explicit ``profile=`` argument (highest priority).
2. The profile for a ``role=`` argument, e.g. ``role="verify"`` → ``verifier``.
3. Auto-detection from the ``agent_id``, when it matches a profile name or alias
   (e.g. ``"verify"`` → ``verifier``).
4. No profile: the subagent keeps the default tools.

So naming a subagent after a profile is enough to apply it:

.. code-block:: python

    # Desktop interaction (mouse, keyboard, screenshots)
    subagent("computer-use", "Click the Submit button and screenshot the result")

    # Typed delegation: verifier profile, run in a subprocess with a throwaway worktree
    subagent("my-reviewer", "Check that the refactor passes all tests", role="verify")

``role="verify"`` also sets ``use_subprocess=True`` and ``isolated=True`` by default,
so the verifier can't accidentally modify the parent workspace; explicit
``use_subprocess`` and ``isolated`` arguments override these defaults. A
``read_only`` profile also has the write-capable tools dropped at spawn time
(``save``, ``patch``, ``append``, ``shell``, ``ipython``, ``computer``), so it
cannot write files even if its own allowlist names them. ``no_network`` remains
prompt-level.

Custom profiles
---------------

Define your own profiles in ``~/.config/gptme/profiles/`` as Markdown or TOML files.
If both define the same name, the Markdown file wins.

In a Markdown profile, YAML front matter holds the metadata and the body becomes
the system prompt:

.. code-block:: markdown

    ---
    name: reviewer
    description: Careful code reviewer
    tools:
      - read
      - chats
    behavior:
      read_only: true
    ---

    You are a careful code reviewer. Focus on correctness and test coverage.

A TOML profile uses the same fields, with ``system_prompt`` as a key:

.. code-block:: toml

    name = "reviewer"
    description = "Careful code reviewer"
    system_prompt = "You are a careful code reviewer. Focus on correctness and test coverage."
    tools = ["read", "chats"]

    [behavior]
    read_only = true

``name`` and ``description`` are required. Omit ``tools`` to use the default
tools; an empty list allows none.
