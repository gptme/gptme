:audience: developer

Command Guards
==============

``gptme.guards`` judges a shell command before it runs, for gptme and for other
agent harnesses. The rules catch common mistakes. They are **not a sandbox**:
git, tmux or gh hidden behind ``bash -c``, ``eval`` or an alias is out of scope.

Rules
-----

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Rule id
     - Denies
   * - ``tmux-kill-server``
     - ``tmux kill-server`` without ``-L``/``-S`` (or with one that still reaches
       your server), and ``pkill``/``killall`` of tmux. ``TMUX_TMPDIR`` does not
       help, because ``$TMUX`` takes precedence over it.
   * - ``shell-denylist``
     - Destructive commands, and broad staging: ``git add -A``/``-u``/``.`` and
       ``git commit -a``. Broad staging is allowed in a repository without
       commits, and in one with ``git config safety.allowBroadStaging true``. In
       a shared checkout ``git-shared-checkout`` still refuses it.
   * - ``git-shared-checkout``
     - Whole-tree operations (``stash``, ``reset``, ``reset --hard``,
       ``clean -f``, ``checkout .``, ...) in repos with
       ``git config safety.sharedCheckout true``.
   * - ``git-shared-stash``
     - Writes to the stash stack in a repo with linked worktrees.
   * - ``git-unverifiable``
     - Guarded git commands whose target directory or syntax cannot be determined.
       A prefix ``GIT_DIR=/path git ...`` and ``git --git-dir=/path`` are
       followed.
   * - ``gh-body-quoting``
     - ``gh`` commands whose text the shell would expand, and ``gh`` commands
       using redirections, substitutions or wrappers. Use single quotes or
       ``--body-file``.

The git rules catch accidental commands in their usual spellings. They are not a
sandbox: git run through ``bash -c``, ``eval``, a variable command name
(``$g reset``) or ``$'...'`` quoting is not recognised. A path held in a
variable (``git checkout -- "$f"``) is treated as one path, not the whole tree.
Neither ``export GIT_DIR=...`` nor ``env -S`` is modelled.

Inside gptme
------------

These rules are part of the :ref:`guardrail hook <guardrails-hook>`, so
``GPTME_GUARDRAILS`` selects ``shadow`` (default, log only), ``enforce`` or
``off``. gptme also applies its destructive-command, secret-path and
credential-output rules. Those are **not yet** part of ``gptme.guards``, so
other harnesses do not get them.

Other harnesses
---------------

``gptme-util guard check --format claude|codex|agy`` reads the harness's
PreToolUse JSON on stdin and answers in its format. It always enforces: wiring
it up is the opt-in.

Claude Code (``~/.claude/settings.json``):

.. code-block:: json

   {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
     {"type": "command", "command": "gptme-util guard check --format claude"}
   ]}]}}

Codex (``~/.codex/hooks.json``; approve the hook with ``/hooks`` before it runs):

.. code-block:: json

   {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
     {"type": "command", "command": "gptme-util guard check --format codex"}
   ]}]}}

Codex does not support asking for approval from a hook, so ``ask`` decisions are
sent as ``deny``.

Antigravity (``~/.gemini/config/hooks.json`` or ``.agents/hooks.json``):

.. code-block:: json

   {"command-guard": {"PreToolUse": [{"matcher": "run_command", "hooks": [
     {"type": "command", "command": "gptme-util guard check --format agy"}
   ]}]}}

Use an absolute path to ``gptme-util`` if the harness does not share your
``PATH``. A hook that cannot start does not block anything.

Adding rules
------------

Agent-specific policy belongs in your own package. Register a rule through the
``gptme.guards`` entry-point group:

.. code-block:: toml

   [project.entry-points."gptme.guards"]
   no-force-push = "my_agent.guards:no_force_push"

.. code-block:: python

   from gptme.guards import Decision

   def no_force_push(command, cwd, env):
       if "push --force" in command:
           return Decision("deny", "Use --force-with-lease.", "no-force-push")
       return None

A rule that raises denies the command. A plugin that fails to load is logged and
skipped. Keep rules import-light: they run on every shell command.
