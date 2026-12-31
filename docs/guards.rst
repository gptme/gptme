:audience: developer

Command Guards
==============

``gptme.guards`` judges a shell command before it runs, for gptme and for other
agent harnesses. The rules catch common mistakes. They are **not a sandbox**:
a command hidden behind ``bash -c``, ``eval`` or an alias, or spelled differently
to get around a rule, is out of scope. Some rules look inside ``bash -c '...'``
anyway; the table says so where it matters.

Rules
-----

The table says which commands a rule matches. Inside gptme a match only gives a
warning, unless you set ``GPTME_GUARDRAILS=enforce`` (see `Inside gptme`_).

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Rule id
     - Denies
   * - ``shell-denylist``
     - Bulk git staging (``git add .``/``-A``, ``git commit -a``), destructive git
       (``reset --hard``, ``clean -f``, force-push without ``--force-with-lease``,
       ``filter-branch``), ``rm -rf`` of ``/`` or ``*``, ``chmod 777``,
       ``pkill``/``killall``, and piping into ``bash``/``sh`` (or into
       ``python``, ``perl``, ``ruby`` or ``node`` when the pipe would be the
       program).
   * - ``secret-path``
     - Shell commands that read secret locations: ``~/.ssh``, ``~/.aws``,
       ``~/.gnupg``, ``~/.kube``, ``~/.config/gh``, ``~/.config/gptme``,
       ``/etc/shadow`` and similar, plus ``.env`` files, ``config.local.toml``,
       login files such as ``.npmrc``, ``.netrc`` and ``credentials.json``,
       ``.pem``/``.key``-style files and globs that expand to them, also inside
       ``bash -c '...'``. A recursive search is denied only if it would print a
       value from such a file. Inside gptme, the file tools (``read``, ``save``,
       ``append``, ``patch`` and the like) may open files in the ``memory``,
       ``lessons`` and ``skills`` folders of ``~/.config/gptme``. Shell commands,
       Python code and ``rag_index`` may not.
   * - ``credential-output``
     - Commands that print credentials: shell xtrace (``bash -x``, ``set -x``),
       environment dumps (``env``, ``printenv``, bare ``set``/``export -p``) and
       ``echo``/``printf`` of variables named like KEY, TOKEN, SECRET or PASSWORD.
       Literal ``printenv NAME`` of a non-secret name is allowed.
   * - ``tmux-kill-server``
     - ``tmux kill-server`` without ``-L``/``-S`` (or with one that still reaches
       your server), and ``pkill``/``killall`` of tmux. ``TMUX_TMPDIR`` does not
       help, because ``$TMUX`` takes precedence over it.
   * - ``verify-pipe``
     - ``pytest | tail -1 && git commit``: the pipe hides a failed check from the
       ``git commit``, ``git push`` or ``gh pr create``/``merge`` after it. Run
       the check on its own, or start with ``set -o pipefail;``. With the opt-in
       ``--rewrite`` flag and Bash/Monitor matcher described below, Claude Code
       gets a corrected command where one can be built; otherwise it is denied.
       In shell syntax the rule cannot read (``if``, ``( ... )``, ``$(...)``), it
       only refuses when it finds a known check such as ``pytest`` or ``npm test``
       before a pipe and a later publication. Other unsupported commands are
       allowed; this heuristic does not understand arbitrary shell programs.
   * - ``gh-body-quoting``
     - ``gh`` commands whose text the shell would expand, and ``gh`` commands
       using redirections, substitutions or wrappers. Use single quotes or
       ``--body-file``.
       Commands whose ``gh`` calls all only read are allowed in any syntax.

Inside gptme
------------

These rules are part of the :ref:`guardrail hook <guardrails-hook>`, so
``GPTME_GUARDRAILS`` selects ``shadow`` (default, warn only), ``enforce`` or
``off``. Every rule above is part of ``gptme.guards``, so other harnesses get
the same rules gptme does.

.. _reading-tool-calls:

Reading tool calls in your own code
-----------------------------------

For a guard, a transcript reader or a counter that looks for commands:

- Look in the arguments as well as in the call's text. A native call has its text
  in ``ToolUse.kwargs`` and ``ToolUse.content`` is empty; other harnesses send it
  as ``tool_input``. A fenced call has it in ``ToolUse.content``.
- The key depends on the tool: ``command`` for ``shell``, ``code`` for
  ``ipython``, ``content`` for ``watch`` (``kwargs.content``,
  ``tool_input.content``).
- Decide by the tool, not by the text. ``watch`` with ``run gh pr checks 42``
  runs a command. ``watch`` with ``list`` doesn't, and neither does a ``save`` or a
  note whose text is ``run gh pr checks 42``.
- Don't use the line shown in the chat. It is shortened, and looks the same for
  both kinds.
- Test both kinds. ``tests/fixtures/tool_content_previews.json`` has examples,
  with the command each one runs in ``runs``.

Other harnesses
---------------

``gptme-util guard check --format claude|codex|agy`` reads the harness's
PreToolUse JSON on stdin and answers in its format. It always enforces: wiring
it up is the opt-in.

Claude Code (``~/.claude/settings.json``):

.. code-block:: json

   {"hooks": {"PreToolUse": [{"matcher": "Bash|Monitor", "hooks": [
     {"type": "command", "command": "gptme-util guard check --format claude --rewrite"}
   ]}]}}

``--rewrite`` answers a masked check (``verify-pipe``) with a corrected command
instead of a denial. Enable it only when Claude Code runs commands in Bash
without an inherited ``lastpipe`` setting. Other shells (including zsh) can run
pipeline stages in the parent shell; the correction's subshell would lose their
state. Leave ``--rewrite`` off for those shells. The hook cannot detect the
caller's shell or inherited options from its input.

Use ``--rewrite`` only with ``Monitor`` in the matcher: with ``Bash``
alone, Claude Code also sends the commands of its Monitor tool to the hook, but
ignores a corrected command and runs the original.

``--only RULE[,RULE]`` runs just the named rules, by the ids in the table above
(a rule's registry name, ``tmux-server`` or ``gh-quoting``, also works) and any
plugin's name. A hook that replaces an older, narrower one can keep that hook's
scope this way. An unknown name exits 1 with a message instead of running no
rules; a harness treats that as a hook error and runs the tool, so a wrapper
can fall back to what it replaced.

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

Credential-hook compatibility
-----------------------------

The default ``secret-path`` policy stays content-aware. A wrapper migrating
contrib's credential-value-read hook can instead select its reach-only policy:

.. code-block:: sh

   gptme-util guard check --format claude --only secret-path --secret-policy contrib

The same selection works with ``--format codex`` and ``--format agy``, or
``check(command, secret_policy="contrib")`` in Python. It changes only the
``secret-path`` rule. It is an alternative compatibility scope, not a superset
of the default's sensitive home directories and other file names. Select the
other rules needed by the wrapper separately.

The compatibility policy refuses a known printing reader that reaches an
``.env`` variant or ``config.local.toml``, regardless of its search pattern.
Recursive searches use a bounded deep walk that retains the legacy exclusions
for ``.git``, ``node_modules``, ``.venv``, ``__pycache__`` and ``.mypy_cache``.
These directories are outside recursive inspection; naming a credential file
directly still checks it. Unresolved roots, reader settings and unmodeled
syntax retain the old hook's conservative refusals. So do ``grep`` and ``rg``
long options it does not read, such as ``--color``, ``--include`` or
``--type``, even when the search names only ordinary files. Names/counts/status operations, loading with ``source``,
basename-based file exclusions, descendant-directory exclusions and a
command-scoped ``AGENT_ALLOW_CREDENTIAL_READ=1`` or
``BOB_ALLOW_CREDENTIAL_READ=1`` remain supported. An override affects this
rule and simple command only, and cannot exempt other rules. Creating a
symbolic link to a credential file is allowed, but not in one command with
anything that could read it. This recognizes a plain
``ln`` that names the file; it does not cover every way to make a link.
Reading an existing link is refused, also after ``cd`` or ``pushd`` to a folder
that is spelled out, directly or through a spelled-out ``CDPATH``. After a change
to a folder held in a variable, only the starting folder and the spelled-out ones
are checked. Credential file names match in any case. ``grep`` is refused while
``GREP_OPTIONS`` is set to more than ``--color``.

Exclusion matching is deliberately narrower than the readers' full syntax.
Directory exclusions prune descendants, not an explicitly named search root.
File filters, including ripgrep negative globs, match basenames rather than
relative paths. Searches relying on root exclusions or path-qualified globs
can therefore be conservatively refused. Use a basename exclusion or a
narrower search root instead.

The contrib selection refuses ``ag`` and ``ack`` because it does not model
their recursive search options. This is a conservative difference from the
legacy hook, not a change to the default policy. Use ``grep`` or ``rg``, or
the command-scoped override, for these commands.

Standard repository ignore-file negations are treated conservatively as
possibly selecting hidden files, including inherited and nested settings.
The compatibility boundary still excludes resolving paths held in variables,
evaluating nested programs, hard links and copies; it is a mistake guard.
Custom Git include/exclude-file routing is not interpreted.

This policy uses the shared shell and search helpers. It does not evaluate
shell programs or simulate filesystem mutations. Unknown policy names exit 1
before stdin is read, allowing a migration wrapper to retain its old checker
until a supporting gptme version is installed. Keep that fallback until the
replacement passes the fixture corpus in its actual environment.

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

Built-in rule implementations load when they are first evaluated. A hook using
``--only`` avoids importing the other implementations, except shared helpers
its selected rules need. Plugin discovery and loading still run, including for
``--only`` calls; a plugin's imports therefore contribute to hook startup cost.
Accessing a built-in module through the package (for example,
``guards.verify_pipe``) also loads it lazily. For ordinary wheel installs, only
distributions declaring guard entry points are parsed. Duplicate distribution
names and legacy metadata use importlib's full discovery path when a guard
plugin is declared; otherwise the scan skips importing metadata. Archives and
custom distribution finders always use the full discovery path.

Verification policy plugins
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gptme.guards.verify_pipe.Policy`` lets an agent add publication helper names
and coordination claims while reusing the shared parser, pipefail proof and
Bash correction. Its ``publication(stage)`` and ``claim(stage)`` callbacks take
a tuple of parsed ``Word`` objects. They add protections; built-in publications
remain protected. A claim's failure gates any later command, even when that
command does not publish. A standalone piped claim has no later work to gate.

A stage holds every word of the command, including leading assignments and
wrappers: ``FOO=1 claim-work``, ``timeout 60 claim-work`` and
``./bin/claim-work`` all run ``claim-work``, but none has it as the first word.
Compare the base name of every word, as the built-in rules do. This also matches
a command that only mentions the name, such as
``grep claim-work notes.txt | tail; ls``.

The ``relevant(command)`` callback is a conservative text screen for the agent's
names. When it matches unread syntax containing a pipe, evaluation denies and
correction abstains. Keep literal data out of this screen where possible;
a broad screen can refuse harmless quoted text in unsupported syntax.

.. code-block:: python

   from gptme.guards import Decision, verify_pipe

   def names(stage, command):
       return any(word.value.rsplit("/", 1)[-1] == command for word in stage)

   policy = verify_pipe.Policy(
       publication=lambda stage: names(stage, "publish-result"),
       claim=lambda stage: names(stage, "claim-work"),
       relevant=lambda text: "publish-result" in text or "claim-work" in text,
   )

   def verification_policy(command, cwd, env):
       reason = verify_pipe.evaluate(command, policy=policy)
       if reason:
           return Decision("deny", reason, "agent-verification")
       return None

Register that function through ``gptme.guards`` as above. It denies in every
adapter. The standard Claude adapter's ``--rewrite`` handles the built-in
``verify-pipe`` rule only. A custom Bash adapter may call
``verify_pipe.rewrite(command, policy=policy)`` under the same Bash/Monitor and
``lastpipe`` restrictions described above. A ``None`` result preserves the
denial. Always pass the same policy to evaluation and correction.
