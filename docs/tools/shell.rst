:audience: power-user

Shell
=====

.. automodule:: gptme.tools.shell
    :members:
    :noindex:

Shell State and Background Jobs
-------------------------------

CLI foreground calls share a persistent Bash session: directory changes,
exported variables and shell-local variables remain available to later calls.
Server requests use independent shells. A completed foreground directory change
is passed to later requests on the same conversation branch, including relative
file tools; exported variables and other Bash state are not passed between
requests. The configured workspace and sandbox root do not change. Runtime cwd
resets when the last conversation session ends, the server restarts, the
workspace changes, or the directory disappears. Concurrent cwd changes use
first-publish-wins; interrupted, failed and promoted calls do not publish cwd.
Automatic promotion also leaves serial follow-on tools at the last completed
foreground cwd, rather than adopting the running command's prefix directory.

A foreground command that finishes with a nonzero exit code still retains
its completed cwd changes. Step-time lookup of ``gptme.toml``, lessons, skills
and the Git root uses that cwd. The configured workspace and sandbox root
remain fixed.

There are three distinct ways for work to continue in the background:

- **Explicit background calls** (the structured ``background: true`` parameter)
  start a separate Bash process with the working directory and supported user
  variables, exported or not, that the foreground shell has at that moment.
  Scalars, indexed arrays and associative arrays transfer, including their
  export, integer and case-conversion attributes. Readonly variables, name
  references, Bash runtime variables (including names beginning with ``BASH``),
  and gptme's ``__gptme_`` helpers do not transfer. Functions, aliases and shell
  options do not transfer either, and nothing a job changes comes back.
- **Automatic foreground promotion** leaves the already-running command in its
  existing shell when it exceeds the soft timeout. It does not relaunch that
  command using the explicit-background inheritance rules. It keeps the hard
  timeout (``GPTME_SHELL_TIMEOUT``, 1200 seconds per command by default); the
  promotion message reports the current command's remaining time. For longer
  work, use ``background: true`` from the start, which has no shell timeout.
- **Bash job control** (``command &``) launches from the current shell and inherits
  its state at launch. It is not the structured ``background`` parameter.
  When a server tool worker ends with Bash jobs still running, their shell is
  transferred to a managed job until they finish, rather than killed with the
  worker. This shell cannot publish later background cwd changes.
  In a persistent Bash session, hard-timeout recovery first stops child
  processes started by the timed-out tool call, including jobs on earlier
  lines of that call. It protects jobs from previous calls. If Bash does not
  respond, recovery tries again. When no child from the timed-out call is
  visible (for example, Bash may be blocked in a ``wait`` for an earlier job),
  the retry may stop earlier jobs to keep the session alive. If no child is
  visible at all, Bash itself is stuck, so recovery skips the retry. If Bash
  still does not respond, recovery restarts the shell. Under a ``bwrap`` or
  ``firejail`` sandbox, recovery applies to the Bash inside the sandbox, not
  the wrapper process.

Collection uses a private temporary directory, not command output. A sandboxed
shell can't see the system's, so that directory is then in the pinned workspace.
The collecting child has a 64 MiB address-space limit and a file-size limit;
Python reads at most 1 MB (or a quarter of ``GPTME_SHELL_MAX_OUTPUT_BYTES``, if
that is less). No complete dump is buffered in Bash. If collection fails, hits
a limit, cannot write to that directory, or the platform cannot enforce those
limits, the job starts with the environment of the gptme process and the start
message says so. Windows and macOS currently always use that fallback; macOS
does not enforce the address-space limit used by this collector.

After successful collection, any failed variable assignment or failure to enter
the foreground's directory stops the job before the command runs, with an error
message. It never runs with partially restored variables or in another checkout.

Managed jobs report their completion automatically, and are stopped when
the gptme session ends: start an app that should outlive it in another terminal.
Control them with the
:doc:`jobs <jobs>` tool (``job_output``, ``job_wait``, ``job_stop``,
``jobs_list``): typed calls with nothing to parse. The shell runs everything as
Bash, so ``kill``, ``jobs``, ``wait`` and ``output`` are Bash's own, where ``N``
is a PID. A bare legacy control such as ``kill 2`` that names a managed job is
answered once with a pointer to the jobs tool before it runs as Bash. A Bash
``kill``, ``pkill`` or ``killall`` that statically targets gptme itself, one of
its ancestors, or PID 1 is refused.

Command Confirmation
--------------------

Not every shell command requires user confirmation. gptme uses a three-tier
model:

**Allowlisted commands** are *eligible* for auto-confirmation (no prompt).
The command name is not enough on its own: arguments, flags, and shell
syntax still have to pass the safety checks below. Names considered
eligible:

.. code-block:: text

    ls  stat  cd  cat  pwd  echo  head  find  rg  ag  tail  grep
    wc  sort  uniq  cut  file  which  type  tree  du  df

Even with one of those names, a prompt is still required when the command
has:

- File redirections (``ls > files.txt``, ``echo x >> out``)
- Sensitive paths (``cat /etc/shadow``, ``ls /root``)
- Command substitution (``echo $(whoami)``, backticks)
- Unpermitted flags (``find . -delete``, ``rg --pre``, ``sort -o``)

**Transparent wrappers** are stripped before the allowlist check, so wrapping
an allowlisted command with a timing or resource-limit prefix does not
itself require a prompt. Recognised wrappers:

.. code-block:: text

    time [−p]
    timeout [options] <duration>
    nohup
    nice [−n <adj>]
    stdbuf [−i/−o/−e <mode>]
    env [−i / −u VAR]   (bare env, without NAME=value)
    command [−p]
    builtin

For example, ``timeout 60 grep -r foo /var/log`` is judged as ``grep`` and
runs without a prompt *if* ``grep`` also passes the checks above. Variables
(``PATH=. ls``) are deliberately **not** treated as transparent — they
change what the command does and are always gated.

**Denied commands** are blocked outright and never executed. These match
specific command-text patterns, not every equivalent spelling:

- ``git add .`` / ``git add -A`` / ``git commit -a`` — bulk staging
- Destructive git: ``git reset --hard``, ``git clean -f``, ``git push -f``
- A recursive ``rm`` (``-rf``, ``-fr``, ``-r -f``, ``--recursive``) of ``/``, a
  home folder (``~``, ``$HOME``, or a full path such as ``/home/bob``, also another
  user's), a folder above it, everything in one of them (``~/*``), or a bare ``*``,
  also as one of several targets: ``rm -rf build ~/``. Anything more specific, such as ``rm -rf *.tmp`` or
  ``rm -rf ~/.cache/thumbnails``, reaches the confirmation prompt.
- ``chmod 777``
- ``pkill`` / ``killall``
- Piping to shell interpreters: ``... | bash``, ``... | python3``

Everything else falls through to the normal confirmation prompt.

Command Parsing
---------------

Since v0.34.0, gptme uses `tree-sitter-bash
<https://github.com/tree-sitter/tree-sitter-bash>`_ as the **primary** parser
to split multi-command scripts into individual commands for sequential
execution and to detect background operators (``&``). ``bashlex`` remains a
compatibility fallback when tree-sitter reports a parse error or a generated
split fails syntax validation — which is why some scripts can still receive
the legacy splitting behavior.

The former ``bashlex``-only parser could not handle several common constructs
(``time``, ``timeout``, process substitution ``<(…)``, arithmetic expansion
``$(( ))``) and reported them as syntax errors to the model.

The allowlist and denylist checks always operate on the **raw command text**
and are unaffected by the parser.
