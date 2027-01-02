:audience: user

TUI
===

gptme ships an optional Textual-based terminal UI, ``gptme-tui``, complementary
to the plain :doc:`CLI <cli>` (which remains better suited for non-interactive
and scripted use).

.. image:: ../media/screenshots/tui.png
   :alt: gptme-tui showing a conversation, collapsed tool output, and the status bar
   :width: 100%

It addresses two long-standing UX limitations of the plain CLI
(see :issue:`569`):

- **Prompt queueing**: type and submit new prompts while the agent is working.
  They are shown dimmed in the conversation and dispatched automatically when
  the current turn finishes.

- **Compact, expandable output**: tool output is collapsed to a one-line
  summary by default (like HTML ``<details>``); click it or press
  :kbd:`Ctrl+O` to expand.

It also provides a persistent status bar showing the current model, token
usage relative to the context window, and agent state.

Asynchronous work
-----------------

Child-agent results and fired watches appear in their originating conversation
and branch, including after the agent has finished its turn. By default they
also resume an idle agent without another prompt. Progress updates are displayed
without starting generation. Unsent text and its cursor position are preserved;
results arriving during generation, a command or a confirmation wait for a safe
boundary. Results for another branch wait until you return to that branch.
In full-screen mode, lines that one ``watch stream`` delivers together share one
row, such as ``▶ Watch w9 · 5 events · …``, which expands to all of them.
Expired, failed and ended watches always keep a row of their own.

Set ``watch_autowake = false`` under ``[chat]`` in the conversation's
``config.toml`` for notification-only delivery. Tool and URL confirmations still
apply to any resumed generation. An interrupt suppresses automatic continuation.
The interactive CLI uses the same setting and preserves unsent prompt text
across the wake. Non-interactive shutdown policy is unchanged.

Inspecting and guiding child agents
-----------------------------------

Open the Work overview with :kbd:`Ctrl+T` and select a child with Enter. Its
conversation opens in the main view with the normal message and expandable tool
rendering, a child identity/state banner, and a separate composer. The parent
continues working without changing its model, tools or conversation ownership.

Enter sends guidance to a running child through its existing input queue. For a
stopped child, use ``/continue <message>`` to explicitly request a safe resume;
unsupported or ineligible resumes show an error and retain your draft. Other
slash-command text is sent to the child as text, not executed against the parent.

Escape, :kbd:`Ctrl+C`, or **Back to parent** returns to the parent without
interrupting it. Parent and child drafts are separate; returning restores the
parent's cursor and scroll position. The child view shows parent status/new
messages and any waiting confirmation. Idle parent notification wakes wait until
you return; a parent turn already running can finish in the background.

Inspection reads the child's transcript without taking its writer lock. Inline
mode opens an expanded inspection region while leaving the parent's native
terminal scrollback intact. This is child inspection/guidance, not a general
multi-conversation editor; cancellation and arbitrary parent slash commands are
not redirected to the child.

Installation
------------

The TUI requires the ``tui`` extra::

    pipx install --force 'gptme[tui]'

Usage
-----

Start a new conversation in the current directory::

    gptme-tui

Or start with a prompt, like with ``gptme`` (chain several with ``-``)::

    gptme-tui "write a script that counts lines" - "now add tests"

Pick a conversation to resume from a list (or start a new one), or resume
a specific one by name::

    gptme-tui --resume
    gptme-tui --resume <name>

Conversations are stored in the same format and location as CLI conversations,
so they can be opened interchangeably: start in the TUI, resume in the CLI
(``gptme --resume``), or vice versa (``gptme-tui -n <name>``). A resumed
conversation continues in its saved workspace, wherever you start the TUI from;
pass ``-w .`` to move it to the current directory.

To switch without leaving the conversation, use ``/restart cli`` in the TUI or
``/restart tui`` in the CLI. ``/restart web`` opens the conversation in the
:doc:`web UI <webui>` of a running ``gptme-server``
(see :doc:`commands`).

Run an ACP agent
----------------

Use ``--acp`` to run the TUI as an :doc:`ACP client <acp>`. Install both
extras and start a session with gptme or another installed agent::

    pipx install --force 'gptme[tui,acp]'
    gptme-tui --acp
    gptme-tui --acp -- "Explain the project structure"
    gptme-tui --acp "opencode acp" -w ~/project

The optional value after ``--acp`` is a **command**. Quote the whole
command, including its arguments. The TUI runs it without a shell.
Use ``--`` before a startup prompt when using the default agent.

Type a prompt and press :kbd:`Enter`. The TUI streams replies, shows tool
calls and results, and queues further prompts. When the agent asks for
permission, review the operation and press :kbd:`Ctrl+Y` to allow it once
or :kbd:`Esc` to reject it. :kbd:`Ctrl+C` cancels the turn and clears queued
prompts. A tool that has already started can keep running. The built-in
agent waits for it to finish before handling the next prompt. You can
queue a follow-up while you wait. :kbd:`Ctrl+Q` exits and prints the
session ID.

If the agent supports loading sessions, use the same agent and workspace
with ``--resume`` and the ID it returned::

    gptme-tui --acp --resume SESSION_ID
    gptme-tui --acp "opencode acp" -w ~/project --resume SESSION_ID

The agent manages its own history, slash commands, model and tools.
Configure them in the agent. Native TUI options such as ``--tools``,
``--model``, ``--no-confirm`` and ``--inline`` are unavailable in ACP mode.
The default gptme agent inherits your environment. Other commands get
the ACP SDK's limited environment, so configure credentials in the
agent or use a wrapper script.

Only start agents you trust. They can run tools directly in your account.
The TUI only prompts when the agent requests permission.

Inline mode (experimental)
--------------------------

By default the TUI runs in the alternate screen with its own scrollable chat
view. With ``--inline`` it instead renders like Claude Code: messages are
printed into the terminal's **native scrollback** while only a small live
region (streaming preview, input, status bar) stays at the bottom::

    gptme-tui --inline

Terminal/tmux scrolling then works normally, and the transcript stays in your
scrollback after exit. Prompts submitted while the agent works are listed
above the input until they are sent. Trade-offs: past tool output can't be
expanded in place (:kbd:`Ctrl+O` instead toggles whether *future* tool output
and thinking print expanded), mouse interaction is left entirely to the terminal, and
dragging the terminal narrower can leave fragments of the input area in the
scrollback.

Display settings
----------------

``/display`` changes what the TUI shows; it never changes what the model does
(for reasoning effort, see :ref:`reasoning-effort`). Run it alone to list the
current settings.

- ``/display thinking [on|off]``: model thinking. Hidden by default: a
  finished message shows a one-line placeholder, and the live preview shows
  only the response. Set ``GPTME_TUI_DISPLAY_THINKING=1`` to show it from
  startup.
- ``/display outputs [on|off]``: expand or collapse tool output.
- ``/display hidden [on|off]``: messages sent to the model but normally not
  shown, such as token-usage and time notices. Off by default; set
  ``GPTME_TUI_DISPLAY_HIDDEN=1`` to show them from startup.
- ``/display highlight [on|off]``: syntax-highlight commands in tool-call
  titles and output summaries. On by default; set
  ``GPTME_TUI_DISPLAY_HIGHLIGHT=0`` to turn it off from startup.
- ``/display grouping [on|off]``: group an agent turn's steps into one block: the agent's
  name once, each tool's output indented under the call that ran it. Output from hooks
  and other notices keeps its own block, and nothing is shown out of order.
  Off shows one block per message, as stored in the log. On by default; set
  ``GPTME_TUI_DISPLAY_GROUPING=0`` to turn it off from startup. Full-screen mode
  only.

:kbd:`Ctrl+O` is the shorthand for both: it expands tool output and thinking,
or collapses both when both are already expanded.

Without ``on``/``off`` the setting toggles. In the default view the change
applies to existing messages; in inline mode it applies to messages printed
afterwards.

Status line
-----------

The status bar shows the model, context use, cost and what the agent is
doing. To render your own instead, for example with the same script as your
Claude Code status line, set a command:

.. code-block:: toml

    # ~/.config/gptme/config.toml
    [tui]
    statusline = "python3 ~/.claude/scripts/statusline.py"

See :ref:`tui-statusline` for what the command receives.

Children and monitors
---------------------

When children are running, monitors are armed or a child has an unread outcome,
"Work" appears above the input, independently of any custom status line. Press
:kbd:`Ctrl+T` for this conversation branch's children and monitors. Use the
arrow keys to select a child, :kbd:`Enter` to inspect its read-only transcript,
and :kbd:`Escape` or :kbd:`q` to return. Parent generation and the draft stay in
place; inspecting a child never takes its writer lock or redirects your input.

The overview shows child status, elapsed time and the latest available progress
update, one line per child: selection, status, elapsed time and the unread mark
come first, then the agent id, and a long task or progress update is cut at the
right edge with an ellipsis instead of wrapping. A long agent id is shortened so
the task keeps part of the row; on narrow terminals the status is abbreviated
(``[ask]`` for ``clarification_needed``) and unread shows as ``•``. If even that
prefix leaves no useful identity, the status becomes just its icon and elapsed
time is omitted; at widths too small for the icons, only the shortened id is
shown. Open the child's transcript for the full text.
Monitor descriptions wrap, since monitors have no detail view.
Reading progress here does not consume the model's notification queue.
Completed durations use the recorded duration when available; otherwise they
freeze when first observed. Progress is kept in memory, so older resumed runs
may not have an update.

A child's terminal outcome stays **unread** until you open that child's
transcript after the outcome appears. Merely opening the overview, viewing a
still-running child or delivering its result to the parent model does not
acknowledge completion. Acknowledgements are local to this TUI run and scoped to
the parent branch and child run; restarting the TUI may show outcomes as unread
again. Monitors show their armed, fired, expired or cancelled state in the
overview; a timeout is not a successful condition.

Keys
----

=================  ==========================================================
Key                Action
=================  ==========================================================
:kbd:`Enter`       Send prompt (queues it if the agent is busy)
:kbd:`Alt+Enter`   Insert newline (:kbd:`Ctrl+J` also works)
:kbd:`Tab`         Complete slash-commands and their arguments
:kbd:`Escape`      Interrupt generation
:kbd:`Ctrl+C`      Interrupt generation, or quit when idle
:kbd:`Ctrl+D`      Quit
:kbd:`Ctrl+O`      Expand/collapse all tool outputs and thinking
:kbd:`Ctrl+T`      Inspect children and monitors for this conversation branch
=================  ==========================================================

A prompt sent while the agent is working is queued. It joins the running
turn before the agent's next step, so you can steer it without waiting for
the turn to finish. If it contains URLs, you're asked whether to fetch them
when you queue it. The queue stays in order: a slash-command waits until the
turn ends, and so does everything queued after it.

When a tool is about to execute, a confirmation dialog shows a preview;
press :kbd:`y` to execute, :kbd:`n` to skip, or :kbd:`a` to auto-confirm for
the rest of the session. If the call looks risky, for example because it
can show a password, the dialog says so. These letters answer after half a second. If you go on
typing or paste text in that time, or begin with any other letter, you are
writing a message, and nothing is answered. :kbd:`Backspace`, or
scrolling the preview with a key, takes the letter back. :kbd:`Enter`, or the
same letter twice, answers at once.

If you are writing a message when a dialog opens, the keys you type still go to
that message, :kbd:`Enter` and :kbd:`Tab` included. Press :kbd:`Esc` to move the
keyboard to the dialog; then its own keys answer it, and a second :kbd:`Esc`
skips it. Your message is kept.

When a command is longer than the dialog, its lower edge says how many lines are
still below, as shown there: a long line that wraps counts once for each row.
:kbd:`PageUp` and :kbd:`PageDown` scroll the preview. A long question or
description scrolls with the same keys, and its answers stay in view below it.
The arrow keys move through the answers.

If the agent asks for a secret, such as an API key, pasted text goes to that
question and not to your message, and :kbd:`Enter` doesn't send your message
until you have answered.

Commands
--------

The TUI supports the same :doc:`slash-commands <commands>` as the CLI
(``/model``, ``/undo``, ``/tokens``, …), with the same Tab completion,
by routing them through the shared command registry. Command output is
shown inline in the conversation. ``/exit`` closes the app first and then
ends the session, so what ending it says (such as which background shell jobs
it stopped) is printed in the terminal, as with Ctrl+D. ``/quit`` is a
TUI-local alias for ``/exit``, and ``/display`` (see `Display settings`_) is
TUI-only.

While the agent is working, commands that only read the conversation still run,
beside its turn: ``/btw``, ``/context``, ``/tokens`` (``/cost``), ``/help`` and
``/feedback``. ``/btw`` sees the conversation up to the last finished message.
Their output is shown but not saved. ``/feedback`` can't ask for your approval
then, so it sends nothing and gives a link to file the report on GitHub.
``/display``, ``/log`` and ``/quit`` work too; other commands have to wait until
the agent is done.

Outside commands, Tab completes the last word as a file path, adding a
trailing ``/`` to directories. Prefix a path with ``@`` to attach it:
``@journal/``, ``@./notes.md``, or ``@README.md``. Completion preserves that
prefix and wraps names with spaces in backticks, such as ```@my notes.txt```.
Bare paths remain text, including when completed with Tab. See
:ref:`prompt-attachments` for the shared CLI/TUI policy and legacy opt-in.

Limitations
-----------

The TUI is young and intentionally minimal. Commands that need an external
terminal program (e.g. ``/edit`` spawning ``$EDITOR``) don't work yet; switch
the conversation to the CLI for those with ``/restart cli``. Non-interactive/scripted use should
keep using ``gptme`` directly.
