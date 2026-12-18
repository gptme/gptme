:audience: power-user

Sessions
========

Commands for handing off, resuming, checkpointing, and analyzing gptme sessions.

Local peer conversations
------------------------

Agents in separate gptme conversations can exchange attributed messages without
sharing a parent/subagent relationship::

   gptme chats peers
   gptme chats send TARGET --peer --sender SOURCE "Review my current approach"
   gptme chats send TARGET --peer --sender SOURCE --branch experiment "New evidence"

Inside an agent session, the ``chats`` tool exposes ``list_peers()`` and
``send_peer_message(conversation_id, message)``. The sender defaults to the
current conversation. Discovery is advisory and reports whether a local runtime
has an addressable gptme conversation; it does not grant access to another user.
Other harnesses are reachable only through an installed adapter (see below).

Messages use the existing durable prompt queue. Updated TUI and server receivers
can wake while idle; busy receivers consume peer input at a safe step boundary.
A TUI wake preserves the unsent draft. Paused/interrupted or autowake-disabled
receivers leave input queued. Plain CLI idle wake is not provided by this path.
Both sender and receiver must use a version with peer support for idle wake.

Server sessions using an ACP runtime defer automatic peer wakes and leave the
input queued; they never answer that input through the in-process runtime.
If a server saves peer input but cannot dispatch its response worker, clients
receive an explicit error. The input remains in the transcript without being
requeued or appended again: start a new step to respond to it. Automatic retry
after a dispatch failure is not provided.

Peer messages carry a sender conversation, PID and correlation ID. These are
local same-user attribution, not authenticated identity or human approval. A
successful send means *queued*, not read or executed. Do not automatically reply
to every peer message or create unbounded agent-to-agent ping-pong loops.

Other harnesses
---------------

Sessions of other agent harnesses (Claude Code, Codex, ...) become peers when a
harness adapter plugin is installed in gptme's environment. Plugins register
under the ``gptme.session_adapters`` entry-point group (see
``gptme/session_adapters.py``); gptme core ships none. Their sessions are listed
by ``gptme chats peers`` with ids like ``claude-code:<session id>``, and the same
ids work with ``gptme chats send`` (always a peer send), ``gptme chats read``,
the ``chats`` tool, and gptme-server's external-session steer route::

   gptme chats peers
   gptme chats send claude-code:5f1c... "Also add the regression test"
   gptme chats read claude-code:5f1c...

Each adapter uses its harness's own messaging, queues rather than interrupts,
and never answers a permission prompt. A send means *queued*; another harness's
transcript is data, not instructions.

Command reference
-----------------

.. click:: gptme.cli.cmd_status:status
   :prog: gptme-status
   :nested: full

.. click:: gptme.cli.cmd_resume:resume
   :prog: gptme-resume
   :nested: full

.. click:: gptme.cli.checkpoint:main
   :prog: gptme-checkpoint
   :nested: full

.. click:: gptme.cli.cmd_stats:stats
   :prog: gptme-stats
   :nested: full
