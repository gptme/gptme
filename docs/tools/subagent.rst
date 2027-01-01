:audience: power-user

Subagent
========

.. automodule:: gptme.tools.subagent
    :members:
    :noindex:

.. autoclass:: gptme.tools.subagent.api.SubagentSnapshot
    :members:

Child tool format
-----------------

Native thread and subprocess children select their tool format from the resolved
child model's ``default_tool_format`` metadata, falling back to ``markdown`` when
that metadata is absent. The same dialect is used for thread-mode tool prompts
and execution. Subprocess children pass it explicitly to the CLI, so a parent's
or workspace's tool-format setting does not override the requested model's
preferred dialect. The parent's tool format remains unchanged. ACP children
continue to use their external agent's configuration.

Subagent Isolation Contract
---------------------------

When spawning a subagent you need to know exactly what it inherits from the parent
and what it starts fresh. There are four dimensions:

**1. Workspace config loading**

*Thread mode* (default, ``use_subprocess=False``):
  The subagent inherits the parent's *already-assembled* workspace context —
  the ``[prompt] files`` from ``gptme.toml`` and the ``context_cmd`` output as
  they were loaded for the parent session. It does **not** re-read from the
  subagent's working directory, so a subdirectory with its own ``gptme.toml``
  will not be picked up automatically.

*Subprocess mode* (``use_subprocess=True``):
  Spawns a fresh ``gptme`` process with ``workdir`` as the CWD, which naturally
  loads that directory's ``gptme.toml``. Use this when you want subagents to pick
  up directory-local workspace config.

Fine-grained control:

- ``context_mode="selective"`` + ``context_include`` — share only specific components
  (``"agent"``, ``"tools"``, ``"workspace"``) instead of the full workspace.

  Behavior by mode:

  **Thread**: fully supported — filters the inherited context to the specified components.

  **Subprocess**: ``context_mode`` is ignored (the child loads its own workspace from
  ``gptme.toml``); ``context_include=["workspace"]`` maps to the ``--context files``
  CLI flag to include workspace files. Other ``context_include`` values are ignored in
  this mode.

  **ACP**: both parameters are ignored.

- ``context_window=N`` — limit how many inherited context messages are forwarded
  (``0`` = none, ``None`` = all). Thread mode only; ignored in subprocess and ACP.

- ``context_turns=N`` — forward the last N turns of the parent conversation.
  Thread mode only; ignored in subprocess and ACP.

**2. Tool and state inheritance**

By default the subagent starts with the same tool list as the parent (both threads
share the same initial snapshot; contextvars are thread-isolated so the parent's
tool state cannot be mutated by the subagent).

Continuation and clarification respawns apply both the saved operator allowlist
and the caller's current allowlist; neither can widen the other. Legacy records
without a saved limit still obey the current caller's limit. If two differing
boundaries involve a custom tool file, the relaunch is rejected: checking its
exports by importing it could execute revoked code. Start a new child with the
current permissions instead. Unchanged file boundaries remain supported.
ACP launches and continuations are rejected when an operator tool allowlist is
active, because the ACP backend cannot enforce that boundary; use thread or
subprocess mode instead. Default non-interactive tools (including ``complete``)
are not an operator restriction and do not disable ACP.

With ``use_acp=True``, gptme declines ACP permission requests on both the
initial task and follow-ups. A background subagent has no interactive approver.
The agent can still perform actions its own policy allows without asking.
Choose a trusted executable and configure its permissions before launch.
For interactive approval, use :doc:`the TUI <../tui>` with ``--acp``.

Three ways to restrict tools:

- ``profile="explorer"`` (or any built-in profile) — applies a tool allowlist at spawn
  time. Built-in profiles: ``explorer`` (read-only), ``researcher``, ``developer``
  (full), ``verifier`` (read-only); see :doc:`../profiles`. Note: ``role="verify"`` forces
  ``use_subprocess=True`` and ``isolated=True`` in addition to the verifier profile.

- ``isolated=True`` — runs the subagent in a git worktree so filesystem writes don't
  affect the parent repo. The worktree is auto-cleaned after completion.
  In planner mode, explicit ``isolated=True`` / ``False`` or
  ``isolation="worktree"`` override per-subtask role defaults. When omitted,
  ``verify`` enables isolation; other roles and unroled subtasks do not.

- ``redact_secrets=True`` (default) — scrubs common secret patterns (API keys, tokens,
  passwords) from workspace context messages before they reach the subagent.
  Thread-mode only; has no effect in subprocess or ACP modes (the child process's
  own ``gptme.toml`` controls its secret handling).

Signal tools are loaded regardless of allowlist so the subagent can communicate
back. Both thread-mode and subprocess subagents get ``complete``, ``clarify``,
``progress`` and ``yield``.

**3. Cancellation and timeout**

- ``max_time`` (seconds) — a watchdog timer that marks the subagent result as
  ``"timeout"`` after the specified duration and delivers a timeout status
  notification. In subprocess mode the child process is terminated. In thread
  mode the command or provider read in progress is stopped, and the worker ends
  at its next step boundary.

- **Stop and Ctrl+C** also stop the sub-agents started in the current turn,
  with the commands they are running. Their status is ``cancelled``, with the result
  ``Stopped by the user``. Sub-agents from an earlier turn, which were left to work
  in the background, keep running; ask for ``subagent_cancel(id)`` to end one. A
  reply that starts by itself because background work reported back is a turn too. An
  ACP sub-agent is marked as cancelled, but its external program may work on for a
  while. Declining a tool call stops no sub-agent.

- Ending a thread-mode sub-agent (Stop, ``subagent_cancel`` or ``max_time``) also
  ends the sub-agents it started itself.

- ``timeout`` (default 1800 s) — subprocess monitor kills the child process after
  this many seconds. Only applies in subprocess mode.

- The parent does not block waiting for subagents. Completion is delivered via the
  ``LOOP_CONTINUE`` hook, which re-enters the parent's loop with a notification
  message. There is no notification for a result the parent has already read, for
  example with ``subagent_wait()`` or ``subagent_status()``.

**4. Child transcript and result delivery**

Subagents always start with a **fresh conversation** — they do not inherit the parent's
message history by default. The result/transcript lifecycle:

- ``context_turns=N`` — the parent's last N turns are prepended to the subagent's
  conversation as context.

- On completion the subagent calls the ``complete`` signal tool with a summary; this
  is queued back to the parent via the ``LOOP_CONTINUE`` hook. A final plain-text
  answer without a tool call counts too, unless ``output_schema`` is set.

- ``subagent_read_log(agent_id)`` — retrieve the full child transcript from the parent
  after the subagent completes. Each selected message is returned in full; use
  ``max_messages`` (default 50) and ``message_filter`` to select fewer messages.

- ``subagent_status(agent_id)`` — poll completion/error state without waiting.

For ``mode="planner"``, the planner's own ID is also waitable. It stays running
until its executor runs have terminal results, then reports success if all
succeeded, or failure otherwise. Its result includes each executor's status and
report; reply to an executor's own ID when it needs clarification. The planner
has no separate conversation transcript or steering queue. Cancelling or timing
out the planner also stops its executor runs.

Fan-out and Parallel Execution
-------------------------------

Two helpers make it easy to run multiple independent tasks concurrently:

``subagent_parallel(tasks, ...)``
  Fan out N subagents in parallel and block until all complete. Returns results
  in the same order as the input tasks. Wall-clock time is bounded by the
  slowest agent, not their sum. Use this for straightforward parallel delegation
  where the parent needs all results before continuing::

      results = subagent_parallel([
          ("researcher", "Research async Python frameworks"),
          ("coder",      "Implement a basic async HTTP client"),
          ("tester",     "Write pytest tests for an async HTTP client"),
      ])

  Key parameters: ``isolated=True`` (each agent gets its own git worktree),
  ``output_schema`` (structured output — see below), ``model``, ``profile``,
  ``context_turns``, ``workdir``.

``subagent_batch(tasks, ...)``
  Non-blocking variant. Launches all subagents and returns a ``BatchJob``
  object immediately so the parent can continue working while agents run.
  Call ``job.wait_all()`` later to collect results. Useful when the parent
  has its own work to interleave::

      job = subagent_batch([
          ("a", "..."),
          ("b", "..."),
      ])
      # ... parent does other work ...
      results = job.wait_all()

``subagent_pipeline(items, *stages, ...)``
  Staged fan-out **without a barrier** between stages. Each item is processed
  through all stages in order, but items at different stages run concurrently —
  item A advances to stage 2 as soon as its stage-1 subagent completes, while
  item B may still be in stage 1. Wall-clock time is bounded by the slowest
  single-item chain, not the sum of the slowest per stage.

  This is more efficient than repeated ``subagent_parallel()`` calls (which add
  a full synchronisation barrier between stages) when items are independent.
  Each stage is a callable ``stage(item_prompt, prev_result) -> next_prompt``::

      items = [("auth", "Review auth.py"), ("db", "Review db.py")]
      results = subagent_pipeline(
          items,
          # Stage 0: review
          lambda item, _: f"Find bugs in this file: {item}",
          # Stage 1: verify — runs on auth while db is still in stage 0
          lambda item, prev: f"Adversarially verify these findings:\n{prev}",
      )
      # results[i][j] — result for item i at stage j
      for (prefix, _), stage_results in zip(items, results):
          print(f"{prefix}: {stage_results[-1]['result'][:80]}")

  Set ``isolated=True`` so concurrent file-editing subagents each get their own
  git worktree.

``subagent_wait_any(agent_ids, ...)``
  Return the first of the given subagents to complete. Useful for
  **speculative / hedging patterns**: spawn N subagents racing on the same
  task and take whichever finishes first, then cancel the rest::

      subagent("fast",     "Quick attempt at task X")
      subagent("thorough", "Thorough attempt at task X")
      first_id, result = subagent_wait_any(["fast", "thorough"], timeout=120)
      print(f"{first_id} won: {result['status']}")
      for aid in ("fast", "thorough"):
          if aid != first_id:
              subagent_cancel(aid)

  ``agent_ids`` is the list of IDs to wait on. Raises ``TimeoutError`` if no
  agent completes within ``timeout`` seconds (default 300).

Structured Output (output_schema)
----------------------------------

Both ``subagent_parallel()`` and ``subagent_batch()`` accept an
``output_schema`` parameter (a Pydantic model class). When set, each subagent
is instructed to return valid JSON matching the schema inside its ``complete``
block. Results are automatically parsed and validated — the ``"result"`` value
in each result dict is the parsed/validated object rather than a raw string::

    from pydantic import BaseModel

    class AnalysisResult(BaseModel):
        summary: str
        score: int
        issues: list[str]

    results = subagent_parallel(
        [("a1", "Analyze module A"), ("a2", "Analyze module B")],
        output_schema=AnalysisResult,
    )
    for r in results:
        if r["status"] == "success":
            analysis = r["result"]  # already a validated dict
            print(f"Score: {analysis['score']}")

The ``output_schema`` parameter is also available on the low-level
``subagent()`` call for single-agent structured output.

Token Budget Tracking
----------------------

``subagent_wait()`` and ``BatchJob.wait_all()`` include token usage in their
result dicts:

.. code-block:: python

    result = subagent_wait("my-agent")
    # result["input_tokens"]  — tokens consumed by the subagent's prompts
    # result["output_tokens"] — tokens generated by the subagent

This lets the parent track cumulative cost across a fleet of delegated tasks
and gate further spawning when a budget limit is reached.
