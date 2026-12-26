:audience: power-user

Read
====

Loaded by default. Use ``-t=-read`` to exclude it. Explicit tool lists and
previously saved tool lists that omit ``read`` remain unchanged; add it with
``-t +read`` when needed by an explorer subagent.

``read`` never asks for confirmation, so the guardrail denies reads of secret
paths (``~/.ssh``, ``.env``, ``*.pem`` and similar) even in the default
``GPTME_GUARDRAILS=shadow`` mode. Set ``GPTME_GUARDRAILS=off`` to opt out.

.. automodule:: gptme.tools.read
    :members:
    :noindex:
