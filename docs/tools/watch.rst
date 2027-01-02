:audience: power-user

Watch
=====

The ``watch`` tool arms an event source and returns immediately; gptme keeps
working and delivers one system message when the event fires. Use it instead of
polling with ``sleep N; check`` — for example, to wait for CI without blocking:

.. code-block:: text

    watch
    until gh pr checks 42 --repo gptme/gptme --every 60s --timeout 30m

Sources include ``run``, ``until``, ``stream``, ``timer`` and ``tmux``, with
``list``, ``cancel`` and ``wait`` to manage them. Interrupting an answer with
Ctrl+C leaves watches armed; ``cancel``, and leaving gptme, also stops the command
a watch started.

Interactive sessions (``gptme`` and ``gptme-tui``) load it by default when
``shell`` is loaded; disable it with ``-t -watch``. Non-interactive runs, new
server conversations and explicit tool lists only get it when asked for
(``-t +watch``). A conversation saved with a tool list keeps that list on
resume. When a ``+tool`` or ``-tool`` selection adds ``watch`` implicitly, the
saved configuration records that provenance: non-interactive resumes omit it
without changing the saved interactive tool list. Explicit ``watch`` selections
(including older saved lists without provenance) are preserved on resume.

.. automodule:: gptme.tools.watch
    :members:
    :noindex:

.. autoclass:: gptme.tools.watch.WatchSnapshot
    :members:
