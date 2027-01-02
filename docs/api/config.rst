:audience: developer

Config
======

Configuration for ``gptme`` on user-level (:ref:`global-config`), project-level
(:ref:`project-config`), and conversation-level. See :doc:`../config` for the
configuration reference.

.. automodule:: gptme.config
   :members:

Conversation titles
-------------------

A conversation's display name is stored in ``[chat] name``; a separate ``[title]``
table records who chose it and whether it may be replaced.

.. autoclass:: gptme.config.title.ChatTitle
   :members:

.. autoexception:: gptme.config.title.TitleConflictError
