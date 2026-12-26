:audience: power-user

Patch
=====

Single-file patches use the same writer as :doc:`save`: a staged replacement where
that is safe, and a rewrite in place where it is not, for example in a
group-writable directory, for a file with ACLs or labels, and on Windows and macOS.
Failed staged writes leave the original intact; a failed write in place is rolled
back on a best-effort basis. Hard-linked destinations are refused where they would
be replaced.

.. automodule:: gptme.tools.patch
    :members:
    :noindex:
