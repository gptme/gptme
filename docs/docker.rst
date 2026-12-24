:audience: user

Docker
======

Run gptme in a container when you want it to work on one folder without
reaching the rest of your machine. In the folder it should work on:

.. code-block:: bash

    mkdir -p ~/.gptme-docker
    docker run --rm -it \
        --user "$(id -u):$(id -g)" \
        -v "$HOME/.gptme-docker:/gptme" -e HOME=/gptme \
        -v "$PWD:/workspace" \
        -e ANTHROPIC_API_KEY \
        ghcr.io/gptme/gptme:latest

- The current folder is ``/workspace`` in the container. gptme can change
  everything in it, so use a git checkout.
- ``--user`` makes new files belong to you. Without it they belong to user ID
  1000, and if yours is a different one, gptme can't write to the folder.
- Settings and conversations are kept in ``~/.gptme-docker``. Create it first,
  or Docker creates it as root and gptme can't write to it.
- ``-e ANTHROPIC_API_KEY`` passes the key on from your shell. Use the variable
  of your :doc:`provider <providers>`, or leave it out and gptme asks on the
  first start.

Add options and a prompt at the end, as after ``gptme``:

.. code-block:: bash

    docker run ... ghcr.io/gptme/gptme:latest "write tests for utils.py"

What the container keeps out
----------------------------

gptme sees the two folders you mount and the variables you pass, and nothing
else of your files. It still has the network, so it can send away whatever is in
those folders, the API key included. Mount only what it needs, not your home folder, and not
``/var/run/docker.sock``: with that socket it controls the whole machine. See
:doc:`security` for more.

Images
------

.. list-table::
   :header-rows: 1

   * - Image
     - For
   * - ``ghcr.io/gptme/gptme``
     - The command line, as above. About 1 GB.
   * - Built by ``docker compose up --build``
     - The server with the web UI, see :ref:`server:Self-Hosting with Docker Compose`.
   * - Built by ``make build-docker-computer``
     - A desktop for the agent that you can watch, see :doc:`howto/computer-use`.
   * - ``ghcr.io/gptme/gptme-eval``
     - :doc:`evals`

``latest`` changes with every update. For a fixed version use its tag, for example
``ghcr.io/gptme/gptme:v0.40.0``.
