"""gptme-server listens without looking up the name of its own address."""

import os
import socket
import subprocess
import sys

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

# The real command, with a name lookup that says so instead of taking 35 seconds
# like the one on macOS, and a server that stops once it would start to serve.
_SCRIPT = """
import socket, sys
from werkzeug.serving import BaseWSGIServer

socket.getfqdn = lambda name="": print("LOOKED UP", name, flush=True) or name
BaseWSGIServer.serve_forever = lambda self, *a, **kw: print(
    "LISTENING", self.server_address, flush=True
)
from gptme.server.cli import main

main(["serve", "--host", sys.argv[1], "--port", "0"])
"""


@pytest.mark.parametrize("host", ["127.0.0.1", "unix"])
def test_start_looks_up_no_name(tmp_path, host):
    if host == "unix":
        if not hasattr(socket, "AF_UNIX"):
            pytest.skip("no unix sockets here")
        # Relative, because the path of a socket may only be about 100 characters long.
        host = "unix://gptme.sock"
    # Only what the command needs: the developer's own gptme settings stay out.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GPTME_", "XDG_"))}
    env |= {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "MODEL": "local/test"}
    env |= {"OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_API_KEY": "x"}
    env |= {"GPTME_SERVER_TOKEN": "t"}
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, host],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert "LISTENING" in result.stdout, result.stdout + result.stderr
    assert "LOOKED UP" not in result.stdout
