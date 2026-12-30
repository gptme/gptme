"""gptme-server listens without looking up the name of its own address."""

import os
import re
import subprocess
import sys

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

# The real command, with a name lookup that says so instead of taking 35 seconds
# like the one on macOS, and a server that stops once it would start to serve.
_SCRIPT = """
import socket
from werkzeug.serving import BaseWSGIServer

socket.getfqdn = lambda name="": print("LOOKED UP", name, flush=True) or name
BaseWSGIServer.serve_forever = lambda self, *a, **kw: print(
    "LISTENING", self.server_name, self.server_port, flush=True
)
from gptme.server.cli import main

main(["serve", "--host", "127.0.0.1", "--port", "0"])
"""


def test_start_looks_up_no_name(tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "MODEL": "local/test"}
    env |= {"OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_API_KEY": "x"}
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert re.search(r"LISTENING 127\.0\.0\.1 [1-9]", result.stdout), result.stderr
    assert "LOOKED UP" not in result.stdout
