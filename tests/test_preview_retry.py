"""Execute the retry page script, including opaque-origin storage failures."""

import json
import re
import shutil
import subprocess

import pytest

pytest.importorskip("flask")

from flask import Flask

from gptme.server.preview_proxy_api import _not_listening_response


@pytest.mark.slow
@pytest.mark.parametrize("storage_failure", [None, "get", "set"])
def test_retry_script_stops(storage_failure: str | None) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is required to execute the retry page JavaScript")
    with Flask(__name__).app_context():
        body = _not_listening_response(8080).get_data(as_text=True)
    script = re.search(r"<script>(.*?)</script>", body, re.DOTALL)
    assert script is not None
    harness = """
const vm = require('node:vm');
const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
let now = 100000, reloads = 0, pending, status;
const data = new Map();
const context = {
  document: {getElementById: () => status},
  Date: {now: () => now},
  location: {pathname: '/preview/8080/', reload: () => reloads++},
  sessionStorage: {
    getItem: key => {
      if (input.failure === 'get') throw new Error('SecurityError');
      return data.get(key) || null;
    },
    setItem: (key, value) => {
      if (input.failure === 'set') throw new Error('QuotaExceededError');
      data.set(key, value);
    }
  },
  setTimeout: (callback, delay) => { pending = {callback, delay}; }
};
for (let attempt = 0; attempt < 30; attempt++) {
  pending = null;
  status = {textContent: ''};
  vm.runInNewContext(input.script, context);
  if (!pending) break;
  now += pending.delay;
  pending.callback();
}
console.log(JSON.stringify({reloads, scheduled: !!pending, status: status.textContent}));
"""
    result = subprocess.run(
        [node, "-e", harness],
        input=json.dumps({"script": script.group(1), "failure": storage_failure}),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    state = json.loads(result.stdout)
    assert not state["scheduled"], state
    if storage_failure:
        assert state["reloads"] == 0
        assert "Reload" in state["status"]
    else:
        assert state["reloads"] == 20
        assert "Gave up" in state["status"]
