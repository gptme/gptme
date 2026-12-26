"""Ctrl+C while the first Python call still loads IPython must not break the next."""

import subprocess
import sys

import pytest

pytest.importorskip("IPython")

# In its own process: this one has IPython loaded already. The interrupt lands
# when the import asks for the given module, so the test does not depend on speed.
_SCRIPT = """
import sys
from gptme.tools import init_tools
import gptme.tools.python as python

init_tools(["ipython"])
python._resolve_kernel_backend = lambda *args, **kwargs: False

class CtrlC:
    def find_spec(self, name, path=None, target=None):
        if name == sys.argv[1]:
            sys.meta_path.remove(self)
            raise KeyboardInterrupt

assert not any(name.startswith("IPython") for name in sys.modules)
sys.meta_path.insert(0, CtrlC())
try:
    list(python.execute_python("1", None, None))
except KeyboardInterrupt:
    print("interrupted")
print(*(m.content for m in python.execute_python("40 + 2", None, None)))
"""


@pytest.mark.parametrize(
    "module",
    [
        "IPython.core.ultratb",
        "IPython.core.magic",
        "IPython.core.history",
    ],
)
def test_interrupted_first_call_leaves_a_working_tool(module, tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, module],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert "interrupted" in result.stdout, result.stderr
    assert "42" in result.stdout, result.stderr
