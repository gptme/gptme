"""Text writers must not depend on the machine locale (siblings of #6074/#6075/#6204).

Each case runs in a subprocess whose preferred encoding is ASCII (a stand-in for
cp1252 on Windows), with non-ASCII text.
"""

import os
import subprocess
import sys
import textwrap

import pytest

ENV = {
    **os.environ,
    "PYTHONUTF8": "0",
    "PYTHONCOERCECLOCALE": "0",
    "LC_ALL": "C",
    "LANG": "C",
}
TXT = r"caf\u00e9 \u2192 \u65e5\u672c\u8a9e"  # source stays ASCII

CASES = {
    "useredit": f"""
        import os
        from gptme.util.useredit import edit_text_with_editor
        os.environ["EDITOR"] = "true"
        t = "{TXT}"
        assert edit_text_with_editor(t) == t
    """,
    "subagent_prompt": f"""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from gptme.tools.subagent.execution import _run_subagent_subprocess
        ws = Path(tempfile.mkdtemp()); lg = ws / "subagent-x"; lg.mkdir()
        piped = []
        def popen(*a, **k):
            piped.append(Path(k["stdin"].name).read_bytes())
        with patch("gptme.tools.subagent.execution.subprocess.Popen", side_effect=popen):
            _run_subagent_subprocess("{TXT}", lg, None, ws, parent_allow_hosts=None)
        # the child decodes stdin as UTF-8 (cli.piped_input.read_stdin)
        assert piped and piped[0].decode("utf-8").startswith("{TXT}")
    """,
    "resume_md": f"""
        import tempfile
        from pathlib import Path
        from gptme.llm.models import set_default_model
        from gptme.logmanager import LogManager
        from gptme.message import Message
        import gptme.tools.autocompact.resume as R
        set_default_model("openai/gpt-4o")
        msgs = [Message("system", "s"), Message("user", "t1"), Message("assistant", "d1"),
                Message("user", "t2"), Message("assistant", "d2")]
        ld = Path(tempfile.mkdtemp()) / "conv"
        mgr = LogManager(list(msgs), logdir=ld)
        R.llm.reply = lambda *a, **k: Message("assistant", "# Resume {TXT}")
        gen = R._resume_via_llm(mgr, msgs)
        try:
            while True: next(gen)
        except StopIteration: pass
        assert "caf\\u00e9" in (ld / "RESUME.md").read_bytes().decode("utf-8")
    """,
}


@pytest.mark.parametrize("name", list(CASES))
def test_writer_is_locale_independent(name, tmp_path):
    env = {
        **ENV,
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "c"),
        "XDG_DATA_HOME": str(tmp_path / "d"),
    }
    code = textwrap.dedent(CASES[name])
    p = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr.decode()[-800:]
