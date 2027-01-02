import os
import sys
import time
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Literal, TypeAlias
from unittest.mock import patch

import pytest

from gptme.tools.base import callable_signature
from gptme.tools.python import (
    _detect_venv,
    _get_venv_site_packages,
    _make_plot_artifacts,
    _new_ipython,
    _setup_venv_paths,
    _snapshot_images,
    close_conversation_ipython,
    execute_python,
)


def run(code):
    return next(execute_python(code, [], None)).content


def run_with_kwargs(code):
    return next(execute_python(None, None, {"code": code})).content


def test_execute_python():
    assert "2\n" in run("print(1 + 1)")
    assert "2\n" in run("a = 2\nprint(a)")
    assert "2\n" in run("a = 1\na += 1\nprint(a)")

    # test that vars are preserved between executions
    assert run("a = 2")
    assert "2\n" in run("print(a)")


def test_execute_python_stdout_with_result():
    """When a cell prints AND returns a value, both should appear in output."""
    output = run('print("hello")\n42')
    assert "hello" in output, "stdout should be shown when result also exists"
    assert "42" in output, "result should be shown"


@pytest.fixture
def inprocess(monkeypatch):
    monkeypatch.setattr("gptme.tools.python._IPYTHON_BACKEND", "inprocess")


@pytest.mark.parametrize(
    ("code", "line"),
    [
        ("import json\n\njson.loads('nope')", 3),  # raised far down in a library
        ("def f():\n    return 1 / 0\n\nf()", 2),  # the function, not its call
        ("x = 1\n1 / 0", 2),
    ],
)
def test_execute_python_names_the_line_of_the_cell(inprocess, code, line):
    assert f"Exception during execution on line {line}:" in run(code)


def test_execute_python_error_in_a_function_of_an_earlier_cell(inprocess):
    """A line of the earlier cell would be read as one of this cell."""
    run("def earlier():\n    pass\n    pass\n    return 1 / 0")
    assert "Exception during execution on line 2:" in run("x = 1\nearlier()")


@pytest.mark.parametrize("raised", [False, True])
def test_execute_python_keeps_the_output_when_str_fails(inprocess, raised):
    """E.g. an ORM object whose session is closed."""
    output = run(
        "class Row(Exception):\n"
        "    def __str__(self): raise ValueError('detached')\n"
        "    __repr__ = __str__\n"
        "print('before')\n" + ("raise Row()" if raised else "Row()")
    )
    assert "before" in output
    assert "<Row object, str() raised ValueError>" in output


@pytest.mark.parametrize("call", ["exit()", "quit()", "exit(1)"])
def test_execute_python_exit_ends_the_cell_only(inprocess, call):
    output = run(f"kept = 41\nprint('before')\n{call}\nprint('after')")
    assert "SystemExit" in output
    assert "AttributeError" not in output
    assert "before" in output
    assert "after" not in output
    assert "42" in run("kept + 1")


def test_execute_python_exit_works_after_a_reset(inprocess):
    run("%reset -f")
    output = run("exit()")
    assert "SystemExit" in output
    assert "AttributeError" not in output


@pytest.mark.slow
@pytest.mark.parametrize("start_method", ["spawn", "forkserver"])
@pytest.mark.parametrize("reset", [False, True])
def test_process_pool_still_works_after_a_python_reset(
    inprocess, monkeypatch, start_method, reset
):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    if start_method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{start_method} is unavailable")
    # IPython installs its namespace as __main__; restore the host's on exit.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    shell = _new_ipython()
    monkeypatch.setattr("gptme.tools.python._ipython", shell)
    try:
        run("%reset -f" if reset else "1 + 1")
        # Same real spawn path as eval's worker pool, after executing a cell.
        with ProcessPoolExecutor(
            1, mp_context=multiprocessing.get_context(start_method)
        ) as executor:
            assert executor.submit(os.getpid).result(timeout=30) != os.getpid()
    finally:
        close_conversation_ipython(shell)


def test_execute_python_result_only():
    """When a cell only returns a value (no print), result should appear."""
    output = run("42")
    assert "42" in output


def test_execute_python_stdout_only():
    """When a cell only prints (no return value), stdout should appear."""
    output = run('print("hello")')
    assert "hello" in output


def test_execute_python_with_kwargs():
    assert "2\n" in run_with_kwargs("print(1 + 1)")


def test_init_describes_docker_execution_contract():
    with patch.dict(os.environ, {"GPTME_SANDBOX": "docker"}):
        from gptme.tools.python import init

        docker_tool = init()
    assert "fresh Docker\ncontainer" in docker_tool.instructions
    assert "no prior state" in docker_tool.instructions
    assert "registered host\nfunctions" in docker_tool.instructions
    assert "Available functions:" not in docker_tool.instructions_format["markdown"]


TestType: TypeAlias = Literal["a", "b"]


def test_callable_signature():
    def f():
        pass

    assert callable_signature(f) == "f()"

    def g(a: int) -> str:
        return str(a)

    assert callable_signature(g) == "g(a: int) -> str"

    def h(a: TestType) -> str:
        return str(a)

    assert callable_signature(h) == 'h(a: Literal["a", "b"]) -> str'

    # Test generic types

    def i(a: list[int]) -> str:
        return str(a)

    assert callable_signature(i) == "i(a: list[int]) -> str"

    def j(a: list[int] | None) -> str:
        return str(a)

    assert callable_signature(j) == "j(a: Union[list[int], None]) -> str"

    def k(a: dict[str, int]) -> str:
        return str(a)

    assert callable_signature(k) == "k(a: dict[str, int]) -> str"

    # Test union types with | syntax
    def m(a: int | str) -> str:
        return str(a)

    assert callable_signature(m) == "m(a: Union[int, str]) -> str"


# Tests for venv detection (issue #29)


def test_detect_venv_from_env_var(tmp_path):
    """VIRTUAL_ENV env var should be detected."""
    venv_dir = tmp_path / "myvenv"
    venv_dir.mkdir()
    with patch.dict(os.environ, {"VIRTUAL_ENV": str(venv_dir)}):
        result = _detect_venv()
        assert result == venv_dir


def test_detect_venv_from_env_var_missing():
    """No VIRTUAL_ENV and no .venv in cwd should return None."""
    # Use a directory that definitely has no .venv
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("gptme.tools.python.Path.cwd", return_value=Path("/nonexistent")),
    ):
        result = _detect_venv()
        assert result is None


def test_detect_venv_from_cwd(tmp_path):
    """Should detect .venv directory in cwd."""
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("gptme.tools.python.Path.cwd", return_value=tmp_path),
    ):
        result = _detect_venv()
        assert result == venv_dir


def test_detect_venv_env_var_takes_priority(tmp_path):
    """VIRTUAL_ENV should take priority over .venv in cwd."""
    env_venv = tmp_path / "env_venv"
    env_venv.mkdir()
    cwd_venv = tmp_path / ".venv"
    cwd_venv.mkdir()
    with (
        patch.dict(os.environ, {"VIRTUAL_ENV": str(env_venv)}),
        patch("gptme.tools.python.Path.cwd", return_value=tmp_path),
    ):
        result = _detect_venv()
        assert result == env_venv


def test_get_venv_site_packages(tmp_path):
    """Should find site-packages inside a venv."""
    sp = tmp_path / "lib" / "python3.11" / "site-packages"
    sp.mkdir(parents=True)
    result = _get_venv_site_packages(tmp_path)
    assert result == sp


def test_get_venv_site_packages_windows(tmp_path):
    """Should find Windows-style Lib/site-packages."""
    sp = tmp_path / "Lib" / "site-packages"
    sp.mkdir(parents=True)
    result = _get_venv_site_packages(tmp_path)
    assert result == sp


def test_get_venv_site_packages_missing(tmp_path):
    """Should return None if no lib dir."""
    result = _get_venv_site_packages(tmp_path)
    assert result is None


def test_setup_venv_paths_keeps_own_packages_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .pth file that prepends to sys.path must not shadow gptme's packages."""
    # Look up a fresh import even if pytest has already loaded packaging.
    own = PathFinder.find_spec("packaging")
    assert own is not None
    sp = tmp_path / "Lib" / "site-packages"
    sp.mkdir(parents=True)
    (sp / "project_only.py").touch()
    extra = tmp_path / "src"
    extra.mkdir()
    (extra / "packaging.py").write_text('__version__ = "0.1"')
    (extra / "extra_only.py").touch()
    # What virtualenvwrapper's add2virtualenv writes
    (sp / "_virtualenv_path_extensions.pth").write_text(
        "import sys; sys.__plen = len(sys.path)\n"
        f"{extra}\n"
        "import sys; new=sys.path[sys.__plen:]; del sys.path[sys.__plen:]; "
        "p=getattr(sys,'__egginsert',0); sys.path[p:p]=new; "
        "sys.__egginsert = p+len(new)\n"
    )
    monkeypatch.setattr(sys, "__plen", 0, raising=False)
    monkeypatch.setattr(sys, "__egginsert", 0, raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    monkeypatch.setattr(sys, "path", sys.path.copy())

    _setup_venv_paths()

    selected = PathFinder.find_spec("packaging")
    assert selected is not None and selected.origin == own.origin
    assert PathFinder.find_spec("project_only") is not None
    assert PathFinder.find_spec("extra_only") is not None


def test_setup_venv_paths_twice_keeps_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gptme calls this at startup and again when it builds the shell."""
    sp = tmp_path / "Lib" / "site-packages"
    sp.mkdir(parents=True)
    editable = tmp_path / "src"
    editable.mkdir()
    (sp / "project.pth").write_text(f"{editable}\n")
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    monkeypatch.setattr(sys, "path", sys.path.copy())

    _setup_venv_paths()
    first = sys.path.copy()
    assert first[-2:] == [str(sp.resolve()), str(editable)]
    _setup_venv_paths()

    assert sys.path == first


def test_setup_venv_paths_adds_to_sys_path(tmp_path):
    """_setup_venv_paths should add venv site-packages to sys.path."""
    sp = tmp_path / "lib" / "python3.11" / "site-packages"
    sp.mkdir(parents=True)
    sp_str = str(sp)

    # Ensure it's not already in sys.path
    original_path = sys.path.copy()
    if sp_str in sys.path:
        sys.path.remove(sp_str)

    try:
        with patch.dict(os.environ, {"VIRTUAL_ENV": str(tmp_path)}):
            _setup_venv_paths()
            assert sp_str in sys.path
    finally:
        sys.path[:] = original_path


def test_new_ipython_keeps_gptme_deps_ahead_of_virtual_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An active VIRTUAL_ENV must not shadow gptme's own packages (#6702).

    IPython's ``init_virtualenv`` inserts ``$VIRTUAL_ENV`` site-packages at
    ``sys.path[0]`` when the running interpreter is outside that venv, so a
    project venv with an older dependency of the same Python version won.
    """
    from importlib.machinery import PathFinder

    own = PathFinder.find_spec("packaging")
    assert own is not None
    ver = f"python{sys.version_info[0]}.{sys.version_info[1]}"
    sp = tmp_path / "lib" / ver / "site-packages"
    sp.mkdir(parents=True)
    (sp / "packaging.py").write_text('__version__ = "0.1"')
    (sp / "project_only.py").touch()
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    monkeypatch.setattr(sys, "path", sys.path.copy())

    shell = None
    try:
        shell = _new_ipython()

        selected = PathFinder.find_spec("packaging")
        assert selected is not None and selected.origin == own.origin
        assert PathFinder.find_spec("project_only") is not None
    finally:
        # A built shell registers an atexit callback and history writer, which
        # would otherwise keep it alive past the test (Greptile P2).
        close_conversation_ipython(shell)


def test_setup_venv_paths_skips_own_venv():
    """Should not add gptme's own venv to sys.path."""
    original_path = sys.path.copy()
    try:
        with patch.dict(os.environ, {"VIRTUAL_ENV": sys.prefix}):
            _setup_venv_paths()
            # sys.path should be unchanged
            assert sys.path == original_path
    finally:
        sys.path[:] = original_path


# --- Plot artifact descriptor tests ---


def test_snapshot_images_empty(tmp_path):
    """Empty directory → empty snapshot."""
    assert _snapshot_images(tmp_path) == {}


def test_snapshot_images_captures_images(tmp_path):
    """Images in directory are captured with their mtimes."""
    (tmp_path / "plot.png").write_bytes(b"")
    (tmp_path / "chart.svg").write_bytes(b"")
    snap = _snapshot_images(tmp_path)
    assert tmp_path / "plot.png" in snap
    assert tmp_path / "chart.svg" in snap


def test_snapshot_images_ignores_non_images(tmp_path):
    """Non-image files are not captured."""
    (tmp_path / "data.csv").write_text("a,b")
    (tmp_path / "script.py").write_text("pass")
    assert _snapshot_images(tmp_path) == {}


def test_make_plot_artifacts_new_file(tmp_path):
    """A file present in *after* but not *before* produces a descriptor."""
    path = tmp_path / "plot.png"
    path.write_bytes(b"")
    before: dict[Path, tuple[int, int]] = {}
    after = {path: (path.stat().st_mtime_ns, path.stat().st_size)}
    artifacts = _make_plot_artifacts(before, after)
    assert len(artifacts) == 1
    assert artifacts[0]["kind"] == "image"
    assert artifacts[0]["tool"] == "python"
    assert artifacts[0]["source_type"] == "attachment"
    assert artifacts[0]["path"] == str(path)


def test_make_plot_artifacts_modified_file(tmp_path):
    """A file whose signature changed produces a descriptor."""
    path = tmp_path / "plot.png"
    path.write_bytes(b"v1")
    before = {path: (1000, 2)}
    after = {path: (2000, 2)}
    artifacts = _make_plot_artifacts(before, after)
    assert len(artifacts) == 1


def test_make_plot_artifacts_unchanged_file(tmp_path):
    """A file with the same signature in before and after → no descriptor."""
    path = tmp_path / "old.png"
    path.write_bytes(b"")
    st = path.stat()
    snap = {path: (st.st_mtime_ns, st.st_size)}
    assert _make_plot_artifacts(snap, snap) == []


def test_make_plot_artifacts_mime_types(tmp_path):
    """Correct MIME type is assigned per extension."""
    cases = {
        "a.png": "image/png",
        "b.svg": "image/svg+xml",
        "c.jpg": "image/jpeg",
        "d.jpeg": "image/jpeg",
        "e.gif": "image/gif",
        "f.pdf": "application/pdf",
    }
    before: dict[Path, tuple[int, int]] = {}
    after: dict[Path, tuple[int, int]] = {}
    for name in cases:
        p = tmp_path / name
        p.write_bytes(b"")
        st = p.stat()
        after[p] = (st.st_mtime_ns, st.st_size)
    artifacts = _make_plot_artifacts(before, after)
    by_path = {Path(a["path"]).name: a["mime_type"] for a in artifacts}
    for name, expected_mime in cases.items():
        assert by_path[name] == expected_mime, (
            f"{name}: {by_path[name]} != {expected_mime}"
        )


def test_execute_python_plot_artifact(tmp_path):
    """execute_python attaches an artifact descriptor when code creates an image."""
    plot_file = tmp_path / "plot.png"

    # Patch Path.cwd() to return tmp_path so the pre/post snapshot sees the file
    with patch("gptme.tools.python.Path.cwd", return_value=tmp_path):
        # Write the plot file *during* execution by creating it inside the code
        code = f"open('{plot_file}', 'wb').write(b'fake png')"
        msg = next(execute_python(code, [], None))

    assert msg.metadata is not None
    artifacts = msg.metadata.get("artifacts", [])
    assert any(a["tool"] == "python" and a["kind"] == "image" for a in artifacts), (
        f"Expected image artifact, got: {artifacts}"
    )


def test_execute_python_no_plot_no_artifact(tmp_path):
    """execute_python does NOT add artifacts when no image files are created."""
    with patch("gptme.tools.python.Path.cwd", return_value=tmp_path):
        msg = next(execute_python("x = 1 + 1", [], None))

    artifacts = (msg.metadata or {}).get("artifacts", [])
    assert artifacts == []


def test_execute_python_returns_list_of_messages():
    """execute_python yields each Message when a list[Message] is returned.

    This is the key integration needed for observe_web() which returns
    list[Message] (ARIA snapshot + optional screenshot). Without this fix,
    observe_web() results would be shown as repr(list) instead of each
    message being delivered to the conversation.
    """

    code = """\
from gptme.message import Message
[Message("system", "msg1"), Message("system", "msg2")]
"""
    msgs = list(execute_python(code, [], None))
    # Both messages should be yielded, not collapsed into a repr string
    assert len(msgs) == 2, f"Expected 2 messages, got {len(msgs)}: {msgs}"
    assert msgs[0].content == "msg1"
    assert msgs[1].content == "msg2"


def test_execute_python_printed_panel_json_is_not_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPTME_SANDBOX", "none")
    messages = list(
        execute_python(
            'print(\'{"panel_hints": [{"id": "preview", "kind": "live_app"}]}\')',
            [],
            None,
        )
    )
    assert len(messages) == 1
    assert "panel_hints" in messages[0].content
    assert not (messages[0].metadata or {}).get("panel_hints")


def test_execute_python_returns_empty_list_falls_through_to_repr():
    """Empty list should fall through to the normal repr path, showing 'Result: []'.

    An empty list from any computation — whether from observe_web returning no
    results or a regular list comprehension filtering to nothing — should show
    the LLM a clear 'Result: []' rather than silent no-output (which hides
    information) or a potentially misleading 'No results returned.' message.

    The list[Message] fast-path only activates for non-empty lists where every
    item is a Message; empty lists fall through to the normal repr output.
    """
    code = """\
from gptme.message import Message
[m for m in [] if isinstance(m, Message)]  # evaluates to []
"""
    msgs = list(execute_python(code, [], None))
    assert len(msgs) == 1, f"Expected 1 repr message for empty list, got: {msgs}"
    assert "[]" in msgs[0].content, (
        f"Expected '[]' in repr output, got: {msgs[0].content!r}"
    )


def test_execute_python_returns_mixed_list_falls_through():
    """A mixed list (Message + non-Message) should NOT yield from; show as repr.

    A type guard checking only result[0] would incorrectly yield the non-Message
    items, violating the generator's return type. The all() check prevents this.
    """
    code = """\
from gptme.message import Message
[Message("system", "real"), "not-a-message"]
"""
    msgs = list(execute_python(code, [], None))
    # Should fall through to repr output, not yield 2 items of mixed type
    assert len(msgs) == 1, f"Expected 1 repr output message, got {len(msgs)}: {msgs}"
    assert "not-a-message" in msgs[0].content


_TWO_PICTURES = """\
from gptme.message import Message
def look(name):
    return Message("system", f"picture {name}")
"""


@pytest.fixture
def in_process(monkeypatch):
    """Not the Jupyter kernel, which gptme picks where ipykernel is installed."""
    monkeypatch.setattr("gptme.tools.python._resolve_kernel_backend", lambda: False)


@pytest.mark.parametrize("cell", ['look("a")\nlook("b")', '[look("a"), look("b")]'])
def test_every_message_of_a_cell_is_shown(cell, in_process):
    """Of two view_image() calls the model used to see the second one only."""
    msgs = list(execute_python(_TWO_PICTURES + cell, [], None))
    assert [m.content for m in msgs] == ["picture a", "picture b"]


def test_messages_keep_what_the_cell_printed(in_process):
    """Else "page error: ..." before view_image() never reaches the model."""
    cell = _TWO_PICTURES + 'print("page error: x is not defined")\nlook("a")'
    first, second = execute_python(cell, [], None)
    assert first.content == "picture a"
    assert "page error: x is not defined" in second.content
    assert "Message" not in second.content


def test_messages_before_an_error_or_a_result(in_process, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cell = _TWO_PICTURES + 'look("a")\n'
    first, second = execute_python(cell + "1 / 0", [], None)
    assert first.content == "picture a"
    assert "ZeroDivisionError" in second.content
    first, second = execute_python(cell + "6 * 7", [], None)
    assert first.content == "picture a"
    assert "42" in second.content
    # A plot saved by the last line keeps its preview.
    plot = "from pathlib import Path\nx = Path('p.png').write_bytes(b'png')"
    first, second = execute_python(cell + plot, [], None)
    assert first.content == "picture a"
    assert (second.metadata or {}).get("artifacts")
    # Nothing is left over for the next cell, and other calls stay unshown.
    (only,) = execute_python("len('abcde')\nx = 1", [], None)
    assert only.content.strip() == "Executed code block."


def test_messages_survive_a_reset_of_the_shell(in_process):
    """`%reset` drops the hook the transformer calls; two lines must still run."""
    list(execute_python("%reset -f", [], None))
    msgs = list(execute_python(_TWO_PICTURES + 'look("a")\nlook("b")', [], None))
    assert [m.content for m in msgs] == ["picture a", "picture b"]
    # Also a reset in the middle of a cell.
    msgs = list(
        execute_python(
            _TWO_PICTURES
            + '%reset -f\nprint("ok")\nfrom gptme.message import Message\n'
            'Message("system", "last")',
            [],
            None,
        )
    )
    assert any("ok" in m.content for m in msgs)


def test_messages_kept_when_the_cell_times_out(in_process, monkeypatch):
    """A picture loaded before the timeout is not lost to the timeout message."""
    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "0.5")
    cell = _TWO_PICTURES + 'look("a")\nimport time\nwhile True:\n    time.sleep(0.01)'
    first, second = execute_python(cell, [], None)
    assert first.content == "picture a"
    assert "timed out" in second.content


@pytest.mark.slow
def test_cap_output_large_stdout():
    """Test that huge stdout is truncated with head+tail shown."""
    from gptme.tools.python import _cap_output

    # Create output larger than the cap (10 MiB default)
    huge_output = "x" * (15 * 1024 * 1024)  # 15 MiB
    capped = _cap_output(huge_output)

    # Should be smaller than original (about 50% due to head+tail)
    assert len(capped) < len(huge_output)
    assert "omitted" in capped
    assert capped.startswith("xxx")  # head preserved
    assert capped.endswith("xxx")  # tail preserved


@pytest.mark.slow
def test_cap_output_spills_full_output_to_tool_outputs(tmp_path):
    """Dropped bytes must stay recoverable: full text saved, marker names the file."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    huge = "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        capped = _cap_output(huge, "kernel stdout")

    saved = list((tmp_path / "tool-outputs").rglob("*"))
    files = [f for f in saved if f.is_file()]
    assert len(files) == 1
    assert files[0].read_text() == huge
    assert f"full output saved to {files[0]}" in capped
    assert len(capped.encode("utf-8")) <= _DEFAULT_MAX_OUTPUT_BYTES


@pytest.mark.slow
def test_cap_output_survives_surrogate_in_saved_path(tmp_path):
    """A logdir with an undecodable filename byte (surrogateescape) must not
    break the marker sizing: the preview and pointer still come back."""
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    huge = "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    odd_path = tmp_path / "tool-outputs" / "bad\udcffname.txt"
    with patch("gptme.tools.python._spill_full_output", return_value=odd_path):
        capped = _cap_output(huge)
    assert "bytes omitted" in capped
    assert "full output saved to" in capped


@pytest.mark.slow
def test_cap_output_without_logdir_keeps_plain_marker():
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    huge = "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
        capped = _cap_output(huge)
    assert "bytes omitted" in capped
    assert "saved" not in capped


@pytest.mark.slow
def test_cap_output_survives_spill_failure(tmp_path):
    """A failing save must not break the truncation it accompanies."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    huge = "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    manager = SimpleNamespace(logdir=tmp_path)
    with (
        patch("gptme.logmanager.LogManager.get_current_log", return_value=manager),
        patch(
            "gptme.util.output_storage.save_large_output",
            side_effect=OSError("disk full"),
        ),
    ):
        capped = _cap_output(huge)
    assert "bytes omitted" in capped
    assert "saved" not in capped


def test_cap_output_small_output():
    """Test that small output is not truncated."""
    from gptme.tools.python import _cap_output

    small = "short output\n"
    assert _cap_output(small) == small


@pytest.mark.slow
def test_cap_output_multibyte_chars():
    """Byte cap must count bytes, not characters — 5M four-byte chars = ~20 MiB."""
    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    # Each '𝄞' is 4 UTF-8 bytes; 3M of them ≈ 12 MiB, well above the 10 MiB cap.
    huge_multibyte = "𝄞" * (3 * 1024 * 1024)
    assert len(huge_multibyte.encode("utf-8")) > _DEFAULT_MAX_OUTPUT_BYTES
    capped = _cap_output(huge_multibyte)
    assert len(capped.encode("utf-8")) < len(huge_multibyte.encode("utf-8"))
    assert "omitted" in capped


@pytest.mark.slow
def test_teeio_truncation_marker():
    """TeeIO must add an omission marker when it silently drops output past the cap."""
    import io

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO, _cap_output

    # Write more than the cap to trigger truncation
    tee = TeeIO(io.StringIO())  # discard the "original stream" output
    chunk = "a" * 1024  # 1 KiB per write
    total_written = 0
    while total_written <= _DEFAULT_MAX_OUTPUT_BYTES + len(chunk):
        tee.write(chunk)
        total_written += len(chunk)

    assert tee._truncated, "TeeIO should have set _truncated after exceeding cap"
    captured = tee.get_captured()
    assert "omitted" in captured, "get_captured() must include a truncation marker"
    assert "bytes omitted" in captured
    assert len(captured.encode("utf-8")) <= _DEFAULT_MAX_OUTPUT_BYTES
    assert _cap_output(captured) == captured, (
        "marker must not trigger a second truncation"
    )


@pytest.mark.slow
def test_teeio_spills_overflow_to_tool_outputs(tmp_path):
    """Bytes past the capture cap stream to disk; the marker names the file."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO, _cap_output

    chunk = "line of output\n" * 64  # ~1 KiB per write
    n_writes = _DEFAULT_MAX_OUTPUT_BYTES // len(chunk) + 50
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee = TeeIO(io.StringIO(), "stdout")
        for _ in range(n_writes):
            tee.write(chunk)
        captured = tee.get_captured()

    files = [f for f in (tmp_path / "tool-outputs").rglob("*") if f.is_file()]
    assert len(files) == 1
    assert files[0].read_text() == chunk * n_writes  # nothing lost
    assert f"full output saved to {files[0]}" in captured
    assert "head only" in captured
    assert len(captured.encode("utf-8")) <= _DEFAULT_MAX_OUTPUT_BYTES
    assert _cap_output(captured) == captured
    assert tee._spill is None  # closed by get_captured


@pytest.mark.skipif(
    sys.platform == "win32", reason="requires paths longer than Windows MAX_PATH"
)
def test_teeio_long_spill_path_counts_trimmed_head_bytes(tmp_path, monkeypatch):
    """A saved-path marker longer than the reserve trims the head; the marker's
    omitted count must include those trimmed bytes (head + omitted == total)."""
    import io
    import re
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import (
        _CAPTURE_MARKER_RESERVE,
        _DEFAULT_MAX_OUTPUT_BYTES,
        TeeIO,
        _cap_output,
    )

    # This test checks raw retention/counting, not sanitation-window omissions.
    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    logdir = tmp_path / ("d" * 200) / ("e" * 200)
    logdir.mkdir(parents=True)
    assert len(str(logdir)) > _CAPTURE_MARKER_RESERVE
    chunk = "x" * 1024
    n_writes = _DEFAULT_MAX_OUTPUT_BYTES // len(chunk) + 50
    manager = SimpleNamespace(logdir=logdir)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee = TeeIO(io.StringIO(), "stdout")
        for _ in range(n_writes):
            tee.write(chunk)
        captured = tee.get_captured()

    head, sep, _ = captured.partition("\n\n[... ")
    assert sep, "marker missing"
    m = re.search(r"\[\.\.\. ([\d,]+) bytes omitted \(([\d,]+) total", captured)
    assert m
    omitted, total = (int(g.replace(",", "")) for g in m.groups())
    assert total == len(chunk) * n_writes
    assert len(head.encode("utf-8")) + omitted == total
    assert "full output saved to" in captured
    assert len(captured.encode("utf-8")) <= _DEFAULT_MAX_OUTPUT_BYTES
    assert _cap_output(captured) == captured


def test_teeio_spill_keeps_small_write_after_multibyte_split(tmp_path, monkeypatch):
    """A small write after a split multibyte char must still reach the file,
    and non-UTF-8 filename bytes (surrogateescape) must round-trip."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import (
        _CAPTURE_MARKER_RESERVE,
        _DEFAULT_MAX_OUTPUT_BYTES,
        TeeIO,
    )

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    limit = _DEFAULT_MAX_OUTPUT_BYTES - _CAPTURE_MARKER_RESERVE
    # Leave 2 bytes of room, then write a 4-byte char: the partial char is
    # dropped from the head, leaving slack a later "\n" would fit into.
    first = "a" * (limit - 2)
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee = TeeIO(io.StringIO(), "stdout")
        tee.write(first)
        tee.write("\U0001f600")  # 4 bytes, crosses the cap
        tee.write("\n")
        tee.write("name-\udcff")  # surrogateescaped 0xff byte
        tee.get_captured()

    files = [f for f in (tmp_path / "tool-outputs").rglob("*") if f.is_file()]
    assert len(files) == 1
    assert files[0].read_bytes() == (
        first.encode() + "\U0001f600\n".encode() + b"name-\xff"
    )


def test_teeio_without_logdir_has_no_spill_pointer():
    import io
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO

    with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
        tee = TeeIO(io.StringIO(), "stdout")
        tee.write("a" * (_DEFAULT_MAX_OUTPUT_BYTES + 10))
        tee.write("b" * 10)
        captured = tee.get_captured()
    assert "head only" in captured
    assert "saved" not in captured


@pytest.mark.slow
def test_teeio_single_oversized_write_keeps_head():
    """One write crossing the cap must keep the part that fits, not drop it all."""
    import io

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO, _cap_output

    tee = TeeIO(io.StringIO())
    tee.write("x" * (15 * 1024 * 1024))

    captured = tee.get_captured()
    assert captured.startswith("xxx"), "head of a crossing write must be retained"
    assert "bytes omitted" in captured
    assert len(captured.encode("utf-8")) <= _DEFAULT_MAX_OUTPUT_BYTES
    assert _cap_output(captured) == captured


def test_cap_output_and_teeio_accept_lone_surrogates():
    """Lone surrogates (e.g. surrogateescape filenames) must not raise."""
    import io

    from gptme.tools.python import TeeIO, _cap_output

    s = "a" + chr(0xDCFF) + "b"
    assert _cap_output(s) == s
    tee = TeeIO(io.StringIO())
    tee.write(s)
    assert tee.get_captured() == s


@pytest.mark.slow
def test_cap_output_result_within_cap():
    """Truncated output (marker included) must not exceed the byte cap."""
    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    for s in ("x" * (_DEFAULT_MAX_OUTPUT_BYTES + 1), chr(0xDCFF) * (4 * 1024 * 1024)):
        capped = _cap_output(s)
        assert len(capped.encode("utf-8", errors="surrogatepass")) <= (
            _DEFAULT_MAX_OUTPUT_BYTES
        )


def test_teeio_write_reports_full_length_when_truncating():
    import io

    from gptme.tools.python import TeeIO

    tee = TeeIO(io.StringIO())
    data = "x" * (15 * 1024 * 1024)
    assert tee.write(data) == len(data)


# Run timeout delivery outside coverage's thread+greenlet C tracer: it can
# swallow SetAsyncExc during sliced sleep, including on Python 3.12.
@pytest.mark.slow
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process handling")
@pytest.mark.parametrize(
    "code",
    [
        "import time\ntime.sleep(30)",
        "from time import sleep\nsleep(30)",
        "import subprocess\nsubprocess.run(['sleep', '30'])",
        "while True: pass",
        # the first interrupt is swallowed by the cell's own handler ...
        "import time\ntry:\n    time.sleep(30)\nexcept:\n    pass\ntime.sleep(30)",
        # ... or by Python, which discards exceptions raised in weakref callbacks
        "import time, weakref\nclass K: pass\nk = K()\n"
        "ref = weakref.ref(k, lambda _: time.sleep(30))\ndel k\ntime.sleep(30)",
    ],
)
def test_execute_python_times_out(code, tmp_path):
    """GPTME_IPYTHON_TIMEOUT interrupts a blocked cell, including one waiting
    in time.sleep or on a subprocess (which is killed), and one that loses the
    first interrupt."""
    import subprocess

    # A fresh interpreter is required: pausing coverage after IPython has run
    # under its tracer does not undo the interaction. Pin the backend so an
    # installed kernel extra cannot silently test Jupyter's SIGINT path instead.
    script = """
import sys
import time
from gptme.tools import python
from gptme.tools.python import execute_python

python._TIMEOUT_RETRY_S = 0.5
start = time.monotonic()
msgs = list(execute_python(sys.argv[1], [], None))
assert time.monotonic() - start < 5
assert 'timed out after 1s' in msgs[-1].content
assert 'ok' in next(execute_python("print('ok')", [], None)).content
"""
    env = dict(os.environ, GPTME_IPYTHON_BACKEND="inprocess", GPTME_IPYTHON_TIMEOUT="1")
    env.pop("COVERAGE_PROCESS_START", None)
    result = subprocess.run(
        [sys.executable, "-c", script, code],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_execute_python_timeout_before_result(monkeypatch):
    """A timeout outside IPython's catcher still returns the timeout message."""
    from gptme.tools import python as python_tool

    monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", "inprocess")
    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "1")
    ipython = python_tool._get_ipython()

    def timeout_during_setup(*args, **kwargs):
        print("setup started")
        # Deliver the real timer callback synchronously, without a timing race
        # or coverage's interaction with asynchronous thread exceptions.
        timer = timers[0]
        timer.function(*timer.args, **timer.kwargs)

    timers = []
    real_timer = python_tool.threading.Timer

    def make_timer(*args, **kwargs):
        timer = real_timer(*args, **kwargs)
        monkeypatch.setattr(timer, "start", lambda: None)
        timers.append(timer)
        return timer

    def raise_timeout(thread_id, exception):
        raise exception()

    monkeypatch.setattr(python_tool.threading, "Timer", make_timer)
    monkeypatch.setattr(python_tool, "raise_in_thread", raise_timeout)

    with monkeypatch.context() as patcher:
        patcher.setattr(ipython, "run_cell", timeout_during_setup)
        output = run("42")

    assert "timed out after 1s" in output
    assert "setup started" in output
    assert "42" in run("6 * 7")


def test_execute_python_timeout_spares_output_restore(monkeypatch):
    """The timeout covers the cell only, not putting stdout back afterwards."""
    from contextlib import contextmanager

    from gptme.tools import python as python_tool

    monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", "inprocess")
    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "0.5")
    run("1")  # start IPython outside the timed part
    real_capture = python_tool.capture_and_display
    restored = []

    @contextmanager
    def slow_restore():
        with real_capture() as captured:
            yield captured
            end = time.monotonic() + 1
            while time.monotonic() < end:
                time.sleep(0.01)
            restored.append(True)

    monkeypatch.setattr(python_tool, "capture_and_display", slow_restore)
    assert "42" in run("6 * 7")
    assert restored == [True]


def test_execute_python_reraises_cli_termination(monkeypatch):
    from gptme.tools import python as python_tool
    from gptme.util.interrupt import CliTermination

    monkeypatch.setattr(python_tool, "_IPYTHON_BACKEND", "inprocess")
    with pytest.raises(CliTermination) as exc:
        run(
            "from gptme.util.interrupt import CliTermination; raise CliTermination(143)"
        )
    assert exc.value.code == 143


def test_execute_python_timeout_disabled(monkeypatch):
    from gptme.tools.python import _get_timeout

    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "0")
    assert _get_timeout() is None
    monkeypatch.setenv("GPTME_IPYTHON_TIMEOUT", "nope")
    assert _get_timeout() == 600


SECRET_VALUE = "sk-abcdefghijklmnopqrstuvwxyz0123456789ABCD"
SECRET_LINE = f"OPENAI_API_KEY={SECRET_VALUE}"


def test_cap_output_redacts_secrets_in_small_output():
    """A cell that prints a credential must not hand it to the model verbatim."""
    from gptme.tools.python import _cap_output

    capped = _cap_output(f"{SECRET_LINE}\nhello\n")

    assert SECRET_VALUE not in capped
    assert "OPENAI_API_KEY=[REDACTED]" in capped
    assert "hello" in capped


@pytest.mark.slow
def test_cap_output_redacts_secrets_before_spilling_to_tool_outputs(tmp_path):
    """The retained file must be the same redacted representation as the preview.

    Regression for the capture contract: python/kernel output spilled the raw
    captured text, so an accidental ``print(os.environ)`` left credentials in
    ``tool-outputs/`` even though the shell/tmux paths redact before persisting.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    huge = f"{SECRET_LINE}\n" + "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        capped = _cap_output(huge, "kernel stdout")

    files = [f for f in (tmp_path / "tool-outputs").rglob("*") if f.is_file()]
    assert len(files) == 1
    saved = files[0].read_text()
    assert SECRET_VALUE not in saved
    assert "OPENAI_API_KEY=[REDACTED]" in saved
    # the surrounding output is still retained in full
    assert saved.count("x") == _DEFAULT_MAX_OUTPUT_BYTES + 4096
    assert SECRET_VALUE not in capped
    assert f"full output saved to {files[0]}" in capped


def test_cap_output_redaction_respects_shell_switch(monkeypatch, tmp_path):
    """``GPTME_SHELL_REDACT_SECRETS=0`` disables it here too, as for shell."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, _cap_output

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    huge = f"{SECRET_LINE}\n" + "x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096)
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        capped = _cap_output(huge, "kernel stdout")
    files = [f for f in (tmp_path / "tool-outputs").rglob("*") if f.is_file()]
    assert len(files) == 1
    assert SECRET_VALUE in files[0].read_text()
    assert SECRET_VALUE in capped


def test_cell_output_formatting_redacts_both_streams():
    """Both stdout and stderr go through the policy, like shell's two streams."""
    from gptme.tools.python import _format_cell_output

    output = _format_cell_output(f"{SECRET_LINE}\n", f"warning: {SECRET_LINE}\n")

    assert SECRET_VALUE not in output
    assert output.count("[REDACTED]") == 2


# A credential-shaped value that matches the generic (non-vendor) branch of
# `_looks_like_output_secret`: 24+ opaque chars with an uppercase letter and a
# digit.
LEAKY_VALUE = "AbCdEfGhIjKlMnOpQrStUv0123"
LEAKY_LINE = f"OPENAI_API_KEY={LEAKY_VALUE}"


def _spill_files(tmp_path):
    return [f for f in (tmp_path / "tool-outputs").rglob("*") if f.is_file()]


def test_teeio_overflow_spill_is_redacted(tmp_path):
    """The retained overflow file is redacted as it is written.

    Regression for the capture contract: ``TeeIO._spill_append`` streamed raw
    bytes to ``tool-outputs/python/`` during execution, long before
    ``_cap_output`` and its redaction ever saw the preview, so a credential
    dropped from the preview stayed in the saved file.
    """
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO

    tee = TeeIO(io.StringIO(), "stdout")
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write(LEAKY_LINE + "\n")
        tee.write("x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096))
        tee.finish()

    files = _spill_files(tmp_path)
    assert len(files) == 1
    saved = files[0].read_text()
    assert LEAKY_VALUE not in saved
    assert "OPENAI_API_KEY=[REDACTED]" in saved


def test_teeio_overflow_spill_redacts_line_split_across_writes(tmp_path, monkeypatch):
    """A secret split across two ``write`` calls is still redacted.

    Redaction is line-based, so the spill holds the trailing partial line until
    its newline arrives instead of redacting each chunk independently.
    """
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    import gptme.tools.python as py_tool

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    monkeypatch.setattr(py_tool, "_DEFAULT_MAX_OUTPUT_BYTES", 4096)
    tee = py_tool.TeeIO(io.StringIO(), "stdout")
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        # Open the spill first: otherwise both writes only enter the head and
        # are seeded together, never exercising cross-write spill buffering.
        tee.write("filler\n" * 600)
        tee.write("OPENAI_API_KEY=" + LEAKY_VALUE[:12])
        assert tee._spill_pending == "OPENAI_API_KEY=" + LEAKY_VALUE[:12]
        assert "OPENAI_API_KEY=" not in _spill_files(tmp_path)[0].read_text()
        tee.write(LEAKY_VALUE[12:] + "\n")
        tee.finish()

    files = _spill_files(tmp_path)
    assert len(files) == 1
    saved = files[0].read_text()
    assert LEAKY_VALUE not in saved
    assert "OPENAI_API_KEY=[REDACTED]" in saved


def test_teeio_overflow_spill_respects_shell_switch(monkeypatch, tmp_path):
    """``GPTME_SHELL_REDACT_SECRETS=0`` keeps raw bytes in the retained file."""
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    tee = TeeIO(io.StringIO(), "stdout")
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write(LEAKY_LINE + "\n")
        tee.write("x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096))
        tee.finish()

    files = _spill_files(tmp_path)
    assert len(files) == 1
    assert LEAKY_VALUE in files[0].read_text()


def test_teeio_no_logdir_does_not_buffer_overflow():
    """Without a conversation dir the overflow is dropped, not accumulated."""
    import io
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO

    tee = TeeIO(io.StringIO(), "stdout")
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=None):
        tee.write("x" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096))
        tee.write("y" * 4096)
        tee.finish()

    assert tee._spill_failed
    assert tee._spill_pending == ""


def test_kernel_error_text_is_redacted(monkeypatch):
    """Kernel exception text bypasses ``_cap_output``; it must be redacted too."""
    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    from types import SimpleNamespace
    from unittest.mock import patch

    import gptme.tools.python as py_tool

    result = SimpleNamespace(
        stdout="",
        stderr="",
        result_text=None,
        error={
            "ename": "RuntimeError",
            "evalue": LEAKY_LINE,
            "traceback": ["Traceback (most recent call last):", LEAKY_LINE],
        },
        images=[],
        image_notices=[],
    )
    backend = SimpleNamespace(
        _bridge=SimpleNamespace(messages=[], functions={}, _functions={}),
        execute=lambda code, timeout=None: result,
    )
    with (
        patch("gptme.tools.python_kernel.get_backend", return_value=backend),
        patch.dict(py_tool.registered_functions, clear=True),
    ):
        messages = list(py_tool._execute_python_kernel("raise RuntimeError"))

    content = "\n".join(m.content for m in messages)
    assert LEAKY_VALUE not in content
    assert "OPENAI_API_KEY=[REDACTED]" in content


def test_teeio_spill_bounds_a_line_without_newlines(tmp_path, monkeypatch):
    """A newline-free blob must not accumulate past the line buffer.

    The spill holds the trailing partial line so redaction sees whole lines;
    without a bound, output that never emits a newline would defeat the
    bounded-memory capture the spill exists to provide.
    """
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    import gptme.tools.python as py_tool

    limit = 64 * 1024
    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    monkeypatch.setattr(py_tool, "_SPILL_LINE_BUFFER_BYTES", limit)
    tee = py_tool.TeeIO(io.StringIO(), "stdout")
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        # The crossing write seeds the spill with the whole in-memory head.
        tee.write("x" * (py_tool._DEFAULT_MAX_OUTPUT_BYTES + 4096))
        assert len(tee._spill_pending) <= limit
        for _ in range(3):
            tee.write("y" * (5 * limit))
            assert len(tee._spill_pending) <= limit
        tee.write("\n")
        # Accumulate a new line across small writes, then cross the bound.
        for index in range(8):
            tee.write("z" * (limit // 8))
            assert len(tee._spill_pending) == (index + 1) * (limit // 8)
        tee.write("z")
        assert tee._spill_pending == ""
        assert tee._spill_discard_line
        tee.write("\nrecoverable line\n")
        captured = tee.get_captured()

    files = _spill_files(tmp_path)
    assert len(files) == 1
    saved = files[0].read_text()
    assert saved == (
        "[... overlong line omitted before redaction ...]\n" * 2 + "recoverable line\n"
    )
    assert f"partial output saved to {files[0]}" in captured
    assert "full output saved to" not in captured


def test_teeio_spill_picks_up_env_changes(monkeypatch, tmp_path):
    """A secret set mid-execution is redacted from the retained file.

    The live secret values are snapshotted for the spill; a cell that sets a
    new secret-named env var after the spill opened must not leave its value
    raw in ``tool-outputs/`` while the preview redacts it.
    """
    import io
    from types import SimpleNamespace
    from unittest.mock import patch

    from gptme.tools.python import _DEFAULT_MAX_OUTPUT_BYTES, TeeIO

    late_secret = "abcdefghijklmnopqrstuvwxyz"
    tee = TeeIO(io.StringIO(), "stdout")
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write("first line\n")
        tee.write("y" * (_DEFAULT_MAX_OUTPUT_BYTES + 4096) + "\n")
        monkeypatch.setenv("MY_SERVICE_TOKEN", late_secret)
        tee.write(f"MY_SERVICE_TOKEN={late_secret}\n")
        tee.finish()

    files = _spill_files(tmp_path)
    assert len(files) == 1
    saved = files[0].read_text()
    assert late_secret not in saved
    assert "MY_SERVICE_TOKEN=[REDACTED]" in saved


@pytest.mark.parametrize("error", [OSError("disk full"), PermissionError("read only")])
def test_teeio_spill_creation_failure_keeps_capture_running(monkeypatch, error):
    """Failure to retain overflow must not interrupt the printing function."""
    import io

    import gptme.tools.python as py_tool

    monkeypatch.setattr(py_tool, "_DEFAULT_MAX_OUTPUT_BYTES", 4096)
    stream = io.StringIO()
    tee = py_tool.TeeIO(stream, "stdout")
    text = "x" * 8192
    with patch.object(py_tool, "_open_spill_file", side_effect=error) as open_spill:
        assert tee.write(text) == len(text)
        assert tee.write("still running\n") == len("still running\n")
        captured = tee.get_captured()
        tee.finish()

    open_spill.assert_called_once_with("stdout")
    assert stream.getvalue() == text + "still running\n"
    assert tee._spill_failed
    assert tee._spill_pending == ""
    assert tee._spill_path is None
    assert "capture limit reached" in captured
    assert "full output saved to" not in captured
    assert len(captured.encode()) <= 4096


@pytest.mark.parametrize("prefix", ["", "SERVICE_TOKEN="])
def test_teeio_spill_omits_overlong_line_without_leaking_boundary_secret(
    monkeypatch, tmp_path, prefix
):
    """A credential across the line-buffer boundary must never reach disk."""
    import io
    from types import SimpleNamespace

    import gptme.tools.python as py_tool

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    monkeypatch.setenv("SERVICE_TOKEN", LEAKY_VALUE)
    monkeypatch.setattr(py_tool, "_DEFAULT_MAX_OUTPUT_BYTES", 4096)
    monkeypatch.setattr(py_tool, "_SPILL_LINE_BUFFER_BYTES", 64)
    manager = SimpleNamespace(logdir=tmp_path)
    tee = py_tool.TeeIO(io.StringIO(), "stdout")
    # Start the secret just before a forced fragment boundary. Neither half
    # alone is a live literal or a generic credential-shaped assignment.
    line = prefix + "x" * (60 - len(prefix)) + LEAKY_VALUE + "z" * 8192
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write("safe before\n")
        tee.write(line[:64])
        tee.write(line[64:])
        tee.write("\nsafe after\n" + LEAKY_LINE + "\n")
        tee.finish()

    saved = _spill_files(tmp_path)[0].read_text()
    assert LEAKY_VALUE not in saved
    assert LEAKY_VALUE[:4] not in saved
    assert LEAKY_VALUE[4:] not in saved
    assert "overlong line omitted before redaction" in saved
    assert "safe before\n" in saved
    assert "safe after\n" in saved
    assert "OPENAI_API_KEY=[REDACTED]" in saved
    assert tee._spill_pending == ""


@pytest.mark.parametrize("terminator", ["\n", "", "\r\n", "\u2028\n"])
def test_teeio_overlong_line_discards_suffix_within_same_chunk(
    monkeypatch, tmp_path, terminator
):
    """No suffix is retained before LF, including when discard starts mid-chunk."""
    import io
    from types import SimpleNamespace

    import gptme.tools.python as py_tool

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    monkeypatch.setenv("SERVICE_TOKEN", LEAKY_VALUE)
    monkeypatch.setattr(py_tool, "_DEFAULT_MAX_OUTPUT_BYTES", 4096)
    monkeypatch.setattr(py_tool, "_SPILL_LINE_BUFFER_BYTES", 64)
    tee = py_tool.TeeIO(io.StringIO())
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write("filler\n" * 600)
        # A pending prefix plus the next chunk crosses the line limit. A CR
        # inside that chunk must not restart retention of the secret suffix.
        tee.write("x" * 63)
        tee.write("y\r" + LEAKY_VALUE + terminator)
        if terminator.endswith("\n"):
            tee.write("after\n")
        tee.finish()

    saved = _spill_files(tmp_path)[0].read_text()
    assert LEAKY_VALUE not in saved
    assert "y\r" not in saved
    assert saved.count("overlong line omitted") == 1
    expected_tail = (
        "after\n"
        if terminator.endswith("\n")
        else "[... overlong line omitted before redaction ...]\n"
    )
    assert saved.endswith(expected_tail)


@pytest.mark.parametrize("length", [63, 64, 65])
def test_teeio_spill_line_limit_at_eof(monkeypatch, tmp_path, length):
    """A bounded final line is retained; an overlong one is explicitly omitted."""
    import io
    from types import SimpleNamespace

    import gptme.tools.python as py_tool

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "1")
    monkeypatch.setattr(py_tool, "_DEFAULT_MAX_OUTPUT_BYTES", 4096)
    monkeypatch.setattr(py_tool, "_SPILL_LINE_BUFFER_BYTES", 64)
    tee = py_tool.TeeIO(io.StringIO())
    manager = SimpleNamespace(logdir=tmp_path)
    with patch("gptme.logmanager.LogManager.get_current_log", return_value=manager):
        tee.write("filler\n" * 600)
        tee.write("x" * length)
        tee.finish()

    saved = _spill_files(tmp_path)[0].read_text()
    if length <= 64:
        assert saved.endswith("x" * length)
        assert "overlong line omitted" not in saved
    else:
        assert saved.endswith("[... overlong line omitted before redaction ...]\n")


def test_snapshot_images_sees_same_tick_overwrite(tmp_path):
    """An overwrite that keeps st_mtime_ns (coarse-mtime FS) must still register."""
    import os

    path = tmp_path / "plot.png"
    path.write_bytes(b"v1")
    ts = 1_800_000_000_000_000_000
    os.utime(path, ns=(ts, ts))
    before = _snapshot_images(tmp_path)
    path.write_bytes(b"version-two")  # different size, identical timestamp
    os.utime(path, ns=(ts, ts))
    artifacts = _make_plot_artifacts(before, _snapshot_images(tmp_path))
    assert [a["path"] for a in artifacts] == [str(path)]
