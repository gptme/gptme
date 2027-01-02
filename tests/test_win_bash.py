"""gptme fetches a bash on Windows computers without one, after one question."""

import hashlib
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.hooks.elicitation import ElicitationResponse
from gptme.tools import shell as shell_tool
from gptme.util import win_bash

YES = ElicitationResponse.text("yes")
CONTENT = b"the archive"
DOWNLOAD = win_bash._Download(
    "https://example.com/git.exe", hashlib.sha256(CONTENT).hexdigest(), 70
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A Windows computer without bash, as far as win_bash can tell."""
    root = tmp_path / "Jörg Müller" / "git-bash"
    monkeypatch.setattr(win_bash, "_install_root", lambda: root)
    monkeypatch.setattr(win_bash, "_declined", False)
    monkeypatch.setattr(win_bash, "_DOWNLOADS", {"AMD64": DOWNLOAD})
    monkeypatch.setattr(win_bash.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(
        "gptme.config.get_config",
        lambda: SimpleNamespace(chat=SimpleNamespace(interactive=True)),
    )
    return root


@pytest.fixture
def web(monkeypatch):
    """Serve ``served.content`` for every download."""

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, size):
            yield served.content

    served = SimpleNamespace(content=CONTENT)
    monkeypatch.setattr("requests.get", lambda url, **kwargs: Response())
    return served


@pytest.fixture
def unpack(monkeypatch):
    def fake(archive: Path, target: Path) -> None:
        assert archive.read_bytes() == CONTENT
        (target / "bin").mkdir(parents=True)
        (target / "bin" / "bash.exe").touch()

    monkeypatch.setattr(win_bash, "_unpack", fake)


def _answer(monkeypatch, response):
    asked = []

    def elicit(request):
        asked.append(request)
        return response

    monkeypatch.setattr("gptme.hooks.elicitation.elicit", elicit)
    return asked


def test_yes_installs_bash_and_leaves_no_download_behind(
    root, web, unpack, monkeypatch
):
    asked = _answer(monkeypatch, YES)
    assert win_bash.installed_bash() is None
    assert win_bash.offer_bash() is None
    assert win_bash.installed_bash() == str(
        root / win_bash._VERSION / "bin" / "bash.exe"
    )
    assert [p.name for p in root.iterdir()] == [win_bash._VERSION]
    assert len(asked) == 1
    assert "70 MB" in asked[0].prompt


def test_a_changed_file_is_never_run(root, web, monkeypatch):
    _answer(monkeypatch, YES)
    web.content = b"something else"
    monkeypatch.setattr(
        win_bash, "_unpack", lambda *a: pytest.fail("ran an unchecked file")
    )
    message = win_bash.offer_bash()
    assert message is not None
    assert "checksum" in message
    assert list(root.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="uses sh as the program")
def test_the_timeout_ends_the_wait_for_a_grandchild():
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        win_bash._run(["sh", "-c", "sleep 5 & wait"], timeout=0.2)
    assert time.monotonic() - start < 3


def test_a_failed_unpack_does_not_count_as_installed(root, web, monkeypatch):
    _answer(monkeypatch, YES)

    def broken(archive, target):
        (target / "bin").mkdir(parents=True)
        (target / "bin" / "bash.exe").touch()
        raise subprocess.CalledProcessError(1, "git.exe")

    monkeypatch.setattr(win_bash, "_unpack", broken)
    assert "could not be downloaded" in (win_bash.offer_bash() or "")
    assert win_bash.installed_bash() is None
    assert list(root.iterdir()) == []


def test_leftovers_of_a_closed_gptme_go_and_a_running_download_stays(
    root, web, unpack, monkeypatch
):
    for name in ("unpack-closed", "unpack-running"):
        (root / name / "git").mkdir(parents=True)
        (root / name / win_bash._IN_USE).touch()
    real_unlink = Path.unlink

    def unlink(self, missing_ok=False):
        if self.parent.name == "unpack-running":
            raise PermissionError("in use")  # what Windows says
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    win_bash.install_bash(DOWNLOAD)
    assert {p.name for p in root.iterdir()} == {win_bash._VERSION, "unpack-running"}


def test_a_download_that_a_scanner_holds_open_goes_with_a_later_attempt(
    root, web, monkeypatch
):
    real_rmtree = win_bash.shutil.rmtree

    def held(path, ignore_errors=False):  # deletes all but the file held open
        real_rmtree(path / "git", ignore_errors=ignore_errors)
        (path / win_bash._IN_USE).unlink(missing_ok=True)

    def fail(archive, target):
        target.mkdir()
        raise RuntimeError("the unpacked bash does not run")

    monkeypatch.setattr(win_bash, "_unpack", fail)
    monkeypatch.setattr(win_bash.shutil, "rmtree", held)
    for left in (1, 2):  # still held at the second attempt
        with pytest.raises(RuntimeError, match="does not run"):
            win_bash.install_bash(DOWNLOAD)
        assert len(list(root.iterdir())) == left

    monkeypatch.setattr(win_bash.shutil, "rmtree", real_rmtree)
    with pytest.raises(RuntimeError, match="does not run"):
        win_bash.install_bash(DOWNLOAD)
    assert list(root.iterdir()) == []


def test_a_full_disk_is_said_before_the_download(root, monkeypatch):
    _answer(monkeypatch, YES)
    monkeypatch.setattr(
        win_bash.shutil, "disk_usage", lambda path: SimpleNamespace(free=100_000_000)
    )
    monkeypatch.setattr("requests.get", lambda *a, **k: pytest.fail("downloaded"))
    assert "100 MB is free" in (win_bash.offer_bash() or "")


@pytest.mark.parametrize(
    ("response", "questions"),
    [
        (ElicitationResponse.text("no"), 1),
        (ElicitationResponse(), 1),  # "No" in the web UI
        (ElicitationResponse.cancel(), 2),  # Stop is not an answer
    ],
)
def test_no_is_asked_only_once(root, monkeypatch, response, questions):
    asked = _answer(monkeypatch, response)
    assert "Git for Windows" in (win_bash.offer_bash() or "")
    assert "Git for Windows" in (win_bash.offer_bash() or "")
    assert len(asked) == questions


def test_an_update_keeps_the_bash_that_is_there(root, web, unpack, monkeypatch):
    _answer(monkeypatch, YES)
    assert win_bash.offer_bash() is None
    monkeypatch.setattr(win_bash, "_VERSION", "9.0")
    assert win_bash.installed_bash() is not None


def test_nobody_to_ask_means_no_download(root, monkeypatch):
    asked = _answer(monkeypatch, YES)
    monkeypatch.setattr(
        "gptme.config.get_config",
        lambda: SimpleNamespace(chat=SimpleNamespace(interactive=False)),
    )
    assert "Git for Windows" in (win_bash.offer_bash() or "")
    assert asked == []


def test_the_question_comes_before_the_command(monkeypatch):
    """Without bash the shell cannot even be asked for its directory."""
    monkeypatch.setattr(shell_tool, "bash_missing", lambda: True)
    monkeypatch.setattr(shell_tool, "offer_bash", lambda: "no bash here")
    monkeypatch.setattr(shell_tool, "get_shell", lambda: pytest.fail("started bash"))
    messages = list(shell_tool.execute_shell("echo hi", [], None))
    assert messages[-1].content == "no bash here"


def test_install_root_uses_the_app_data_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(win_bash, "user_data_dir", lambda app: str(tmp_path / app))
    assert win_bash._install_root() == tmp_path / "gptme" / "git-bash"


@pytest.mark.parametrize("codes", [(0, 0), (2,), (0, 3)])
def test_unpack_checks_the_extractor_and_the_trial_command(
    tmp_path, monkeypatch, codes
):
    archive, target = tmp_path / "git.exe", tmp_path / "git"
    calls = []
    results = iter(codes)

    def run(command, timeout):
        calls.append((command, timeout))
        return next(results)

    monkeypatch.setattr(win_bash, "_run", run)
    if codes[-1]:
        message = "unpacking failed" if codes[0] else "unpacked bash does not run"
        with pytest.raises(RuntimeError, match=message):
            win_bash._unpack(archive, target)
    else:
        win_bash._unpack(archive, target)
    assert calls[0] == ([str(archive), "-y", f"-o{target}"], 600)
    if len(codes) == 2:
        assert calls[1] == (
            [
                str(target / "bin" / "bash.exe"),
                "-c",
                'test "$(echo $((40 + 2)) | cat)" = 42',
            ],
            60,
        )
    assert len(calls) == len(codes)


@pytest.mark.parametrize("blocked", [1, 20])
def test_move_retries_a_scanner_lock_and_eventually_stops(
    tmp_path, monkeypatch, blocked
):
    source, target = tmp_path / "unpacked", tmp_path / "installed"
    source.mkdir()
    (source / "bash.exe").touch()
    rename = Path.rename
    attempts: list[Path] = []
    waits: list[float] = []

    def locked_rename(self, destination):
        attempts.append(destination)
        if len(attempts) <= blocked:
            raise PermissionError("scanner has the files open")
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", locked_rename)
    monkeypatch.setattr(win_bash.time, "sleep", waits.append)
    if blocked == 20:
        with pytest.raises(PermissionError, match="scanner"):
            win_bash._move_into_place(source, target)
        assert source.exists() and not target.exists()
    else:
        win_bash._move_into_place(source, target)
        assert (target / "bash.exe").exists() and not source.exists()
    assert attempts == [target] * min(blocked + 1, 20)
    assert waits == [0.5] * min(blocked, 19)


def test_move_keeps_another_processes_finished_install(tmp_path):
    source, target = tmp_path / "unpacked", tmp_path / "installed"
    source.mkdir()
    target.mkdir()
    (target / "bash.exe").write_bytes(b"existing bash")
    win_bash._move_into_place(source, target)
    assert (target / "bash.exe").read_bytes() == b"existing bash"
    assert source.exists()


def test_install_does_not_download_twice(root, web, unpack, monkeypatch):
    win_bash.install_bash(DOWNLOAD)
    monkeypatch.setattr("requests.get", lambda *a, **k: pytest.fail("downloaded twice"))
    win_bash.install_bash(DOWNLOAD)
    assert win_bash.installed_bash() is not None


def test_a_second_conversation_waits_for_a_running_download(
    root, web, unpack, monkeypatch
):
    asked = _answer(monkeypatch, YES)
    unpacking, finish = threading.Event(), threading.Event()
    fake_unpack = win_bash._unpack

    def slow_unpack(archive, target):
        unpacking.set()
        assert finish.wait(10)
        fake_unpack(archive, target)

    monkeypatch.setattr(win_bash, "_unpack", slow_unpack)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(win_bash.offer_bash)
        assert unpacking.wait(10)
        second = pool.submit(win_bash.offer_bash)
        with pytest.raises(TimeoutError):
            second.result(timeout=0.3)
        finish.set()
        assert (first.result(10), second.result(10)) == (None, None)
    assert len(asked) == 1


def test_unavailable_question_does_not_download_or_count_as_no(root, monkeypatch):
    _answer(monkeypatch, ElicitationResponse(unavailable=True))
    monkeypatch.setattr("requests.get", lambda *a, **k: pytest.fail("downloaded"))
    assert "Git for Windows" in (win_bash.offer_bash() or "")
    assert not win_bash._declined


@pytest.mark.parametrize("found", [None, "C:/Git/bin/bash.exe"])
@pytest.mark.parametrize("system", ["nt", "posix"])
def test_bash_missing_uses_the_windows_bash_search(monkeypatch, found, system):
    monkeypatch.setattr(win_bash, "os", SimpleNamespace(name=system))

    def find_bash():
        assert system == "nt", "non-Windows computers must not search for Windows bash"
        return found

    monkeypatch.setattr("gptme.util.bash_cmd.find_bash", find_bash)
    assert win_bash.bash_missing() is (system == "nt" and found is None)


@pytest.mark.skipif(
    sys.platform != "win32" or not os.environ.get("GPTME_TEST_BASH_DOWNLOAD"),
    reason="Windows only, downloads 70 MB: set GPTME_TEST_BASH_DOWNLOAD=1",
)
def test_windows_without_git_runs_a_command(tmp_path, monkeypatch):
    """The real download, on a computer whose Git is out of reach."""
    from gptme.tools.shell import ShellSession
    from gptme.util import bash_cmd

    root = tmp_path / "Jörg Müller" / "git-bash"
    monkeypatch.setattr(win_bash, "_install_root", lambda: root)
    monkeypatch.setenv("PATH", r"C:\Windows\System32;C:\Windows")
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    assert win_bash.bash_missing()

    win_bash.install_bash(win_bash._DOWNLOADS["AMD64"])
    assert bash_cmd.find_bash() == win_bash.installed_bash()
    monkeypatch.chdir(tmp_path)  # restores the cwd that the shell changes
    shell = ShellSession()
    try:
        script = "sleep 0.1; echo grüße | tee out.txt | tr a-z A-Z; which git chmod tar"
        code, out, err = shell.run(script, output=False)
        assert code == 0, err
        assert out.startswith("GR")
        assert (tmp_path / "out.txt").read_text(encoding="utf-8").strip() == "grüße"
    finally:
        shell.close()
