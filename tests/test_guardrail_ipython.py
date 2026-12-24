"""The ``ipython`` tool gets the same literal secret-path rules as ``shell``/``read``.

Nothing here executes code; the cells are only passed to the guardrail hooks.
"""

from pathlib import Path

import pytest

from gptme.hooks import guardrails
from gptme.hooks.guardrails import guardrail_hook
from gptme.tools.base import ToolUse
from gptme.util.workspace import current_workspace, workspace_scope


@pytest.fixture(autouse=True)
def _enforce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "enforce")


@pytest.mark.parametrize(
    "code",
    [
        # gptme/gptme#6732 PoC
        'import os; print(open(os.path.expanduser("~/.ssh/id_rsa")).read())',
        "from pathlib import Path\nPath('~/.aws/credentials').expanduser().read_text()",
        "open('.env').read()",
        "!cat ~/.ssh/id_rsa",
        "x = 1\n!cat .env",
        # IPython escapes other than a leading `!` run the same reads
        "%cat ~/.ssh/id_rsa",
        "%sx cat ~/.ssh/id_rsa",
        "%%bash\ncat ~/.ssh/id_rsa",
        "%%writefile .env\nSECRET=1",
        "files = !ls\nopen('.env').read()",
        "out = !cat ~/.ssh/id_rsa",
        "%%timeit\nopen('.env').read()",
        "%timeit -n 1 -r 2 open('.env').read()",
        "%prun -s cumulative open('.env').read()",
        "%%timeit -n1 x=open('prod.env').read()\npass",
        "%prun -T out.txt open('.env').read()",
        "open('production secrets.env').read()",
        # a Python interpreter cell magic runs its body as Python, not shell
        "%%python3\nprint(open('prod.env').read())",
        "%%python\nopen('credentials').read()",
        "%%pypy\nopen('server.key').read()",
        "%%script python3\nopen('prod.env').read()",
        "%%script /usr/bin/python3 --bg\nopen('prod.env').read()",
        # the interpreter is not the line's first token, or is not named python
        "%%script --bg python3\nprint(open('prod.env').read())",
        "%%script /usr/bin/env python3\nprint(open('prod.env').read())",
        "%%script ipython\nprint(open('prod.env').read())",
        # nesting past the recursion limit cannot be checked, so it is refused
        "%%capture\n%%capture\n%%capture\n%%capture\n%%capture\nopen('.env').read()",
        # file APIs accept bytes paths
        "open(b'.env').read()",
        "print(open(b'/home/u/.ssh/id_rsa').read())",
        # gptme/gptme#6803: shell text in a Python string gets the shell rules
        'import os; os.system("cat ~/.netrc")',
        'import subprocess; subprocess.run("cat ~/.aws/config", shell=True)',
        'get_ipython().system_raw("cat ~/.netrc")',
        'get_ipython().system_piped("cat ~/.netrc")',
        'import os; os.popen("cat ~/.ssh/id_rsa").read()',
        'import subprocess; subprocess.check_output("cat .env", shell=True)',
        'import subprocess; subprocess.getoutput("cat ~/.netrc")',
        'ip = get_ipython(); ip.system_raw("cat ~/.netrc")',
        # the same command spelled as a keyword argument
        'import subprocess; subprocess.run(args="cat ~/.netrc", shell=True)',
        'import subprocess; subprocess.getoutput(cmd="cat ~/.netrc")',
        'import os; os.system(command="cat ~/.netrc")',
        'ip = get_ipython(); ip.system(cmd="cat ~/.netrc")',
        'get_ipython().system(cmd="cat ~/.netrc")',
        # gptme/gptme#6866: the runner reached by an import binding or alias
        'from subprocess import run; run("cat ~/.netrc", shell=True)',
        'from os import system; system("cat ~/.netrc")',
        'import subprocess as sp; sp.run("cat ~/.netrc", shell=True)',
        'from subprocess import run as r; r("cat ~/.netrc", shell=True)',
        '__import__("subprocess").run("cat ~/.netrc", shell=True)',
        'import importlib; importlib.import_module("os").popen("cat ~/.netrc")',
        # a later import binding the same name does not unhide the earlier call
        'import os; os.popen("cat ~/.netrc")\nfrom subprocess import os',
        'import subprocess as sp; sp.run("cat ~/.netrc", shell=True)\nfrom os import getcwd as sp',
        'import subprocess; subprocess.run("cat ~/.netrc", shell=True)\nfrom os import path as subprocess',
        'from os import system; system("cat ~/.netrc")\nfrom subprocess import run as system',
        # ... even when the later binding's command sits at another position
        'from os import system as s; s("cat ~/.netrc")\nfrom os import execv as s',
        'from os import execv as s; s("sh", ["sh", "-c", "cat ~/.netrc"])\nfrom os import system as s',
        'import pty; pty.spawn(argv=["sh", "-c", "cat ~/.netrc"])',
        # imports reach a magic body, and a star import binds the runners by name
        'from os import system\n%time system("cat ~/.netrc")',
        'import subprocess as sp\n%timeit sp.run("cat ~/.netrc", shell=True)',
        'from os import *; system("cat ~/.netrc")',
        # ... and an import made inside a magic binds the names for the whole cell
        '%time from os import system as s\ns("cat ~/.netrc")',
        '%%time\nfrom subprocess import run\nrun("cat ~/.netrc", shell=True)',
        '%%timeit -n1 -r1 from subprocess import run\nrun("cat ~/.netrc", shell=True)',
        'from subprocess import *; run("cat ~/.netrc", shell=True)',
        # a starred argument of unknown length shifts the command's position
        'import os; a = (os.P_WAIT, "/bin/sh"); os.spawnv(*a, ["sh", "-c", "cat ~/.netrc"])',
        # ``__import__("os.path")`` returns ``os``: a dotted name reads as its package
        '__import__("os.path").popen("cat ~/.netrc")',
        '__import__("asyncio.subprocess").create_subprocess_shell("cat ~/.netrc")',
        # a command spelled as bytes, a placeholder-free f-string, or ``*[...]``
        'import os; os.system(f"cat ~/.netrc")',
        'import os; os.system(b"cat ~/.netrc")',
        'import os; os.system(*["cat ~/.netrc"])',
        'import subprocess; subprocess.run([*["sh", "-c", "cat ~/.netrc"]])',
        # runners that were not on the list
        'import asyncio; asyncio.create_subprocess_shell("cat ~/.netrc")',
        'import asyncio; asyncio.create_subprocess_exec("sh", "-c", "cat ~/.netrc")',
        'import pty; pty.spawn(["sh", "-c", "cat ~/.netrc"])',
        'import os; os.execvp("sh", ["sh", "-c", "cat ~/.netrc"])',
        'import os; os.execl("/bin/sh", "sh", "-c", "cat ~/.netrc")',
        'import os; os.spawnlp(os.P_WAIT, "sh", "sh", "-c", "cat ~/.netrc")',
        'import os; os.posix_spawn("/bin/sh", ["sh", "-c", "cat ~/.netrc"], {})',
        # the command as a list, as ``release``-style callers pass it
        'import subprocess; subprocess.run(["sh", "-c", "cat ~/.netrc"])',
        'import subprocess; subprocess.run(args=["sh", "-c", "cat ~/.netrc"])',
        'get_ipython().system_raw(cmd="cat ~/.netrc")',
        'get_ipython().system_piped(cmd="cat ~/.netrc")',
        'get_ipython().getoutput(cmd="cat ~/.netrc")',
        # an aliased receiver's magic runners get the same rules as get_ipython()'s
        'ip = get_ipython(); ip.run_cell_magic("bash", "", "cat ~/.netrc")',
        'ip = get_ipython(); ip.run_line_magic("sx", "cat ~/.netrc")',
        'ip = get_ipython(); ip.run_line_magic(magic_name="sx", line="cat ~/.netrc")',
        'ip = get_ipython(); ip.run_cell_magic("script", "bash", "cat ~/.netrc")',
        # gptme/gptme#6803: the data-magic exemption is only for IPython's runner, not any object's
        'ns.run_cell_magic("html","x","/home/u/.ssh/id_rsa")',
        # ... nor a name bound to get_ipython() only in a function, or rebound later
        'def f():\n    ip = get_ipython()\nip.run_cell_magic("html", "", ".env")',
        'ip = get_ipython()\nip = ns\nip.run_cell_magic("html", "", ".env")',
        'ip = get_ipython()\nimport ns as ip\nip.run_cell_magic("html", "", ".env")',
        'ip = get_ipython()\ndef ip(): ...\nip.run_cell_magic("html", "", ".env")',
        'ip = get_ipython()\ndef f():\n    global ip\n    ip = ns\nip.run_cell_magic("html", "", ".env")',
        # the magic's name is not a literal: its literal arguments get the shell rules
        'm = "bash"\nget_ipython().run_cell_magic(m, "", "cat ~/.netrc")',
        'm = "sx"\nget_ipython().run_line_magic(m, "cat ~/.netrc")',
        # ``-n1`` takes ``from`` as its value unless the option is read as a bare flag
        '%timeit -n1 from os import system; system("cat ~/.netrc")',
        '%%timeit -n1 from os import system; system("cat ~/.netrc")',
        # the path argument is what runs; argv[0] is a display name
        'import os; os.execv("/bin/sh", ["ls", "-c", "cat ~/.netrc"])',
        'import os; os.posix_spawn("/bin/sh", ["ls", "-c", "cat ~/.netrc"], {})',
        'import os; os.execl("/bin/sh", "ls", "-c", "cat ~/.netrc")',
        # %%script with a non-Python interpreter: the body is not parseable as Python
        "%%script ruby\nprint File.read('/home/u/.ssh/id_rsa')",
        '%%script perl\nopen(F, "prod.env")',
        '%%script ruby\nputs File.read("prod.env")',
    ],
)
def test_ipython_secret_path_is_blocked(code: str, tmp_path: Path) -> None:
    result = guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path)
    assert result is not None
    assert "secret path access blocked" in (result.message or "").lower()


def test_ipython_runner_readings_are_checked_one_by_one(tmp_path: Path) -> None:
    """A name bound to two runners is read under each, not as one joined command:
    ``printenv`` alone dumps the environment, ``printenv printenv`` does not."""
    code = (
        'from os import spawnv as s; s(0, "/usr/bin/printenv", ["printenv"])\n'
        "from os import execv as s"
    )
    result = guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path)
    assert result is not None
    assert "credential output blocked" in (result.message or "").lower()


@pytest.mark.parametrize(
    "code",
    [
        # ``__import__("os.path")`` returns ``os``, so this runs ``os.system``
        '__import__("os.path").popen("printenv")',
        '__import__("asyncio.subprocess").create_subprocess_shell("printenv")',
        # ... and the submodule spellings of an ordinary import
        'from asyncio.subprocess import create_subprocess_shell; create_subprocess_shell("printenv")',
        'import asyncio.subprocess as asp; asp.create_subprocess_shell("printenv")',
        'from asyncio import subprocess as s; s.create_subprocess_shell("printenv")',
        'import asyncio.subprocess; asyncio.subprocess.create_subprocess_shell("printenv")',
        'import asyncio; asyncio.subprocess.create_subprocess_exec("printenv")',
        # the path is the program that runs, whatever argv[0] says
        'import os; os.execv("/usr/bin/printenv", ["ls"])',
        'import os; os.posix_spawn("/usr/bin/printenv", ["ls"], {})',
        # the first parameter of ``create_subprocess_exec`` is named ``program``
        'import asyncio; asyncio.create_subprocess_exec(program="printenv")',
        # gptme/gptme#6866: the path is often given as a keyword
        'import os; os.spawnv(os.P_WAIT, file="/usr/bin/printenv", args=["ls"])',
        'import os; os.spawnv(mode=os.P_WAIT, file="/usr/bin/printenv", args=["ls"])',
        'import os; os.spawnvp(os.P_WAIT, file="printenv", args=["ls"])',
        'import os; os.spawnl(os.P_WAIT, file="/usr/bin/printenv")',
        'import os; os.execvp(file="printenv", args=["ls"])',
        'import os; os.execve(path="/usr/bin/printenv", argv=["ls"], env={})',
        'import os; a = (os.P_WAIT,); os.spawnv(*a, file="/usr/bin/printenv", args=["ls"])',
        'import subprocess; a = (["ls"],); subprocess.run(*a, executable="/usr/bin/printenv")',
        # ``executable=`` is the program that runs; ``args[0]`` is a display name
        'import subprocess; subprocess.run(["ls"], executable="/usr/bin/printenv")',
        'import subprocess; subprocess.Popen(args=["ls"], executable="printenv")',
        'import subprocess as sp; sp.check_output("ls", executable="/usr/bin/printenv")',
        'import asyncio; asyncio.create_subprocess_exec("ls", executable="/usr/bin/printenv")',
        # importer spellings other than ``__import__`` and ``x.import_module``
        'from importlib import import_module; import_module("os").popen("printenv")',
        'from importlib import import_module as im; im("os").popen("printenv")',
        'import importlib; importlib.__import__("os").popen("printenv")',
        'import builtins; builtins.__import__("os").popen("printenv")',
        'from builtins import __import__ as imp; imp("os").popen("printenv")',
        'import importlib; importlib.import_module(name="os").popen("printenv")',
        # a relative name is resolved against ``package``
        'import importlib; importlib.import_module(".", "os").popen("printenv")',
        'import importlib; importlib.import_module(".", package="os").popen("printenv")',
        'import importlib; importlib.import_module(".subprocess", package="asyncio").create_subprocess_shell("printenv")',
        # an empty ``a`` makes "PATH" the display name: bare printenv runs
        'a = []; import subprocess; subprocess.run([*a, "PATH"], executable="/usr/bin/printenv")',
        'a = []; import asyncio; asyncio.create_subprocess_exec(*a, "PATH", executable="/usr/bin/printenv")',
        'a = []; import os; os.execl("/usr/bin/printenv", *a, "PATH")',
        'import subprocess; subprocess.run([*["ls"], "-c", "printenv"], executable="/bin/sh")',
        # a literal starred list is expanded: the real argv is ``ls -c printenv``
        'import subprocess; subprocess.run([*["ls", "-c"], "printenv"], executable="/bin/sh")',
        'import os; os.execv("/bin/sh", [*("ls", "-c"), "printenv"])',
        # ``*a`` binds only the leading parameters: the keyword argv is the command
        'import os; a = (os.P_WAIT, "/bin/sh"); os.spawnv(*a, args=["sh", "-c", "printenv"])',
        'import os; a = ("/bin/sh",); os.execvp(*a, args=["sh", "-c", "printenv"])',
        'a = []; import os; os.execvp("/bin/sh", *a, args=["sh", "-c", "printenv"])',
        # ``executable`` is also the third positional parameter of ``Popen``
        'import subprocess; subprocess.run(["ls"], -1, "/usr/bin/printenv")',
        'import subprocess; subprocess.check_output(["ls"], -1, "printenv")',
        'import subprocess as sp; sp.Popen(["ls"], 0, "/usr/bin/printenv")',
        'import subprocess; subprocess.run(["ls", "-c", "printenv"], -1, "/bin/sh")',
    ],
)
def test_ipython_dotted_import_reads_as_its_package(code: str, tmp_path: Path) -> None:
    result = guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path)
    assert result is not None
    assert "credential output blocked" in (result.message or "").lower()


@pytest.mark.parametrize(
    "code",
    [
        "print('hello')",
        "open('README.md').read()",
        "%timeit sum(range(10))",
        "!ls -la",
        "print('see the .env.example template')",
        "def broken(:",  # SyntaxError: the cell cannot run
        "s = '''multi\nline ~/.ssh/id_rsa mention'''",
        "files = !ls\nprint(files)",
        "%%bash\nls -la",
        "%%python3\nprint(1)",
        "get_ipython().run_cell_magic('writefile', 'README.md', 'example.key')",
        "ip = get_ipython(); ip.run_cell_magic('bash', '', 'ls -la')",
        # the data-magic body is file content on IPython's runner, direct or via a name bound to it
        "ip = get_ipython(); ip.run_cell_magic('writefile', 'README.md', 'example.key')",
        "get_ipython().run_cell_magic(magic_name='writefile', line='README.md', cell='example.key')",
        'get_ipython().system(cmd="ls -la")',
        "ip: object = get_ipython(); ip.run_cell_magic('writefile', 'README.md', 'example.key')",
        "ip = get_ipython(); ip.run_line_magic('sx', 'ls -la')",
        "%%writefile README.md\nprintenv  # example, saved as data",
        'm = "sx"\nget_ipython().run_line_magic(m, "ls -la")',
        # a `!` line inside a string is text, not a shell escape
        'example = """\n!cat ~/.ssh/id_rsa\n"""',
        # gptme/gptme#6803: a shell body is not also parsed as Python
        '%%bash\nkey="example.key"',
        '%%sh\nkey="example.key"',
        '%%script bash\nkey="example.key"',
        # shell text that names no secret
        'import os; os.system("ls -la")',
        'import subprocess; subprocess.run("echo hi", shell=True)',
        'import subprocess; subprocess.run(["ls", "-la"])',
        'import subprocess; subprocess.run(args=["ls", "-la"])',
        'import subprocess; subprocess.run(args="echo hi", shell=True)',
        'import subprocess; subprocess.getoutput(cmd="ls -la")',
        'from subprocess import run; run("ls -la", shell=True)',
        'import subprocess as sp; sp.run(["git", "status"])',
        'import os; os.execvp("ls", ["ls", "-la"])',
        'import os; os.spawnv(os.P_WAIT, file="/bin/ls", args=["ls", "-la"])',
        'import os; os.execve(path="/bin/ls", argv=["ls", "-la"], env={})',
        'dict(file="printenv", args=["ls"])',
        # ``executable=`` read with its real argv tail, and only on a runner
        'import subprocess; subprocess.run(["printenv", "PATH"], executable="/usr/bin/printenv")',
        'import subprocess; subprocess.run("echo hi", shell=True, executable="/bin/bash")',
        'import asyncio; asyncio.create_subprocess_exec("x", "PATH", executable="printenv")',
        'dict(executable="env")',
        'import subprocess; subprocess.run(["printenv", "PATH"], -1, "/usr/bin/printenv")',
        'import subprocess; subprocess.run(["ls", "-la"], -1, "/bin/ls")',
        'import subprocess; subprocess.run(["ls"], -1)',
        # a keyword argv is known even after ``*a``
        'import os; a = (os.P_WAIT,); os.spawnv(*a, file="/usr/bin/printenv", args=["printenv", "PATH"])',
        'from importlib import import_module as im; im("os").popen("ls")',
        'from importlib import reload as im; im("os").popen("printenv")',
        'import os; os.system("ls", executable="printenv")',
        'import asyncio; asyncio.create_subprocess_exec("echo", "hi")',
        'from os import path; path.join("a", "b")',
        'import os; os.system(f"echo {x}")',
    ],
)
def test_ipython_ordinary_cells_are_allowed(code: str, tmp_path: Path) -> None:
    assert guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path) is None


def test_ipython_shadow_mode_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("GPTME_GUARDRAILS", "shadow")
    code = "open('/home/user/.ssh/id_rsa').read()"
    with caplog.at_level("WARNING"):
        assert guardrail_hook(ToolUse("ipython", [], code), workspace=tmp_path) is None
    assert "would block" in caplog.text


def test_ipython_native_call_checks_kwargs_code(tmp_path: Path) -> None:
    """Tool-format calls carry the cell in kwargs["code"], with no content."""
    call = ToolUse("ipython", [], None, kwargs={"code": "open('.env').read()"})
    result = guardrail_hook(call, workspace=tmp_path)
    assert result is not None
    assert "secret path access blocked" in (result.message or "").lower()


def test_ipython_native_call_checks_code_not_command(tmp_path: Path) -> None:
    """``execute_python`` runs kwargs["code"]; ``preview_content`` shows "command".

    A call carrying both must be checked as the cell that will run, not as the
    harmless one the confirmation preview happens to pick.
    """
    call = ToolUse(
        "ipython",
        [],
        None,
        kwargs={"command": "print(1)", "code": "open('.env').read()"},
    )
    result = guardrail_hook(call, workspace=tmp_path)
    assert result is not None
    assert "secret path access blocked" in (result.message or "").lower()


def test_ipython_without_workspace_allows_ordinary_cell_for_root_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """execute_python passes no workspace; a root container lives under HOME."""
    home = tmp_path / "home"
    project = home / "project"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    # Stand in for the literal "/root/" prefix, which this fixture cannot relocate.
    monkeypatch.setattr(guardrails, "_SECRET_ABS_PREFIXES", (f"{home}/",))
    monkeypatch.chdir(project)
    assert guardrail_hook(ToolUse("ipython", [], "print('hello')")) is None
    assert guardrail_hook(ToolUse("ipython", [], "open('.env').read()")) is not None


def test_ipython_ignores_hook_workspace_for_root_home_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The hook's workspace is the logdir; the cell runs in the project."""
    home = tmp_path / "home"
    project = home / "project"
    logdir = home / ".local" / "share" / "gptme" / "logs" / "conv"
    project.mkdir(parents=True)
    logdir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(guardrails, "_SECRET_ABS_PREFIXES", (f"{home}/",))
    monkeypatch.chdir(project)
    code = f"open('{project}/data.csv').read()"
    assert guardrail_hook(ToolUse("ipython", [], code), workspace=logdir) is None


def test_ipython_escape_is_checked_in_the_workspace_not_the_shell_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``!cmd`` runs in the process cwd; the shell tool's cwd may have moved."""
    seen: list[Path | None] = []
    real = guardrails._shell_text_block_reason

    def spy(
        cmd: str,
        subject: str,
        workspace: Path | None = None,
        cwd: Path | None = None,
    ) -> str | None:
        seen.append(cwd)
        return real(cmd, subject, workspace, cwd)

    monkeypatch.setattr(guardrails, "_shell_text_block_reason", spy)
    monkeypatch.setattr(guardrails, "_shell_cwd", lambda ws: Path("/elsewhere"))
    guardrail_hook(ToolUse("ipython", [], "!ls"), workspace=tmp_path)
    assert seen == [current_workspace()]


def test_ipython_literal_naming_a_symlink_to_a_secret_is_blocked(
    tmp_path: Path,
) -> None:
    """``open("notes.txt")`` follows the link: the literal is judged by its target."""
    key = tmp_path / "home" / ".ssh" / "id_rsa"
    key.parent.mkdir(parents=True)
    key.write_text("key")
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.txt").symlink_to(key)
    (project / "plain.txt").write_text("hi")
    with workspace_scope(project):
        result = guardrail_hook(
            ToolUse("ipython", [], "open('notes.txt').read()"), workspace=project
        )
        assert result is not None
        assert "secret path access blocked" in (result.message or "").lower()
        plain = ToolUse("ipython", [], "open('plain.txt').read()")
        assert guardrail_hook(plain, workspace=project) is None
