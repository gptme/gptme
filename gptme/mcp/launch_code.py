"""Which parts of an imported server's launch select the code that runs.

The ``/mcp load`` confirmation is read by a person deciding whether to run a
command, so these are shown as they are, never masked as possible secrets.
When in doubt a value counts as code: visibility wins ties.
"""

import re
from pathlib import Path

# Environment settings that make the launched process (or a tool it starts)
# load or execute code. Compared upper-cased.
_CODE_ENV_NAMES = frozenset(
    {
        "PATH",
        "ENV",
        "BASH_ENV",
        "ZDOTDIR",
        "SHELL",
        "EDITOR",
        "VISUAL",
        "PAGER",
        "BROWSER",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "SUDO_ASKPASS",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_PROXY_COMMAND",
        "GIT_EXTERNAL_DIFF",
        "GIT_EDITOR",
        "GIT_PAGER",
        "GIT_EXEC_PATH",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PERL5OPT",
        "PERL5LIB",
        "PERLLIB",
        "RUBYOPT",
        "RUBYLIB",
        "JAVA_TOOL_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "_JAVA_OPTIONS",
        "JAVA_OPTS",
        "CLASSPATH",
        "LUA_INIT",
        "PHPRC",
        "PHP_INI_SCAN_DIR",
        "DOTNET_STARTUP_HOOKS",
    }
)
# the dynamic loaders' variables, git's config-from-environment (which can name
# commands) and exported bash functions
_CODE_ENV_PREFIXES = ("LD_", "DYLD_", "GIT_CONFIG", "BASH_FUNC_")

# a path relative to the current or home directory, or a file named like code
_SCRIPT_PATH_RE = re.compile(
    r"(?:\.{1,2}|~)[/\\].*"
    r"|.*\.(?:[cm]?[jt]sx?|pyz?|pyw|sh|bash|zsh|rb|pl|php|lua|ps1|jar|exe|cmd|bat"
    r"|so|dylib|dll|node|wasm)",
    re.IGNORECASE | re.DOTALL,
)

# commands whose first operand is a script, module or package to run
_INTERPRETER_RE = re.compile(
    r"(?:python|pypy)[\d.]*w?|node|nodejs|deno|bun|tsx|ts-node|ruby|perl|php|lua"
    r"|rscript|java|bash|sh|zsh|dash|fish|pwsh|powershell"
    r"|npx|pnpx|bunx|uvx|uv|pnpm|yarn|pipx",
    re.IGNORECASE,
)
# ... after these subcommands
_SUBCOMMANDS = {
    "deno": {"run"},
    "bun": {"run", "x"},
    "uv": {"run", "tool"},
    "pnpm": {"run", "dlx", "exec"},
    "yarn": {"run", "dlx", "exec"},
    "pipx": {"run"},
}
# flags that take no value, so the operand after one is not the flag's. Per
# command: "-I" is a switch to python but takes a directory in ruby and perl.
_PYTHON_SWITCHES = {"-u", "-B", "-I", "-E", "-O", "-q"}
_RUNNER_SWITCHES = {"-y", "--yes", "-q", "--quiet"}
_SWITCHES = {
    "python": _PYTHON_SWITCHES,
    "python3": _PYTHON_SWITCHES,
    "npx": _RUNNER_SWITCHES,
    "pnpx": _RUNNER_SWITCHES,
    "bunx": _RUNNER_SWITCHES,
    "uvx": _RUNNER_SWITCHES,
    "node": {"--inspect", "--inspect-brk", "--enable-source-maps", "--no-warnings"},
}


def is_code_env(name: str) -> bool:
    """True if this environment variable can select code to execute."""
    name = name.upper()
    return name in _CODE_ENV_NAMES or name.startswith(_CODE_ENV_PREFIXES)


def is_script_path(value: str) -> bool:
    """True if ``value`` reads as a relative path or the name of a code file."""
    return "://" not in value and bool(_SCRIPT_PATH_RE.fullmatch(value))


def script_args(command: str, args: list[str]) -> int:
    """How many leading ``args`` may name what an interpreter is asked to run.

    That is everything up to and including the script, module or package. An
    operand right after a flag that might take a value doesn't end the search,
    even if it looks like a script: it may be a preload ("--require ./x.js").
    0 if ``command`` is not an interpreter.
    """
    stem = Path(command).stem.lower()
    # "python3.12" has the stem "python3"
    if not _INTERPRETER_RE.fullmatch(stem):
        return 0
    previous = ""
    for index, arg in enumerate(args):
        if not arg.startswith("-") and arg not in _SUBCOMMANDS.get(stem, ()):
            takes_value = (
                previous.startswith("-")
                and "=" not in previous
                and previous not in _SWITCHES.get(stem, ())
            )
            # "-m module", "-jar file", "-c code": what follows is for it
            names_code = previous in ("-m", "-jar", "-c", "-lc", "-e", "--eval")
            if names_code:
                return index + 1
            if not takes_value:
                # "uv run python -m module": the operand is itself a launcher
                nested = not is_script_path(arg)
                rest = script_args(arg, args[index + 1 :]) if nested else 0
                return index + 1 + rest
        previous = arg
    return len(args)
