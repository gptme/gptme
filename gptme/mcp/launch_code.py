"""Which environment settings of an imported server's launch select code.

The ``/mcp load`` confirmation is read by a person deciding whether to run a
command, so these are shown, including any secret inside them. When in doubt a
value counts as code: visibility wins ties.
"""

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
        "UV_PYTHON",
    }
)
# the dynamic loaders' variables, git's config-from-environment (which can name
# commands) and exported bash functions
_CODE_ENV_PREFIXES = ("LD_", "DYLD_", "GIT_CONFIG", "BASH_FUNC_")

# Code settings whose value is a file or directory, or a list of them, never a
# URL: "https://x@h/a.sh" there names the local file "./https:/x@h/a.sh".
_PATH_ENV_NAMES = frozenset(
    {
        "PATH",
        "SHELL",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "SUDO_ASKPASS",
        "GIT_SSH",
        "UV_PYTHON",
        "ENV",
        "BASH_ENV",
        "ZDOTDIR",
        "NODE_PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PERL5LIB",
        "PERLLIB",
        "RUBYLIB",
        "CLASSPATH",
        "PHPRC",
        "PHP_INI_SCAN_DIR",
        "DOTNET_STARTUP_HOOKS",
        "GIT_EXEC_PATH",
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
    }
)


# Environment settings that decide where a package runner downloads the code it
# runs from. Compared upper-cased.
_PACKAGE_SOURCE_ENV_NAMES = frozenset(
    {
        "NPM_CONFIG_REGISTRY",
        "UV_INDEX",
        "UV_DEFAULT_INDEX",
        "UV_INDEX_URL",
        "UV_EXTRA_INDEX_URL",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
        "UV_FIND_LINKS",
        "PIP_FIND_LINKS",
        "BUN_CONFIG_REGISTRY",
        "YARN_NPM_REGISTRY_SERVER",
    }
)


def is_package_source_env(name: str) -> bool:
    """True if this environment variable selects where code is installed from."""
    return name.upper() in _PACKAGE_SOURCE_ENV_NAMES


def is_code_env(name: str) -> bool:
    """True if this environment variable can select code to execute."""
    name = name.upper()
    return name in _CODE_ENV_NAMES or name.startswith(_CODE_ENV_PREFIXES)


def is_path_env(name: str, value: str = "") -> bool:
    """True if this value names file paths, rather than code containing URLs."""
    name = name.upper()
    # Shells expand these startup-file settings before opening the file.
    if name in {"BASH_ENV", "ENV"} and ("$" in value or "`" in value):
        return False
    return name in _PATH_ENV_NAMES or name.startswith("DYLD_")
