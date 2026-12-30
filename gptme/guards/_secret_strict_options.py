"""The grep and ripgrep options the strict credential policy accepts."""

from __future__ import annotations

_VALUE_FREE = {
    "--files-with-matches",
    "--count",
    "--quiet",
    "--silent",
    "--line-number",
    "--no-filename",
    "--with-filename",
    "--ignore-case",
    "--extended-regexp",
    "--fixed-strings",
    "--perl-regexp",
    "--no-messages",
    "--recursive",
    "--dereference-recursive",
    "--hidden",
}
_WITH_VALUE = {
    "--exclude",
    "--exclude-dir",
    "--directories",
    "--regexp",
    "--file",
}
_RIPGREP_ONLY = {"--glob", "--follow", "--unrestricted"}


def strict_long_option(name: str, has_value: bool, ripgrep: bool) -> bool:
    """Return whether a long option is value-free; refuse one outside the policy."""
    allowed = _VALUE_FREE | _WITH_VALUE | (_RIPGREP_ONLY if ripgrep else set())
    if name not in allowed or (
        name in {"--exclude", "--exclude-dir"} and not has_value
    ):
        raise ValueError("search option outside strict policy")
    return name in _VALUE_FREE or name in {"--exclude", "--exclude-dir"}


def strict_short_flag_is_clean(flag: str, ripgrep: bool) -> bool:
    return flag in ("lcqnHhisIFPwx" if ripgrep else "lcqnHhisIFEPwxrR")
