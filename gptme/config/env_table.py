"""Reading the ``[env]`` table of a config file.

The docs and error messages name most settings ``GPTME_X``, so people write that
in ``[env]`` as well as the bare ``X``. Both are one setting. The bare name wins
within a table, as it used to be the only one read. Names are not rewritten on
load: a project's trust approval covers them as written.
"""

from typing import Any

_PREFIX = "GPTME_"


def env_table_get(env: dict, key: str) -> Any | None:
    """The value of ``key`` in a parsed ``[env]`` table, or None.

    An empty bare value wins too: it says that this table does not set ``key``.
    """
    bare = key.removeprefix(_PREFIX)
    return env[bare] if bare in env else env.get(f"{_PREFIX}{bare}")


def is_effective_env_value(value: Any | None) -> bool:
    """Whether a raw ``[env]`` value can be the source of a resolved setting.

    Compound values are dropped before the merge (``_drop_malformed_config_env``),
    so they never shadow a lower-priority layer and must not be reported as the
    source. Empty strings do shadow (the merge keeps them), so they still count.
    """
    return value is not None and not isinstance(value, (dict, list))


def sets_env(doc: dict, key: str) -> bool:
    """Whether a raw config document sets ``key`` under either name."""
    env = doc.get("env")
    bare = key.removeprefix(_PREFIX)
    return isinstance(env, dict) and any(
        is_effective_env_value(env.get(name)) for name in (bare, f"{_PREFIX}{bare}")
    )


def drop_overridden_names(env: dict, local_env: dict) -> None:
    """Drop from ``env`` what ``local_env`` sets under the setting's other name."""
    for name, value in local_env.items():
        if is_effective_env_value(value):
            bare = name.removeprefix(_PREFIX)
            env.pop(f"{_PREFIX}{bare}" if name == bare else bare, None)
