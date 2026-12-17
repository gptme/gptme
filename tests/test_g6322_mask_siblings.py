"""Sibling probes for gptme#5576 / #6322 MCP load-preview masking.

Covers argv forms that carry NAME=value (container -e / --env= / -eNAME=),
positional DSNs, quoted libpq values, and look-alikes that must stay visible.

Lower-case ``pgpassword=`` and ``--pgpassword=`` (S4) stay visible by design:
they are not env-style names. Those cases live in
``test_load_prompt_keeps_fused_name_lookalikes_and_code_visible``.
"""

import pytest

from gptme.mcp import imports as m

S = "hunter2secretvalue"


def shown(command, args):
    return m._shown_args(command, args)


# --- fused env-style names in every argv form a container runner accepts ------
def test_fused_name_positional():
    assert S not in " ".join(shown("env", [f"PGPASSWORD={S}", "server"]))


def test_fused_name_container_env_equals():
    assert S not in " ".join(shown("docker", ["run", f"--env=PGPASSWORD={S}", "img"]))


def test_fused_name_container_dash_e_separate():
    assert S not in " ".join(shown("docker", ["run", "-e", f"PGPASSWORD={S}", "img"]))


def test_fused_name_container_dash_e_fused():
    # _is_code_setting documents "-eNAME=value" as a container form
    assert S not in " ".join(shown("docker", ["run", f"-ePGPASSWORD={S}", "img"]))


# --- look-alikes that must stay visible ------------------------------------------
@pytest.mark.parametrize(
    "arg",
    [
        "PGPASSFILE=/etc/pgpass",
        "PROXY_BYPASS=localhost",
        "OLDPWD=/home/u",
        "HOTKEY=ctrl",
    ],
)
def test_lookalikes_visible(arg):
    assert shown("env", [arg]) == [arg]


def test_command_after_fused_name_visible():
    # a value with spaces may be a command line
    assert shown("ssh", [f"PGPASSWORD={S} ./run.sh"]) == [f"PGPASSWORD={S} ./run.sh"]


# --- space-separated (libpq) DSNs ------------------------------------------------
def test_env_value_dsn_masked():
    assert S not in m._mask_connection_secrets(f"host=db port=5432 password={S}")


def test_env_value_dsn_sslpassword_masked():
    assert S not in m._mask_connection_secrets(f"host=db sslpassword={S}")


def test_env_value_dsn_quoted_password_masked():
    # libpq allows single-quoted values
    assert S not in m._mask_connection_secrets(f"host=db password='{S}'")


def test_env_value_dsn_tab_separated_masked():
    assert S not in m._mask_connection_secrets(f"host=db\tpassword={S}")


def test_env_value_dsn_trailing_space_masked():
    assert S not in m._mask_connection_secrets(f"password={S} ")


def test_env_value_semicolon_conn_string_still_masked():
    assert S not in m._mask_connection_secrets(f"Server=db;Password={S};")


def test_env_value_dsn_with_command_left_visible():
    v = f"password={S} ./run.sh"
    assert m._mask_connection_secrets(v) == v


def test_positional_dsn_argument_masked():
    # psql/pg MCP servers take the DSN as a positional argument
    assert S not in " ".join(shown("mcp-server-postgres", [f"host=db password={S}"]))


def test_positional_pem_argument_masked():
    pem = (
        f"-----BEGIN RSA PRIVATE KEY-----\n{S}+/ab\ncd==\n-----END RSA PRIVATE KEY-----"
    )
    assert S not in " ".join(shown("run-server", [pem]))
    assert shown("run-server", [pem]) == ["***"]
