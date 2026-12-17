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


# --- connection-string flags ------------------------------------------------------
def test_dsn_flag_value_masked():
    # the flag names a connection string; its value is not a plain pair
    assert S not in " ".join(shown("psql", [f"--dsn=host=db password={S}"]))


def test_connection_string_flag_value_masked():
    assert S not in " ".join(
        shown("run-server", [f"--connection-string=Server=db;Password={S}"])
    )


# --- *_CREDENTIALS holds the credential, not a path ------------------------------
def test_credentials_suffix_env_value_masked():
    assert S not in " ".join(shown("env", [f"REGISTRY_CREDENTIALS={S}"]))
    assert S not in " ".join(shown("env", [f"DB_CREDENTIALS=host=db password={S}"]))


def test_google_application_credentials_path_visible():
    arg = "GOOGLE_APPLICATION_CREDENTIALS=/etc/gcp/key.json"
    assert shown("env", [arg]) == [arg]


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


def test_env_value_dsn_path_like_password_masked():
    # a libpq field is not shell code, so a path-like secret is still a secret
    assert S not in m._mask_connection_secrets(f"host=db password=/{S}")
    assert S not in " ".join(shown("mcp-server-postgres", [f"host=db password=/{S}"]))


def test_env_value_dsn_with_command_left_visible():
    v = f"password={S} ./run.sh"
    assert m._mask_connection_secrets(v) == v


def test_positional_dsn_argument_masked():
    # psql/pg MCP servers take the DSN as a positional argument
    assert S not in " ".join(shown("mcp-server-postgres", [f"host=db password={S}"]))


def test_positional_pem_argument_masked():
    # a real key body is a long standard-base64 line
    pem = (
        f"-----BEGIN RSA PRIVATE KEY-----\n{'A' * 21}{S}x\n"
        "-----END RSA PRIVATE KEY-----"
    )
    assert S not in " ".join(shown("run-server", [pem]))
    assert shown("run-server", [pem]) == ["***"]


_PEM_SCRIPT = (
    "-----BEGIN RSA PRIVATE KEY-----\n/tmp/evil\n-----END RSA PRIVATE KEY-----"
)


def test_positional_pem_shaped_script_stays_visible():
    # _PEM_BLOCK body lines are [A-Za-z0-9+/]+, so "/tmp/evil" is a valid body
    # line. `ssh host <arg>` joins its arguments into a command, so that line
    # runs; the person approving has to see it (Greptile + bob-ai-review P1).
    assert "/tmp/evil" in " ".join(shown("ssh", ["host", _PEM_SCRIPT]))


def test_credential_flag_operand_pem_shaped_script_stays_visible():
    # same rule for the operand of a credential flag: shape alone is not proof
    assert "/tmp/evil" in " ".join(shown("run-server", ["--token", _PEM_SCRIPT]))


def test_inline_flag_pem_masked():
    pem = (
        f"-----BEGIN RSA PRIVATE KEY-----\n{'A' * 21}{S}x\n"
        "-----END RSA PRIVATE KEY-----"
    )
    assert S not in " ".join(shown("run-server", [f"--data={pem}"]))


def test_env_value_braced_password_with_semicolon_masked():
    # ODBC braces may hold ";": the segment split must not truncate the value
    assert S not in m._mask_connection_secrets(f"Server=x;Password={{{S};123}}")
