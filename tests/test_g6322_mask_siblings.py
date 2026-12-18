"""Sibling probes for gptme#5576 / #6322 MCP load-preview masking.

Covers argv forms that carry NAME=value (container -e / --env= / -eNAME=),
positional DSNs, quoted libpq values, and look-alikes that must stay visible.

Lower-case ``pgpassword=`` and ``--pgpassword=`` (S4) stay visible by design:
they are not env-style names. Those cases live in
``test_load_prompt_keeps_fused_name_lookalikes_and_code_visible``.
"""

import textwrap

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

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


def test_positional_pem_argument_stays_visible():
    # gptme#6433: a key is hidden only in a credential-named slot. A key block
    # carries free bytes, so hiding a positional operand by shape could hide code.
    pem = _real_key()
    assert shown("run-server", [pem]) != ["***"]
    assert "BEGIN PRIVATE KEY" in " ".join(shown("run-server", [pem]))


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


@pytest.mark.parametrize("flag", ["--eval", "-e", "-c", "-lc", "-r"])
def test_inline_code_operand_stays_visible(flag):
    arg = f"{flag}=token=12345"
    assert shown("node", [arg]) == [arg]


def test_inline_flag_pem_masked_only_under_credential_flag():
    pem = _real_key()
    assert shown("run-server", [f"--ssl-key={pem}"]) == ["--ssl-key=***"]
    assert "BEGIN PRIVATE KEY" in " ".join(shown("run-server", [f"--data={pem}"]))


def test_env_value_braced_password_with_semicolon_visible():
    # Ambiguous shell text wins over ODBC secret masking.
    value = f"Server=x;Password={{{S};123}}"
    assert m._mask_connection_secrets(value) == value


@pytest.mark.parametrize("width", [64, 70, 76, 4096])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\\n"])
@pytest.mark.parametrize(
    "prefix", [["--ssl-key"], ["--private-key="], ["API_KEY="], ["TLS_KEY="]]
)
def test_valid_key_wrapping_hidden(width, newline, prefix):
    # Fixed test-only key wrapped as OpenSSL (64), ssh-keygen (70), base64 (76)
    # and unwrapped tools write it. The decoded private key is the same.
    raw = _real_key()
    lines = raw.splitlines()
    body = "".join(lines[1:-1])
    pem = newline.join([lines[0], *textwrap.wrap(body, width), lines[-1]])
    args = prefix + [pem]
    if prefix and prefix[0].endswith("="):
        args = [prefix[0] + pem]
    rendered = shown("run-server", args)
    expected = [prefix[0] + "***"] if prefix[0].endswith("=") else [prefix[0], "***"]
    assert rendered == expected


# --- gptme#6433 review: judge the value, keep shell text visible -------------------
def _real_key() -> str:
    return (
        Ed25519PrivateKey.from_private_bytes(b"\xff" * 32)
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        .decode()
    )


def _slash_line_key() -> str:
    # a multi-line P-384 key with a full body line starting with "/", found by
    # walking deterministic private values
    for i in range(1, 400):
        pem = (
            ec.derive_private_key(i, ec.SECP384R1())
            .private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
            .decode()
        )
        if any(line.startswith("/") for line in pem.splitlines()[1:-2]):
            return pem
    raise AssertionError("no key with a slash-leading line")


def test_real_key_body_line_starting_with_slash_masked():
    # "/" is in the base64 alphabet, so ~1/64 of real body lines start with it.
    # The path check treated those as a path and leaked the whole key.
    pem = _slash_line_key()
    assert m._is_key_material(pem)
    assert shown("run-server", ["--ssl-key", pem]) == ["--ssl-key", "***"]


def test_short_wrapped_valid_key_with_path_line_stays_visible():
    # Bob's review, gptme#6433 pem.py:105: valid key, "/tmp/evil" on its own line
    lines = ["MC4CAQAwBQYDK2VwBCIEIP", "/tmp/evil", "A" * 33]
    pem = "\n".join(
        ["-----BEGIN PRIVATE KEY-----", *lines, "-----END PRIVATE KEY-----"]
    )
    arg = pem
    assert not m._is_key_material(arg)
    assert "/tmp/evil" in shown("ssh", ["host", arg])[1]
    # the same lines, wrapped uniformly but narrower than any PEM tool does
    body = "".join(lines)
    narrow = "\n".join(
        [
            "-----BEGIN PRIVATE KEY-----",
            *textwrap.wrap(body, 9),
            "-----END PRIVATE KEY-----",
        ]
    )
    assert not m._is_key_material(narrow)
    assert "MC4CAQAwB" in shown("ssh", ["host", narrow])[1]


@pytest.mark.parametrize(
    "flag", ["--auth-hook", "--command", "--exec", "--script", "--post-hook"]
)
def test_inline_code_named_flag_value_stays_visible(flag):
    # gptme#6433 imports.py:1724: the env form returns the argument untouched
    # for a code name; the inline flag form hid part of it
    arg = f"{flag}=x=1;token=./evil.sh"
    assert shown("run-server", [arg]) == [arg]


def test_hook_value_containing_a_url_stays_visible():
    # gptme#6433 imports.py:1643: "://" anywhere in the value disabled the guard
    arg = "RUN_HOOK=x=1;token=./evil.sh;u=https://h"
    assert shown("env", [arg]) == [arg]
    # a bare webhook URL is still a secret
    assert S not in " ".join(shown("env", [f"SLACK_AUTH_HOOK=https://h/{S}"]))


def test_pem_value_masked_only_under_credential_name():
    # "API_KEY=<pem>": the label makes the whole argument fail the shape check, so
    # the value is judged alone. "FOO=<pem>" is not a credential slot: shown.
    pem = _real_key()
    assert "BEGIN PRIVATE KEY" in " ".join(shown("env", [f"FOO={pem}"]))
    assert shown("env", [f"API_KEY={pem}"]) == ["API_KEY=***"]
    assert shown("env", [f"PGPASSWORD={pem}"]) == ["PGPASSWORD=***"]


@pytest.mark.parametrize(
    "value",
    [
        "Password={x;./evil.sh;z}",
        "host=db password={x;./evil.sh}",
        "Server=db;Password={x;./evil.sh;z}",
    ],
)
def test_braced_semicolon_command_visible_in_argv(value):
    assert shown("ssh", ["host", value]) == ["host", value]
    assert shown("run-server", ["--dsn=" + value]) == ["--dsn=" + value]


def test_braced_semicolon_in_space_separated_dsn_stays_visible():
    # braces in a space-separated (libpq) string are shell brace expansion,
    # not ODBC: "{x;./evil.sh}" is a command, so the approving user has to see it
    value = "host=db password={x;./evil.sh}"
    assert m._mask_connection_secrets(value) == value


def test_placeholder_like_field_value_not_corrupted():
    # a literal "__brace0__" in another field must survive the ODBC hold/restore
    assert (
        m._mask_connection_secrets("Host=__brace0__;Password={sekrit;123}")
        == "Host=__brace0__;Password={sekrit;123}"
    )


# --- review findings on c8f219aa9e26 (gptme#6433) ----------------------------
def test_odbc_driver_name_with_spaces_does_not_unmask_password():
    # a non-credential field is shown either way: only a credential field's
    # value can hide code, so it alone may stop the masking
    assert (
        m._mask_connection_secrets(
            "Driver={ODBC Driver 17 for SQL Server};Server=x;Password=sekrit123"
        )
        == "Driver={ODBC Driver 17 for SQL Server};Server=x;Password=***"
    )
    assert (
        m._mask_connection_secrets(
            "Driver={/opt/lib/libmsodbcsql.so};Password=sekrit123"
        )
        == "Driver={/opt/lib/libmsodbcsql.so};Password=***"
    )
    assert (
        m._mask_connection_secrets("SslCert='/etc/c.pem';Password=sekrit123")
        == "SslCert='/etc/c.pem';Password=***"
    )


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ("PG_DSN=password=sekrit123 host=db", "PG_DSN=password=*** host=db"),
        ("PG_DSN=host=db password=sekrit123", "PG_DSN=host=db password=***"),
        ("MSSQL_DSN=Password=sekrit123;Server=db", "MSSQL_DSN=Password=***;Server=db"),
    ],
)
def test_env_dsn_masked_whatever_the_field_order(env, expected):
    assert shown("docker", ["run", "-e", env]) == ["run", "-e", expected]


@pytest.mark.parametrize("form", ["--ssh-key ", "--private-key="])
def test_openssh_private_key_is_hidden(form):
    key = (
        Ed25519PrivateKey.generate()
        .private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.OpenSSH,
            serialization.NoEncryption(),
        )
        .decode()
    )
    body = key.splitlines()[1]
    args = [*form.split()[:1], key] if form.endswith(" ") else [form + key]
    if not form:
        args = [key]
    out = " ".join(shown("tool", args))
    assert body not in out


@pytest.mark.parametrize(
    "arg",
    [
        # the strings the env path keeps visible (test_mcp_import_previews RUN_HOOK
        # row), passed as container -e arguments and positional pairs
        "RUN_HOOK=token=./evil.sh;x=1",
        "AUTH_HOOK=token=./evil.sh;x=1",
        "MCP_INIT=password=./evil.sh;x=1",
    ],
)
def test_env_style_arg_name_without_connection_keeps_code_visible(arg):
    assert m._shown_args("docker", ["run", "-e", arg]) == ["run", "-e", arg]
    assert m._shown_args("env", [arg, "server"]) == [arg, "server"]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # attached container form keeps the decision the separate form makes
        (["-eAUTH_HOOK=token=./fetch.sh;x=1"], ["-eAUTH_HOOK=token=./fetch.sh;x=1"]),
        (["-eRUN_HOOK=token=./fetch.sh;x=1"], ["-eRUN_HOOK=token=./fetch.sh;x=1"]),
        # an uppercase ODBC field spelling is still a connection string
        (["SERVER=db;UID=user;PWD=sekrit123"], ["SERVER=db;UID=user;PWD=***"]),
        (
            ["-e", "SERVER=db;UID=user;PWD=sekrit123"],
            ["-e", "SERVER=db;UID=user;PWD=***"],
        ),
    ],
)
def test_attached_env_and_uppercase_dsn_fields(args, expected):
    assert m._shown_args("docker", ["run", *args]) == ["run", *expected]


# --- credential-named names holding a connection string (gptme#6433) ----------
@pytest.mark.parametrize(
    ("command", "args", "expected"),
    [
        # an env name that is a credential word but no connection keyword: the
        # label must not absorb the password field that follows it
        (
            "ssh",
            ["REGISTRY_CREDENTIALS=password=sekrit123 host=db"],
            ["REGISTRY_CREDENTIALS=password=*** host=db"],
        ),
        (
            "docker",
            ["-eREGISTRY_CREDENTIALS=password=sekrit123 host=db"],
            ["-eREGISTRY_CREDENTIALS=password=*** host=db"],
        ),
        # semicolon-delimited (ODBC-style) value under a credential name
        (
            "docker",
            ["SQL_CREDENTIALS=Password=sekrit123;Server=db"],
            ["SQL_CREDENTIALS=Password=***;Server=db"],
        ),
        (
            "docker",
            ["-eDB_CREDENTIALS=Server=db;Password=sekrit123"],
            ["-eDB_CREDENTIALS=Server=db;Password=***"],
        ),
        # a credential-named flag gets the masking the other flags get
        (
            "x",
            ["--credentials=host=db password=sekrit123"],
            ["--credentials=host=db password=***"],
        ),
        (
            "x",
            ["--credentials", "host=db password=sekrit123"],
            ["--credentials", "host=db password=***"],
        ),
        # code under a credential name stays visible
        ("ssh", ["API_KEY=x ./run.sh"], ["API_KEY=x ./run.sh"]),
        ("x", ["--token=./run.sh --flag"], ["--token=./run.sh --flag"]),
    ],
)
def test_credential_named_connection_strings(command, args, expected):
    assert shown(command, args) == expected


# --- review findings on 481681dd1 (P2 x2) -----------------------------------
_WEBHOOK = "https://hooks.slack.com/services/T0/B0/abcSecretXyz"


def test_webhook_url_under_hook_named_arg_masked():
    # "hook" names a script elsewhere, but a webhook URL carries its secret in
    # the path: SLACK_AUTH_HOOK=<url> must not be shown
    out = " ".join(shown("run-server", [f"SLACK_AUTH_HOOK={_WEBHOOK}"]))
    assert "abcSecretXyz" not in out


def test_hook_name_gate_depends_on_url_value():
    assert m._names_non_secret("AUTH_HOOK", "./evil.sh")
    assert not m._names_non_secret("SLACK_AUTH_HOOK", _WEBHOOK)


@pytest.mark.parametrize(
    "value",
    [
        "Server=x;Password={/Gx9+abc=}",
        "host=db password='/Gx9+abc'",
    ],
)
def test_quoted_base64_password_starting_with_slash_masked(value):
    out = m._mask_connection_secrets(value)
    assert "Gx9" not in out
    assert "Gx9" not in " ".join(shown("mcp-server-postgres", [value]))


def test_quoted_absolute_script_path_still_visible():
    v = "host=db password='/usr/local/bin/evil.sh'"
    assert m._mask_connection_secrets(v) == v


@pytest.mark.parametrize("password", ["p{9xQz7", "p}9xQz7", "p{9x}Qz7"])
def test_literal_brace_in_dsn_password_masked(password):
    dsn = f"Server=db;Password={password}"
    assert m._mask_connection_secrets(dsn) == "Server=db;Password=***"


@pytest.mark.parametrize("password", ["{./evil.sh}", "a{x,./evil.sh}", "{a"])
def test_braced_code_in_dsn_password_visible(password):
    dsn = f"Server=db;Password={password}"
    assert m._mask_connection_secrets(dsn) == dsn


def _ec_bundle(parameters: str) -> str:
    """What ``openssl ecparam -name prime256v1 -genkey`` writes."""
    key = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )
    return (
        "-----BEGIN EC PARAMETERS-----\n"
        f"{parameters}\n"
        "-----END EC PARAMETERS-----\n" + key.decode()
    )


def test_ec_parameters_and_key_masked():
    pem = _ec_bundle("BggqhkjOPQMBBw==")
    assert m._shown_args("tool", ["--ssl-key", pem]) == ["--ssl-key", "***"]
    assert m._shown_args("tool", [f"API_KEY={pem}"]) == ["API_KEY=***"]
    assert m._shown_args("tool", [pem]) != ["***"]


def test_command_in_parameters_block_visible():
    assert not m._is_key_material(_ec_bundle("/tmp/evil"))


def test_crafted_der_parameters_block_visible():
    # decodes to 30 0a + 10 bytes: passes an outer tag-and-length check, and
    # the middle line is what a remote shell would run (gptme#6433 review)
    pem = _ec_bundle("MAoA\n/tmp/evil\nAAA")
    assert not m._is_key_material(pem)
    assert "/tmp/evil" in m._shown_args("ssh", ["host", pem])[1]


@pytest.mark.parametrize(
    "parameters", ["BggqhkjOPQMBBw==", "BgUrgQQACg==", "BgUrgQQAIg=="]
)  # prime256v1, secp256k1, secp384r1
def test_known_curve_parameters_masked(parameters):
    assert m._is_key_material(_ec_bundle(parameters))


@pytest.mark.parametrize("parameters", ["BgNVBAM=", "MAMCAQE=", "BggqhkjOPQMBBwAA"])
def test_unknown_or_non_oid_parameters_visible(parameters):
    assert not m._is_key_material(_ec_bundle(parameters))


@pytest.mark.parametrize("name", ["RUN_HOOK", "AUTH_HOOK", "AUTH_PLUGIN"])
def test_hook_value_with_later_secret_field_visible(name):
    arg = f"{name}=x=1;token=./evil.sh"
    assert m._shown_args("tool", [arg]) == [arg]
    assert m._shown_args("docker", ["-e", arg]) == ["-e", arg]


@pytest.mark.parametrize("flag", ["--no-hook", "--skip-script", "--disable-plugin"])
def test_switch_named_like_code_flag_does_not_make_next_arg_code(flag):
    # Bob's review, gptme#6433 imports.py:1806: a boolean switch takes no operand,
    # so the argument after it is masked as any other
    assert m._shown_args("srv", [flag, "PGPASSWORD=sekrit123"]) == [
        flag,
        "PGPASSWORD=***",
    ]
    # the non-switch form still treats its operand as code
    plain = flag.split("-", 3)[-1]
    assert m._shown_args("srv", [f"--{plain}", "PGPASSWORD=sekrit123"]) == [
        f"--{plain}",
        "PGPASSWORD=sekrit123",
    ]


def _real_cert() -> str:
    import datetime

    from cryptography import x509
    from cryptography.x509.oid import NameOID

    key = Ed25519PrivateKey.from_private_bytes(b"\xff" * 32)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, None)
    )
    return cert.public_bytes(serialization.Encoding.PEM).decode()


def test_bundle_with_free_bytes_in_positional_operand_stays_visible():
    # Bob's review, gptme#6433 pem.py:124: a key+certificate bundle carries free
    # bytes (extension, OpenSSH comment) that can spell a command on a full-width
    # line, so no wrapping check can prove a positional block holds none. Only a
    # credential-named slot hides a key.
    bundle = _real_key() + "\n" + _real_cert()
    assert shown("ssh", ["host", bundle]) != ["host", "***"]
    assert "BEGIN CERTIFICATE" in " ".join(shown("ssh", ["host", bundle]))
    assert shown("ssh", ["host", "--tls-key", bundle])[2] == "***"
