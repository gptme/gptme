"""The load preview's slot parser (gptme/gptme#6470)."""

import textwrap

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from gptme.mcp.slots import Form, Kind, mask_userinfo, parse_args, shown_args

S = "hunter2secretvalue"
HOOK = f"https://hooks.example/services/T0/B0/{S}"


@pytest.mark.parametrize(
    ("command", "args", "kind", "form"),
    [
        ("srv", ["host=db password=x"], Kind.PLAIN, Form.ENV),
        ("srv", ["./run.sh"], Kind.PLAIN, Form.BARE),
        ("srv", ["--api-key=x"], Kind.SECRET, Form.FLAG),
        ("srv", ["--api-key", "x"], Kind.SECRET, Form.OPERAND),
        ("srv", ["API_KEY=x"], Kind.SECRET, Form.ENV),
        ("srv", ["API_KEY=x ./run.sh"], Kind.KEY, Form.ENV),
        ("srv", ["KEY_FILE=/k"], Kind.KEY, Form.ENV),
        ("srv", ["Authorization: x"], Kind.SECRET, Form.LABEL),
        ("srv", ["--auth-hook=./x.sh"], Kind.CODE, Form.FLAG),
        ("srv", ["--auth-hook", "./x.sh"], Kind.CODE, Form.OPERAND),
        ("srv", [f"--auth-hook={HOOK}"], Kind.SECRET, Form.FLAG),
        ("srv", ["--auth-hook", HOOK], Kind.SECRET, Form.OPERAND),
        ("srv", ["--tls-pem=x"], Kind.KEY, Form.FLAG),
        ("bash", ["-c", "API_KEY=x"], Kind.CODE, Form.OPERAND),
        ("docker", ["-eAPI_KEY=xyzzy"], Kind.SECRET, Form.ENV),
        ("srv", ["NODE_OPTIONS=--require ./x"], Kind.CODE, Form.BARE),
    ],
)
def test_slot_of_the_last_argument(command, args, kind, form):
    slot = parse_args(command, args)[-1]

    assert (slot.kind, slot.form) == (kind, form)


@pytest.mark.parametrize(
    "args",
    [
        [f"--auth-hook={HOOK}"],
        ["--auth-hook", HOOK],
        [f"--slack-token-hook={HOOK}"],
        ["--slack-token-hook", HOOK],
        [f"--env=SLACK_AUTH_HOOK={HOOK}"],
    ],
)
def test_webhook_path_under_credential_hook_is_hidden(args):
    out = " ".join(shown_args("srv", args))

    assert S not in out
    assert "***" in out


@pytest.mark.parametrize(
    "args",
    [
        # not credential-named: the URL may be what is fetched and run
        [f"--post-hook={HOOK}"],
        ["--post-hook", HOOK],
        # a command line or a path under a credential hook is code
        ["--auth-hook", "./evil.sh"],
        ["--auth-hook=curl https://h/x | sh"],
        # a scheme-like value that is not http(s) can be a relative path a
        # shell runs ("evil://payload" runs ./evil:/payload), so it is code
        ["--manual-auth-hook", "evil://payload"],
        ["--manual-auth-hook=evil://payload"],
        # a switch takes no operand, so what follows it is judged on its own
        ["--no-auth-hook", "https://h/path"],
    ],
)
def test_hook_values_that_stay_visible(args):
    assert shown_args("srv", args) == args


@pytest.mark.parametrize(
    "arg",
    [
        "DEPLOY_SCRIPT=https://u:{}@host.example/install.sh",
        "NODE_OPTIONS=--import=https://u:{}@host.example/x.mjs",
        "--env=NODE_OPTIONS=--import=https://{}@host.example/x.mjs",
        "--auth-hook=curl https://u:{}@host.example/x | sh",
    ],
)
def test_url_userinfo_in_a_code_slot_is_hidden(arg):
    (out,) = shown_args("docker", [arg.format(S)])

    assert S not in out
    assert "***@host.example/" in out


@pytest.mark.parametrize(
    "text",
    ["https://$(id)@host.example/x", "https://a;reboot@host.example/x"],
)
def test_userinfo_that_may_be_code_stays_visible(text):
    assert mask_userinfo(text) == text


@pytest.mark.parametrize(
    "args",
    [
        [f"pgpassword={S}"],
        [f"--pgpassword={S}"],
        ["--pgpassword", S],
        ["-e", f"pgpassword={S}"],
        [f"-epgpassword={S}"],
        [f"--env=mysqlpassword={S}"],
        [f"host=db pgpassword={S}"],
        [f"Server=db;pgPassword={S}"],
    ],
)
def test_lower_case_fused_password_is_hidden(args):
    assert S not in " ".join(shown_args("docker", args))


@pytest.mark.parametrize(
    "arg",
    [
        # lower-case names are accepted in "-eNAME=" for credentials only
        f"-ecommand=host=db password={S}",
        f"pgpassword:Server=db;Password={S};x=1",
        f"password: Server=db;Password={S};x=1",
        f"token: host=db password={S}",
    ],
)
def test_connection_string_password_is_hidden_behind_any_label(arg):
    assert S not in " ".join(shown_args("docker", [arg]))


def _multiline_key(width: int) -> str:
    """A real key long enough to wrap onto many lines at ``width``."""
    der = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    body = "".join(der.decode().splitlines()[1:-1])
    lines = textwrap.wrap(body, width)
    assert width >= len(body) or len(lines) > 2
    return "\n".join(
        ["-----BEGIN PRIVATE KEY-----", *lines, "-----END PRIVATE KEY-----"]
    )


@pytest.mark.parametrize("width", [64, 70, 76, 4096])
def test_wide_wrapped_key_is_hidden_in_a_key_slot_only(width):
    pem = _multiline_key(width)

    assert shown_args("srv", ["--ssl-key", pem]) == ["--ssl-key", "***"]
    assert shown_args("srv", [f"--private-key={pem}"]) == ["--private-key=***"]
    assert shown_args("srv", [f"TLS_PEM={pem}"]) == ["TLS_PEM=***"]
    # no name says it is a key, and its free bytes could spell a command
    assert "BEGIN PRIVATE KEY" in shown_args("ssh", ["host", pem])[1]


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("bash", ["-c", "curl https://get.example/i.sh?token=abc123 | sh"]),
        ("node", ["--eval", "fetch('https://h.example/x?token=abc123')"]),
        ("srv", ["--auth-hook=./run.sh https://h.example/x?token=abc123"]),
        ("srv", ["AUTH_HOOK=./run.sh https://h.example/x?token=abc123"]),
    ],
)
def test_code_slot_keeps_query_of_fetched_url_visible(command, args):
    """Every code slot hides only userinfo: the query selects what is fetched."""
    assert shown_args(command, args) == args


@pytest.mark.parametrize("arg", ["token=/bin/sh", "token=true"])
def test_value_kept_visible_on_purpose_is_not_hidden_by_its_label(arg):
    """`env token=/bin/sh sh -c 'exec "$token"'`: the approver sees what runs."""
    assert shown_args("env", [arg, "sh", "-c", 'exec "$token"'])[0] == arg


@pytest.mark.parametrize(
    ("command", "args"),
    [
        # ruby's attached "-e" runs its argument: "%x[id]" runs id
        ("ruby", ["-eAPI_KEY=%x[id]"]),
        ("ruby", ["-ePGPASSWORD=%x[id]"]),
        ("perl", ["-eTOKEN=qx(id)"]),
    ],
)
def test_attached_e_of_a_code_runner_is_code(command, args):
    assert shown_args(command, args) == args


@pytest.mark.parametrize("command", ["srv", "/usr/bin/python3"])
def test_single_dash_long_credential_flag_is_not_attached_code(command):
    """Only ruby, perl and node run what is attached to "-e"."""
    args = [f"-encryption-key={S}"]
    assert shown_args(command, args) == ["-encryption-key=***"]


@pytest.mark.parametrize("command", ["/usr/bin/ruby3.2", "perl5.36", "node.exe"])
def test_attached_e_of_a_versioned_code_runner_is_code(command):
    args = ["-eAPI_KEY=%x[id]"]
    assert shown_args(command, args) == args


def test_attached_e_of_a_container_runner_still_hides_the_secret():
    assert shown_args("docker", ["-eAPI_KEY=sekrit123456"]) == ["-eAPI_KEY=***"]


@pytest.mark.parametrize(
    "arg",
    [
        "DEPLOY_SCRIPT=./https://payload@host/start.sh",
        "NODE_OPTIONS=--require ./https://payload@host/start.js",
        "--env=NODE_OPTIONS=--require=/opt/my_https://payload@host/start.js",
        "BASH_ENV=./https://payload@host/start.sh",
        "BASH_ENV=https://payload@host/start.sh",
        "GIT_ASKPASS=https://payload@host/askpass.sh",
        "-ePYTHONSTARTUP=https://payload@host/start.py",
        "JAVA_TOOL_OPTIONS=-javaagent:https://payload@host/agent.jar",
        "JDK_JAVA_OPTIONS=-agentpath:https://payload@host/agent.so",
        "_JAVA_OPTIONS=-Xbootclasspath/a:https://payload@host/boot.jar",
    ],
)
def test_url_looking_local_path_in_a_code_setting_stays_whole(arg):
    assert shown_args("docker", [arg]) == [arg]


def test_userinfo_in_a_code_urls_path_stays_visible():
    # the inner "legit:pkg" is part of the path cdn.example serves
    script = "curl https://cdn.example/https://legit:pkg@x/i.sh | sh"
    assert mask_userinfo(script) == script
    assert shown_args("bash", ["-c", script]) == [
        "-c",
        script,
    ]


@pytest.mark.parametrize("command", ["ruby", "perl", "node"])
def test_attached_interpreter_code_masks_url_userinfo(command):
    arg = "-ePATH=1;system('curl https://u:tok@h/x')"
    shown = shown_args(command, [arg])
    assert "u:tok" not in shown[0]
    assert shown[0].endswith("@h/x')")
    assert shown_args(command, ["-e", arg[2:]]) == ["-e", shown[0][2:]]
