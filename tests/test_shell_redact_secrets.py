"""Secret values printed by shell commands must not reach the conversation.

Regression for an accidental ``env`` dump: a script's comment line broke a
backslash-continued ``env -u ... cmd`` so ``env`` ran bare and printed every
credential in the environment into the tool result.
"""

import pytest

import gptme.tools.shell as shell_module
from gptme.tools.shell import execute_shell
from gptme.util.redact import redact_secret_values_from_output

# Built at runtime so the literal never looks like a committed credential.
GH_TOKEN = "gh" + "p_" + "A1b2C3d4" * 5
OR_KEY = "sk-" + "or-v1-" + "0123456789abcdef" * 4
OPAQUE = "Zq8" + "x7WmK2pL9vR4tY6uN3bH5jC1"


def test_env_dump_values_are_redacted():
    text = (
        f"GITHUB_TOKEN={GH_TOKEN}\n"
        f"OPENROUTER_API_KEY={OR_KEY}\n"
        f"export SERVICE_SECRET='{OPAQUE}'\n"
        "HOME=/home/bob\n"
    )
    out, n = redact_secret_values_from_output(text)
    assert n == 3
    assert GH_TOKEN not in out and OR_KEY not in out and OPAQUE not in out
    assert "GITHUB_TOKEN=[REDACTED]\n" in out
    assert "HOME=/home/bob\n" in out


def test_yaml_style_value_is_redacted():
    out, n = redact_secret_values_from_output(f"  github_token: {GH_TOKEN}\n")
    assert n == 1
    assert out == "  github_token: [REDACTED]\n"


def test_indented_dotenv_assignment_is_redacted():
    """Indented dotenv entries (valid in some loaders) must not bypass redaction."""
    out, n = redact_secret_values_from_output(f"  GITHUB_TOKEN={GH_TOKEN}\n")
    assert n == 1
    assert GH_TOKEN not in out
    assert "GITHUB_TOKEN=[REDACTED]" in out


@pytest.mark.parametrize(
    "line",
    [
        "TOKEN_LIMIT = 4096\n",
        'API_KEY = os.environ["OPENAI_API_KEY"]\n',
        'GITHUB_TOKEN="$(gh auth token)"\n',
        "password: ${DB_PASSWORD}\n",
        "max_tokens: 1024\n",
        'GITHUB_TOKEN = "ghp_" + secrets.token_hex(20)\n',
        'GITHUB_TOKEN = "ghp_" + suffix\n',
        "API_KEY = sk_placeholder()\n",
    ],
)
def test_source_code_lines_are_kept(line):
    """Shell output often holds source code the agent will edit next."""
    out, n = redact_secret_values_from_output(line)
    assert n == 0
    assert out == line


@pytest.mark.parametrize(
    "value",
    [
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.aB3_dE-fG4hI5jK6",
        "Zq8_x7Wm-K2pL9vR4tY6uN3bH5jC1",
        "0123456789abcdef0123456789abcdef",
    ],
)
@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_output_specific_credentials(value, quote):
    out, n = redact_secret_values_from_output(f"SERVICE_TOKEN={quote}{value}{quote}\n")
    assert n == 1
    assert value not in out
    assert out == "SERVICE_TOKEN=[REDACTED]\n"


@pytest.mark.parametrize(
    "line",
    [
        # pytest assertion introspection of an env mapping (one line)
        "E       assert 'FOO' in {{'PATH': '/usr/bin', 'OPENROUTER_API_KEY': '{key}'}}\n",
        # pytest locals section
        "env       = {{'HOME': '/home/bob', 'SERVICE_API_TOKEN': '{opaque}'}}\n",
        # mock call repr
        "call('cmd', env={{'ANTHROPIC_API_KEY': '{key}'}})\n",
        # assertion diff rows, quoted and unquoted
        "E         - 'OPENROUTER_API_KEY': '{key}',\n",
        "E         OPENROUTER_API_KEY: '{key}'\n",
        # one-line JSON
        '{{"token": "{opaque}", "x": 1}}\n',
        # name-less vendor-prefixed value
        "E       AssertionError: {key} != None\n",
        # header
        "Authorization: Bearer {key}\n",
        # Whole-name matching must retain prefixes, suffixes and punctuation.
        "call(MY_service-ToKeN_suffix='{opaque}')\n",
        "config = {{'some-token-field': '{opaque}'}}\n",
    ],
)
def test_credentials_in_non_line_anchored_output_are_redacted(line):
    """Failing-test output prints credentials mid-line, not as ``NAME=value``."""
    text = line.format(key=OR_KEY, opaque=OPAQUE)
    out, n = redact_secret_values_from_output(text)
    assert n == 1
    assert OR_KEY not in out and OPAQUE not in out
    assert "[REDACTED]" in out
    # Surrounding context is kept so the failure stays debuggable.
    assert out.count("\n") == text.count("\n")


@pytest.mark.parametrize(
    "line",
    [
        "E       assert {'PATH': '/usr/bin', 'MAX_TOKENS': '4096'} == {}\n",
        "env = {'HOME': '/home/bob', 'GITHUB_TOKEN': 'ghp_'}\n",
        "pip install scikit-learn sk-learn-pipeline-run-with-many-parts\n",
        "task-run-20261107-sk-learn-benchmark-results\n",
        "commit 0123456789abcdef0123456789abcdef01234567\n",
        "token=parser.py\n",
        "E   AssertionError: expected the password field to be empty\n",
        "config = {'api_key': os.environ['X']}\n",
        "call(api_key='placeholder')\n",
    ],
)
def test_non_credential_mid_line_text_is_kept(line):
    out, n = redact_secret_values_from_output(line)
    assert n == 0
    assert out == line


@pytest.mark.parametrize(
    "value",
    [
        "gh" + "p_" + "A" * 36,
        "github_" + "pat_" + "a" * 40,
        "sk-" + "A" * 32,
        "sk-" + "proj-" + "a" * 32,
        "sk-" + "svcacct-" + "A" * 32,
        "xox" + "b-" + "a" * 32,
        "glpat-" + "a" * 32,
        "AIza" + "a" * 32,
        "npm_" + "a" * 32,
        "dckr_" + "pat_" + "a" * 32,
        "rk_" + "live_" + "a" * 32,
        "pplx-" + "a" * 48,
        "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12,
    ],
)
def test_alphabetic_credential_bodies_are_redacted(value):
    text = f"Authorization: Bearer {value}\n"
    out, n = redact_secret_values_from_output(text)
    assert out == "Authorization: Bearer [REDACTED]\n"
    assert n == 1


@pytest.mark.parametrize(
    "template",
    ["Authorization: Bearer {}\n", "E   AssertionError: {} != None\n"],
)
def test_embedded_google_oauth_access_token_is_redacted(template):
    value = "ya" + "29." + "A1B2C3D4_ef-gh" * 3
    out, n = redact_secret_values_from_output(template.format(value))
    assert out == template.format("[REDACTED]")
    assert n == 1


@pytest.mark.parametrize("template", ["Authorization: Bearer {}\n", "E   -{}\n"])
def test_jwt_with_short_payload_is_redacted(template):
    value = "eyJhbGciOiJIUzI1NiJ9" + ".e30." + "aB3_dE-fG4hI5jK6"
    assert redact_secret_values_from_output(template.format(value)) == (
        template.format("[REDACTED]"),
        1,
    )


@pytest.mark.parametrize("prefix", ["-", "E         -", "    -", "E         --"])
def test_removed_jwt_line_is_redacted(prefix):
    value = "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12
    assert redact_secret_values_from_output(f"{prefix}{value}\n") == (
        f"{prefix}[REDACTED]\n",
        1,
    )


@pytest.mark.parametrize(
    "word",
    ["x" * 32000, "token" * 6400, "eyJ_" * 64000, "eyJ-" * 64000],
    ids=["plain-word", "repeated-keyword", "jwt-underscore", "jwt-hyphen"],
)
def test_long_non_matching_output_does_not_stall(word):
    """A generous subprocess deadline bounds regex hangs, not normal latency."""
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from gptme.util.redact import redact_secret_values_from_output; "
                "text = sys.stdin.read(); "
                "assert redact_secret_values_from_output(text) == (text, 0)"
            ),
        ],
        input=word,
        text=True,
        check=True,
        timeout=10,
    )


@pytest.mark.parametrize("final", [False, True])
def test_background_display_and_logs_are_redacted(tmp_path, final):
    from unittest.mock import Mock

    from gptme.tools.shell_background import (
        BackgroundJob,
        _write_job_log,
        format_job_output,
    )

    stdout = f"\x1b[32mGITHUB_TOKEN={GH_TOKEN}\x1b[0m\n" + "ok\n" * 3000
    stderr = f"API_KEY={OR_KEY}\n"
    job = BackgroundJob(
        id=1,
        command="synthetic-output",
        process=Mock(),
        start_time=0,
        stdout_buffer=[stdout],
        stderr_buffer=[stderr],
        log_dir=tmp_path,
    )
    if final:
        _write_job_log(job, stdout, stderr, final=True)
    rendered = format_job_output(job, stdout, stderr)
    assert job.log_path is not None
    saved = job.log_path.read_text()
    for text in (rendered, saved):
        assert GH_TOKEN not in text
        assert OR_KEY not in text
        assert "API_KEY=[REDACTED]" in text
    assert "GITHUB_TOKEN=[REDACTED]" in saved
    assert "Redacted secret values on 2 output lines" in rendered


def test_background_redaction_opt_out(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from gptme.tools.shell_background import (
        BackgroundJob,
        _write_job_log,
        format_job_output,
    )

    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    text = f"GITHUB_TOKEN={GH_TOKEN}\n"
    job = BackgroundJob(
        id=1, command="synthetic-output", process=Mock(), start_time=0, log_dir=tmp_path
    )
    assert GH_TOKEN in format_job_output(job, text, "")
    path = _write_job_log(job, text, "", final=True)
    assert path is not None and GH_TOKEN in path.read_text()


def _run(monkeypatch, command: str) -> str:
    monkeypatch.setattr(
        shell_module, "check_with_shellcheck", lambda cmd: (False, False, "")
    )
    messages = list(execute_shell(None, None, {"command": command}))
    return "\n".join(m.content for m in messages)


def test_shell_tool_redacts_env_dump(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", GH_TOKEN)
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    result = _run(monkeypatch, "env | grep -E '^(GITHUB_TOKEN|OPENROUTER_API_KEY)='")

    assert GH_TOKEN not in result
    assert OR_KEY not in result
    assert "GITHUB_TOKEN=[REDACTED]" in result
    assert "Redacted secret values on 2 output lines" in result


def test_shell_tool_redacts_stderr(monkeypatch):
    monkeypatch.setenv("FAKE_VALUE", OR_KEY)
    result = _run(monkeypatch, 'echo "API_KEY=$FAKE_VALUE" >&2')
    assert OR_KEY not in result
    assert "API_KEY=[REDACTED]" in result


def test_shell_tool_redaction_opt_out(monkeypatch):
    monkeypatch.setenv("GPTME_SHELL_REDACT_SECRETS", "0")
    monkeypatch.setenv("FAKE_VALUE", GH_TOKEN)
    result = _run(monkeypatch, 'echo "GITHUB_TOKEN=$FAKE_VALUE"')
    assert GH_TOKEN in result
    assert "Redacted secret values" not in result


@pytest.mark.slow
@pytest.mark.parametrize("promote", [False, True])
def test_real_background_output_is_redacted(monkeypatch, tmp_path, promote):
    """Promotion, explicit background, output/wait and completion share the guard."""
    from gptme.tools.shell_background import (
        background_job_completion_hook,
        list_background_jobs,
        reset_background_jobs,
    )
    from gptme.tools.shell_job_commands import (
        execute_output_command,
        execute_wait_command,
    )

    reset_background_jobs()
    monkeypatch.setenv("FAKE_VALUE", GH_TOKEN)
    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "0.25")
    monkeypatch.setattr(
        shell_module, "check_with_shellcheck", lambda cmd: (False, False, "")
    )
    shell = shell_module.ShellSession(cwd=str(tmp_path))
    shell_module.set_shell(shell)
    try:
        messages = list(
            execute_shell(
                None,
                None,
                {
                    "command": 'printf "GITHUB_TOKEN=%s\\n" "$FAKE_VALUE"; sleep 1',
                    "background": "false" if promote else "true",
                },
            )
        )
        job = list_background_jobs()[0]
        messages.extend(execute_output_command(str(job.id)))
        messages.extend(execute_wait_command(str(job.id), "5"))
        messages.extend(background_job_completion_hook(None))
        result = "\n".join(m.content for m in messages)
        assert GH_TOKEN not in result
        assert "GITHUB_TOKEN=[REDACTED]" in result
        if promote:
            assert "Output so far" in messages[0].content
            assert "GITHUB_TOKEN=[REDACTED]" in messages[0].content
    finally:
        reset_background_jobs()
        shell.close()
        shell_module.get_shell().close()


@pytest.mark.parametrize("ending", ["\r\n", "\r", "\n", ""])
@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_output_preserves_line_endings(ending, quote):
    out, n = redact_secret_values_from_output(
        f"GITHUB_TOKEN={quote}{GH_TOKEN}{quote}{ending}"
    )
    assert n == 1
    assert out == f"GITHUB_TOKEN=[REDACTED]{ending}"


def test_incremental_output_retains_assignment_context(monkeypatch):
    from unittest.mock import Mock

    import gptme.tools.shell_background as background
    import gptme.tools.shell_job_commands as job_commands

    job = background.BackgroundJob(
        id=1,
        command="synthetic-output",
        process=Mock(),
        start_time=0,
        stdout_buffer=["GITHUB_TOKEN="],
        stderr_buffer=["SERVICE_TOKEN="],
    )
    monkeypatch.setattr(job_commands, "get_background_job", lambda _: job)
    first = list(job_commands.execute_output_command("1 --new"))
    job.stdout_buffer.append(GH_TOKEN + "\n")
    job.stderr_buffer.append(OR_KEY + "\n")
    second = list(job_commands.execute_output_command("1 --new"))
    rendered = "\n".join(m.content for m in first + second)
    assert GH_TOKEN not in rendered
    assert OR_KEY not in rendered
    assert "GITHUB_TOKEN=[REDACTED]" in rendered
    assert "SERVICE_TOKEN=[REDACTED]" in rendered
    third = list(job_commands.execute_output_command("1 --new"))
    assert "No new output" in third[0].content


@pytest.mark.parametrize("quote", ["", "'", '"'])
def test_dotenv_comment_does_not_hide_credential(quote):
    text = f"GITHUB_TOKEN={quote}{GH_TOKEN}{quote} # production\n"
    out, n = redact_secret_values_from_output(text)
    assert n == 1
    assert GH_TOKEN not in out


def test_partial_background_credential_is_not_published():
    from unittest.mock import Mock

    from gptme.tools.shell_background import BackgroundJob, format_job_output

    prefix = OPAQUE[:20]
    job = BackgroundJob(id=1, command="synthetic", process=Mock(), start_time=0)
    result = format_job_output(job, f"SERVICE_TOKEN={prefix}", "")
    assert prefix not in result


@pytest.mark.slow
def test_evicted_assignment_context_cannot_leak_to_log(tmp_path):
    from unittest.mock import Mock

    from gptme.tools.shell_background import (
        _MAX_BUFFER_SIZE,
        BackgroundJob,
        format_job_output,
    )

    job = BackgroundJob(
        id=1, command="synthetic", process=Mock(), start_time=0, log_dir=tmp_path
    )
    for chunk in (
        "GITHUB_TOKEN=",
        GH_TOKEN + "\n",
        "ok\n" * (_MAX_BUFFER_SIZE // 3 - 15),
    ):
        job._stdout_buffer_start += job._append_to_buffer(job.stdout_buffer, chunk)
    assert job.get_output()[0].startswith(GH_TOKEN)
    result = format_job_output(job, *job.get_output())
    assert GH_TOKEN not in result
    assert job.log_path is not None
    assert GH_TOKEN not in job.log_path.read_text()


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_incremental_output_after_eviction_keeps_new_lines(monkeypatch, stream):
    from unittest.mock import Mock

    import gptme.tools.shell_background as background
    import gptme.tools.shell_job_commands as job_commands

    job = background.BackgroundJob(
        id=1, command="synthetic", process=Mock(), start_time=0
    )
    buffer = getattr(job, f"{stream}_buffer")
    buffer.append(GH_TOKEN + "\nold output\n")
    setattr(job, f"_{stream}_buffer_start", 13)
    monkeypatch.setattr(job_commands, "get_background_job", lambda _: job)
    first = list(job_commands.execute_output_command("1 --new"))[0].content
    assert GH_TOKEN not in first
    assert "old output" in first
    buffer.append("build succeeded\n")
    second = list(job_commands.execute_output_command("1 --new"))[0].content
    assert "build succeeded" in second
    assert "prefix was evicted" not in second
    third = list(job_commands.execute_output_command("1 --new"))[0].content
    assert "No new output" in third


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("draining", [False, True])
def test_finished_background_source_without_newline(
    monkeypatch, tmp_path, stream, draining
):
    from unittest.mock import Mock

    import gptme.tools.shell_background as background
    import gptme.tools.shell_job_commands as job_commands

    process = Mock(returncode=0)
    process.poll.return_value = 0
    job = background.BackgroundJob(
        id=1, command="synthetic", process=process, start_time=0, log_dir=tmp_path
    )
    if draining:
        job._reader_thread = Mock()
        job._reader_thread.is_alive.return_value = True
    text = "ok\n" * 3000 + "TOKEN_LIMIT=4096"
    getattr(job, f"{stream}_buffer").append(text)
    monkeypatch.setattr(job_commands, "get_background_job", lambda _: job)
    result = list(job_commands.execute_output_command("1"))[0].content
    assert job.log_path is not None
    for output in (result, job.log_path.read_text()):
        if draining:
            assert "TOKEN_LIMIT=4096" not in output
        else:
            assert "TOKEN_LIMIT=4096" in output


def test_final_log_preserves_source_but_redacts_credentials(tmp_path):
    from unittest.mock import Mock

    from gptme.tools.shell_background import BackgroundJob, _write_job_log

    job = BackgroundJob(
        id=1, command="synthetic", process=Mock(), start_time=0, log_dir=tmp_path
    )
    path = _write_job_log(
        job, "TOKEN_LIMIT=4096", f"GITHUB_TOKEN={GH_TOKEN}", final=True
    )
    assert path is not None
    saved = path.read_text()
    assert "TOKEN_LIMIT=4096" in saved
    assert GH_TOKEN not in saved
    assert "GITHUB_TOKEN=[REDACTED]" in saved


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("secret", [False, True])
def test_completion_notification_sees_finished_capture(monkeypatch, stream, secret):
    """Completion can be consumed before the notifying reader thread exits."""
    import subprocess
    import sys

    import gptme.tools.shell_background as background

    text = f"GITHUB_TOKEN={GH_TOKEN}" if secret else "TOKEN_LIMIT=4096"
    process = subprocess.Popen(
        [sys.executable, "-c", f"import sys; sys.{stream}.write({text!r})"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    job = background.BackgroundJob(
        id=1, command="synthetic-output", process=process, start_time=0
    )
    notifications = []

    def consume_completion(completed):
        # Run synchronously inside the reader to make the scheduling race exact.
        notifications.append(
            (completed.is_output_complete(), background._completion_message(completed))
        )

    monkeypatch.setattr(background, "_notify_completion", consume_completion)
    try:
        job.start_reader()
        assert job._reader_thread is not None
        job._reader_thread.join(timeout=10)
        assert not job._reader_thread.is_alive()
        assert len(notifications) == 1
        complete, message = notifications[0]
        assert complete
        if secret:
            assert GH_TOKEN not in message.content
            assert "GITHUB_TOKEN=[REDACTED]" in message.content
        else:
            assert text in message.content
    finally:
        process.wait(timeout=10)
        assert process.stdout is not None and process.stderr is not None
        process.stdout.close()
        process.stderr.close()


# --- Exact live environment values -------------------------------------------
#
# Shapes the name and vendor-prefix passes cannot see: no secret-like name
# nearby and no vendor prefix. The one verbatim leak in a seven-day trajectory
# census was exactly this — an unprefixed 64-character R2 secret printed under
# a non-secret key. Only the process's own environment can identify it.
LIVE_HEX = "9f" * 32
LIVE_ALPHA = "qwertzuiopasdfghjklyxcvbnm" + "mnbvcxylkjhgfdsapoiuztrewq"


@pytest.mark.parametrize("value", [LIVE_HEX, LIVE_ALPHA])
@pytest.mark.parametrize(
    "template",
    [
        "{{'bucket': 'assets', 'r2': '{}'}}\n",
        '{{"storage": {{"key": "{}"}}}}\n',
        "    client = Client('{}')\n",
        "E       AssertionError: assert '{}' == 'expected'\n",
        "{}\n",
    ],
)
def test_live_secret_env_value_is_redacted_in_any_shape(monkeypatch, template, value):
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_SECRET", value)
    out, n = redact_secret_values_from_output(template.format(value))
    assert n == 1
    assert value not in out
    assert out == template.format("[REDACTED]")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        # URL-valued: 709 of 712 naive name-rule matches in the census were one.
        ("EXAMPLE_API_KEY_URL", "https://api.example.com/v1/tokens/issue"),
        ("CLAIM_TOKEN", "cascade:task:redact-live-env-literals-1234"),
        ("GH_TOKEN_FILE", "/home/bob/.config/gh/token-store"),
        ("SHORT_SECRET", "abc123def45"),
        ("TOKEN_COUNT_LIMIT", "12345678901234567890"),
        ("PASSWORD_PROMPT", "Enter the password for this account"),
        ("PLAIN_SETTING", "zxcvbnmasdfghjklqwertyuiop"),
    ],
)
def test_non_credential_env_values_are_kept(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    line = f"config loaded: {value}\n"
    assert redact_secret_values_from_output(line) == (line, 0)


def test_live_value_next_to_embedded_credential_counts_once(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_SECRET", LIVE_ALPHA)
    line = f"{{'GITHUB_TOKEN': '{GH_TOKEN}', 'r2': '{LIVE_ALPHA}'}}\n"
    out, n = redact_secret_values_from_output(line)
    assert n == 1
    assert GH_TOKEN not in out and LIVE_ALPHA not in out
    assert out == "{'GITHUB_TOKEN': '[REDACTED]', 'r2': '[REDACTED]'}\n"


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
@pytest.mark.parametrize("template", ["{}", "seen: {}", "{{'value': '{}'}}"])
def test_live_value_is_redacted_before_partial_vendor_match(
    monkeypatch, template, ending
):
    value = "ya" + "29." + "abcdefghijklmnopqrstuvwx.extra-sensitive-tail"
    monkeypatch.setenv("SERVICE_TOKEN", value)
    out, n = redact_secret_values_from_output(template.format(value) + ending)
    assert (out, n) == (template.format("[REDACTED]") + ending, 1)


@pytest.mark.parametrize(
    "template", ["Authorization: Bearer {}", "{{'API_KEY': '{}'}}", "API_KEY={}"]
)
def test_live_prefix_does_not_hide_longer_shaped_secret(monkeypatch, template):
    monkeypatch.setenv("SHORT_API_KEY", GH_TOKEN[:16])
    assert redact_secret_values_from_output(template.format(GH_TOKEN)) == (
        template.format("[REDACTED]"),
        1,
    )


@pytest.mark.parametrize("separator", ["=", ": "])
def test_live_secret_in_assignment_name_is_redacted(monkeypatch, separator):
    monkeypatch.setenv("SERVICE_TOKEN", LIVE_ALPHA)
    text = f"TOKEN_{LIVE_ALPHA}{separator}{GH_TOKEN}\n"
    assert redact_secret_values_from_output(text) == (
        f"TOKEN_[REDACTED]{separator}[REDACTED]\n",
        1,
    )


def test_live_values_are_applied_longest_first(monkeypatch):
    """A value that is a prefix of another must not survive as a remainder."""
    monkeypatch.setenv("SHORT_API_KEY", LIVE_ALPHA[:16])
    monkeypatch.setenv("LONG_API_KEY", LIVE_ALPHA)
    out, n = redact_secret_values_from_output(f"seen: {LIVE_ALPHA}\n")
    assert (out, n) == ("seen: [REDACTED]\n", 1)
    assert LIVE_ALPHA[16:] not in out


def test_live_secret_literals_selection_rules():
    from gptme.util.redact import _live_secret_literals

    env = {
        "HOME": "/home/bob",
        "GITHUB_TOKEN": GH_TOKEN,
        "DB_PASSWORD": LIVE_ALPHA[:16],
        "DB_PASSWORD_DUPLICATE": LIVE_ALPHA[:16],
        "API_KEY_ENDPOINT": "https://example.com/key",
        "RELEASE_NOTES_TOKEN": "   ",
    }
    assert _live_secret_literals(env) == [GH_TOKEN, LIVE_ALPHA[:16]]
    assert _live_secret_literals({}) == []


def test_dense_overlapping_live_matches_use_bounded_memory():
    """A repetitive live value must not allocate one span tuple per character."""
    import subprocess
    import sys
    import textwrap

    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""\
                import os
                import tracemalloc
                from gptme.util.redact import redact_secret_values_from_output

                os.environ.clear()
                os.environ["SERVICE_TOKEN"] = "x" * 16
                text = "seen: " + "x" * (256 * 1024) + " done\\n"
                tracemalloc.start()
                result = redact_secret_values_from_output(text)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                assert result == ("seen: [REDACTED] done\\n", 1), result
                assert peak < 4 * 1024 * 1024, peak
                """),
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    ("text", "literals", "expected"),
    [
        ("abcde", ["abc", "cde"], "[REDACTED]"),
        ("abcabc", ["abc"], "[REDACTED][REDACTED]"),
        ("abc!cde", ["cde", "abc"], "[REDACTED]![REDACTED]"),
        ("abcde", ["abcde", "bcd"], "[REDACTED]"),
        ("ordinary output", ["missing"], "ordinary output"),
    ],
)
def test_streamed_live_spans_preserve_union(text, literals, expected):
    from gptme.util.redact import _redact_live_literals

    assert _redact_live_literals(text, literals) == (expected, text != expected)


def test_live_secret_crossing_assignment_separator_is_redacted(monkeypatch):
    value = "Zq8x7WmK2pL9vR4t="
    monkeypatch.setenv("SERVICE_TOKEN", value)
    text = f"TOKEN_{value}={OPAQUE}\n"
    assert redact_secret_values_from_output(text) == (
        "TOKEN_[REDACTED][REDACTED]\n",
        1,
    )


@pytest.mark.parametrize("suffix", ["tail", "tail/more"])
def test_live_secret_spanning_assignment_value_is_redacted(monkeypatch, suffix):
    value = "Zq8x7WmK2pL9vR4t=" + suffix
    monkeypatch.setenv("SERVICE_TOKEN", value)
    text = f"TOKEN_{value}={OPAQUE}\n"
    assert redact_secret_values_from_output(text) == ("TOKEN_[REDACTED]\n", 1)


@pytest.mark.parametrize(
    "value", ["hunter2", "Tr0ub4dor&3", "1234", "a password with spaces"]
)
@pytest.mark.parametrize(
    "template", ["DATABASE_PASSWORD={}\n", "export DATABASE_PASSWORD='{}'\n"]
)
def test_known_password_assignment_is_redacted(
    monkeypatch: pytest.MonkeyPatch, value: str, template: str
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", value)
    out, changed = redact_secret_values_from_output(template.format(value))
    assert changed == 1
    assert value not in out
    assert "DATABASE_PASSWORD=[REDACTED]" in out


def test_known_password_does_not_redact_a_different_source_expression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "hunter2")
    line = 'DATABASE_PASSWORD = os.environ["DATABASE_PASSWORD"]\n'
    assert redact_secret_values_from_output(line) == (line, 0)


def test_known_short_password_does_not_redact_unrelated_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "pass")
    line = "tests pass; password validation passed\n"
    assert redact_secret_values_from_output(line) == (line, 0)


def test_known_password_containing_hash_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "abc #123")
    out, changed = redact_secret_values_from_output(
        "export DATABASE_PASSWORD='abc #123'\n"
    )
    assert changed == 1
    assert "abc #123" not in out
    assert "DATABASE_PASSWORD=[REDACTED]" in out


def test_known_password_ending_in_quote_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", 'hunter2"')
    out, changed = redact_secret_values_from_output('DATABASE_PASSWORD=hunter2"\n')
    assert changed == 1
    assert 'hunter2"' not in out
    assert "DATABASE_PASSWORD=[REDACTED]" in out


def test_known_password_quoted_with_trailing_comment_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "hunter2")
    out, changed = redact_secret_values_from_output(
        "export DATABASE_PASSWORD='hunter2' # local\n"
    )
    assert changed == 1
    assert "hunter2" not in out
    assert "DATABASE_PASSWORD=[REDACTED]" in out


def test_shell_tool_redacts_known_short_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_PASSWORD", "hunter2")
    result = _run(monkeypatch, 'printf "DATABASE_PASSWORD=%s\\n" "$DATABASE_PASSWORD"')
    assert "hunter2" not in result
    assert "DATABASE_PASSWORD=[REDACTED]" in result
