"""The raw config editor redacts every common secret shape, and saving restores it.

GET /api/v2/user/config-file shows secret values as ``***``. A secret is a key
containing a credential keyword anywhere (``AWS_SECRET_ACCESS_KEY``,
``Authorization``), in any TOML string form.
"""

import pytest

pytest.importorskip("flask")

CASES = {
    "mcp authorization header": (
        '[[mcp.servers]]\nname = "s"\nurl = "https://example.invalid"\n'
        'headers = { Authorization = "Bearer VAL-1" }\n'
    ),
    "keyword mid-key": '[env]\nAWS_SECRET_ACCESS_KEY = "VAL-2"\n',
    "dashed key": '[env]\nx-api-key = "VAL-3"\n',
    "triple-quoted basic string": '[env]\nOPENAI_API_KEY = """VAL-4"""\n',
    "triple-quoted literal string": "[env]\nOPENAI_API_KEY = '''VAL-5'''\n",
    "escaped quote in value": '[env]\nOPENAI_API_KEY = "a\\"VAL-6"\n',
    "multi-line basic string": (
        '[env]\nAPP_SECRET = """\nVAL-7\nVAL-8 \\"quoted\\"\n"""\nMODEL = "m"\n'
    ),
    "multi-line literal string": (
        "[env]\nAPP_SECRET = '''\nVAL-9 = \"x\"\n# VAL-10\n'''\nMODEL = \"m\"\n"
    ),
    "quoted key with a dot": '[env]\n"x.auth.key" = "VAL-11"\n',
}


@pytest.mark.parametrize("original", CASES.values(), ids=CASES.keys())
def test_secret_is_redacted_and_restored(original):
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    redacted = _redact_secrets(original)
    assert "VAL-" not in redacted
    assert "***" in redacted
    assert _restore_redacted_secrets(redacted, original) == original


@pytest.mark.parametrize("original", CASES.values(), ids=CASES.keys())
def test_config_file_endpoint_hides_and_keeps_secret(
    client, isolate_user_config, original
):
    isolate_user_config.write_text(original)
    content = client.get("/api/v2/user/config-file").get_json()["content"]
    assert "VAL-" not in content
    r = client.put("/api/v2/user/config-file", json={"content": content})
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    assert isolate_user_config.read_text() == original


def test_empty_secret_value_is_still_a_plain_string():
    from gptme.server.api_v2 import _redact_secrets

    assert _redact_secrets('API_KEY = ""\n') == 'API_KEY = "***"\n'


def test_non_secret_keys_are_untouched():
    from gptme.server.api_v2 import _redact_secrets

    content = '[env]\nMODEL = "anthropic/claude"\nmodel = """x"""\n'
    assert _redact_secrets(content) == content


def test_multiline_text_that_is_not_secret_is_untouched():
    """A quoted example inside a prompt must not be mistaken for a setting."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    content = (
        '[prompt]\nabout_user = """\nline one\nline two\n"""\n'
        "# don't panic\n[env]\nMODEL = 'x'\n"
    )
    assert _redact_secrets(content) == content
    assert _restore_redacted_secrets(content, content) == content


def test_private_use_characters_are_untouched():
    """Icon fonts use them, for example in a status line."""
    from gptme.server.api_v2 import _redact_secrets, _restore_redacted_secrets

    content = 'icon = "\ue000 \ue001"\n[env]\nAPP_SECRET = """\nVAL-12\n"""\n'
    redacted = _redact_secrets(content)
    assert redacted == 'icon = "\ue000 \ue001"\n[env]\nAPP_SECRET = """***"""\n'
    assert _restore_redacted_secrets(redacted, content) == content
