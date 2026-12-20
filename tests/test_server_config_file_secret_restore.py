"""Saving the raw config editor must put each redacted secret back where it was.

GET /api/v2/user/config-file shows secrets as ``***``; PUT swaps them back for
the on-disk values. That swap must not drop a secret, or hand one entry's
secret to another.
"""

import pytest
import tomllib

pytest.importorskip("flask")


def _save_as_shown(client, edit=lambda text: text):
    content = client.get("/api/v2/user/config-file").get_json()["content"]
    assert "***" in content
    r = client.put("/api/v2/user/config-file", json={"content": edit(content)})
    assert r.status_code == 200, r.get_data(as_text=True)[:300]


def test_two_secrets_in_one_inline_table_are_both_kept(client, isolate_user_config):
    isolate_user_config.write_text(
        '[[mcp.servers]]\nname = "s"\ncommand = "srv"\n'
        'env = { GITHUB_TOKEN = "ghp-a", SLACK_TOKEN = "xoxb-b" }\n'
    )
    _save_as_shown(client)
    env = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"][0]["env"]
    assert env == {"GITHUB_TOKEN": "ghp-a", "SLACK_TOKEN": "xoxb-b"}


def test_inline_servers_keep_their_own_secret(client, isolate_user_config):
    original = (
        "[mcp]\nservers = [\n"
        '  { name = "a", command = "a", env = { GITHUB_TOKEN = "ghp-A" } },\n'
        '  { name = "b", command = "b", env = { GITHUB_TOKEN = "ghp-B" } },\n]\n'
    )
    isolate_user_config.write_text(original)
    _save_as_shown(client)
    assert isolate_user_config.read_text() == original


def test_deleting_a_provider_does_not_move_its_key_to_the_next(
    client, isolate_user_config
):
    isolate_user_config.write_text(
        '[[providers]]\nname = "local"\nbase_url = "http://localhost:1/v1"\n'
        'api_key = "sk-local"\n\n'
        '[[providers]]\nname = "vllm"\nbase_url = "http://localhost:2/v1"\n'
        'api_key = "sk-vllm"\n'
    )
    # the user deletes the first block in the editor and saves
    _save_as_shown(
        client, lambda text: text[text.index('[[providers]]\nname = "vllm"') :]
    )
    providers = tomllib.loads(isolate_user_config.read_text())["providers"]
    assert providers == [
        {"name": "vllm", "base_url": "http://localhost:2/v1", "api_key": "sk-vllm"}
    ]


def test_renamed_entry_secret_is_rejected_not_written(client, isolate_user_config):
    original = (
        '[[providers]]\nname = "local"\nbase_url = "http://localhost:1/v1"\n'
        'api_key = "sk-local"\n'
    )
    isolate_user_config.write_text(original)
    content = client.get("/api/v2/user/config-file").get_json()["content"]
    r = client.put(
        "/api/v2/user/config-file",
        json={"content": content.replace('"local"', '"renamed"')},
    )
    assert r.status_code == 400
    assert "api_key is redacted" in r.get_json()["error"]
    assert isolate_user_config.read_text() == original


def test_inline_entries_on_one_line_keep_their_own_secret(client, isolate_user_config):
    isolate_user_config.write_text(
        "[mcp]\nservers = ["
        '{ name = "a", command = "a", env = { TOKEN = "A" } }, '
        '{ name = "b", command = "b", env = { TOKEN = "B" } }, '
        '{ name = "c", command = "c", env = { TOKEN = "C" } }]\n'
    )

    def swap_b_c(text):
        b = '{ name = "b", command = "b", env = { TOKEN = "***" } }'
        c = '{ name = "c", command = "c", env = { TOKEN = "***" } }'
        return text.replace(b, "@B@").replace(c, b).replace("@B@", c)

    _save_as_shown(client, swap_b_c)
    servers = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"]
    assert {s["name"]: s["env"]["TOKEN"] for s in servers} == {
        "a": "A",
        "b": "B",
        "c": "C",
    }
    assert [s["name"] for s in servers] == ["a", "c", "b"]


def test_commented_out_secret_does_not_shift_the_live_one(client, isolate_user_config):
    isolate_user_config.write_text(
        '[[providers]]\nname = "x"\n# api_key = "sk-old"\napi_key = "sk-new"\n'
    )
    _save_as_shown(client, lambda text: text.replace('# api_key = "***"\n', ""))
    assert (
        isolate_user_config.read_text()
        == '[[providers]]\nname = "x"\napi_key = "sk-new"\n'
    )


def test_inline_entry_named_after_its_secret(client, isolate_user_config):
    """Inline-table keys have no order: `name` may come after `env`."""
    isolate_user_config.write_text(
        "[mcp]\nservers = [\n"
        '  { command = "a", env = { TOKEN = "A" }, name = "a" },\n'
        '  { command = "b", env = { TOKEN = "B" }, name = "b" },\n]\n'
    )
    # delete the first entry
    _save_as_shown(client, lambda text: text.replace(text.splitlines()[2] + "\n", ""))
    servers = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"]
    assert servers == [{"command": "b", "env": {"TOKEN": "B"}, "name": "b"}]


def test_moving_an_inline_name_key_keeps_the_secret(client, isolate_user_config):
    isolate_user_config.write_text(
        '[mcp]\nservers = [{ name = "s", command = "srv", env = { TOKEN = "A" } }]\n'
    )
    _save_as_shown(
        client,
        lambda text: text.replace(
            '{ name = "s", command = "srv", env = { TOKEN = "***" } }',
            '{ command = "srv", env = { TOKEN = "***" }, name = "s" }',
        ),
    )
    servers = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"]
    assert servers == [{"command": "srv", "env": {"TOKEN": "A"}, "name": "s"}]


@pytest.mark.parametrize("remove_comment", [True, False])
@pytest.mark.parametrize(
    "url", ['"http://h/v1"', '"http://h/v1#fragment"', "'http://h/v1#fragment'"]
)
def test_trailing_comment_does_not_shift_the_live_secret(
    client, isolate_user_config, remove_comment, url
):
    prefix = '[[providers]]\nname = "x"\n'
    base = "base_url = " + url
    comment = '  # old: api_key = "sk-old"'
    original = (
        prefix + base + (comment if remove_comment else "") + '\napi_key = "sk-new"\n'
    )
    isolate_user_config.write_text(original)

    def edit(text):
        if remove_comment:
            return text.replace('  # old: api_key = "***"', "")
        return text.replace(base, base + '  # old: api_key = "***"')

    _save_as_shown(client, edit)
    assert (
        tomllib.loads(isolate_user_config.read_text())["providers"][0]["api_key"]
        == "sk-new"
    )


@pytest.mark.parametrize("secret", [r'"x\\"', "'x\\'", r'"x\\\\"'])
def test_inline_secret_ending_in_backslash_roundtrips(
    client, isolate_user_config, secret
):
    original = (
        '[mcp]\nservers = [{ name = "a", command = "a", env = { TOKEN = '
        + secret
        + ' } }, { name = "b", command = "b", env = { TOKEN = "y" } }]\n'
    )
    tomllib.loads(original)  # Check the literal input is valid TOML.
    isolate_user_config.write_text(original)
    _save_as_shown(client)
    assert isolate_user_config.read_text() == original


def test_open_brace_in_multiline_string_before_a_comment_does_not_crash(
    client, isolate_user_config
):
    # `{` opened before an unquoted `#` and never closed, then `name = "..."`
    # text after the `#`: valid TOML (it is inside a multi-line string).
    original = (
        '[[providers]]\nname = "local"\nbase_url = "http://localhost:1/v1"\n'
        'notes = """\nExample: cfg = {  # set name = "foo"\n"""\n'
        'api_key = "sk-local"\n'
    )
    isolate_user_config.write_text(original)
    _save_as_shown(client)
    assert isolate_user_config.read_text() == original


@pytest.mark.parametrize(
    ("original", "swap"),
    [
        # unnamed sibling inline tables, same secret key
        (
            (
                '[[mcp.servers]]\nname = "s"\ncommand = "srv"\n'
                'env = { API_TOKEN = "env-secret" }\n'
                'headers = { API_TOKEN = "hdr-secret" }\n'
            ),
            ("env = ", "headers = "),
        ),
        # dotted keys, same secret key
        (
            (
                '[[mcp.servers]]\nname = "s"\ncommand = "srv"\n'
                'env.X_TOKEN = "env-secret"\n'
                'headers.X_TOKEN = "hdr-secret"\n'
            ),
            ("env.", "headers."),
        ),
    ],
)
def test_reordering_unnamed_sibling_secrets_keeps_each_destination(
    client, isolate_user_config, original, swap
):
    isolate_user_config.write_text(original)

    def reorder(text):
        *head, a, b = text.splitlines(keepends=True)
        assert a.startswith(swap[0]) and b.startswith(swap[1])
        return "".join([*head, b, a])

    _save_as_shown(client, reorder)
    servers = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"][0]
    assert servers["env"] == dict.fromkeys(servers["env"], "env-secret")
    assert servers["headers"] == dict.fromkeys(servers["headers"], "hdr-secret")


def test_name_text_inside_a_string_value_is_not_the_entry_name(
    client, isolate_user_config
):
    original = (
        "[mcp]\nservers = [\n"
        '  { desc = "name = \'x\'", name = "a", token = "A" },\n'
        '  { desc = "name = \'x\'", name = "b", token = "B" },\n]\n'
    )
    isolate_user_config.write_text(original)

    def swap(text):
        lines = text.split("\n")
        lines[2], lines[3] = lines[3], lines[2]
        return "\n".join(lines)

    _save_as_shown(client, swap)
    servers = {
        s["name"]: s["token"]
        for s in tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"]
    }
    assert servers == {"a": "A", "b": "B"}


def test_dotted_and_plain_owner_keys_with_one_last_segment_stay_apart(
    client, isolate_user_config
):
    isolate_user_config.write_text(
        '[[mcp.servers]]\nname = "s"\ncommand = "srv"\n'
        'env.foo = { API_TOKEN = "dotted-secret" }\n'
        'foo = { API_TOKEN = "plain-secret" }\n'
    )

    def reorder(text):
        *head, a, b = text.splitlines(keepends=True)
        return "".join([*head, b, a])

    _save_as_shown(client, reorder)
    server = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"][0]
    assert server["env"]["foo"] == {"API_TOKEN": "dotted-secret"}
    assert server["foo"] == {"API_TOKEN": "plain-secret"}


ENTRY_ENV_AND_HEADERS = (
    '[mcp]\nservers = [{ name = "a", url = "http://h/mcp", '
    'env = { API_TOKEN = "E" }, headers = { API_TOKEN = "H" } }]\n'
)


def test_named_entry_keeps_env_and_headers_secret_apart(client, isolate_user_config):
    """`env` goes to a local process, `headers` to the remote `url`."""
    isolate_user_config.write_text(ENTRY_ENV_AND_HEADERS)
    _save_as_shown(
        client,
        lambda text: text.replace(
            'env = { API_TOKEN = "***" }, headers = { API_TOKEN = "***" }',
            'headers = { API_TOKEN = "***" }, env = { API_TOKEN = "***" }',
        ),
    )
    server = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"][0]
    assert server["env"] == {"API_TOKEN": "E"}
    assert server["headers"] == {"API_TOKEN": "H"}


def test_deleting_env_secret_does_not_hand_it_to_headers(client, isolate_user_config):
    isolate_user_config.write_text(ENTRY_ENV_AND_HEADERS)
    _save_as_shown(
        client,
        lambda text: text.replace('env = { API_TOKEN = "***" }, ', ""),
    )
    server = tomllib.loads(isolate_user_config.read_text())["mcp"]["servers"][0]
    assert "env" not in server
    assert server["headers"] == {"API_TOKEN": "H"}


@pytest.mark.parametrize(
    ("original", "edit", "expected"),
    [
        # the caller's shape: `# key = "***"` in place of the live line
        (
            '[[providers]]\nname = "x"\napi_key = "sk-new"\n',
            lambda t: t.replace('api_key = "***"', '# api_key = "***"'),
            '[[providers]]\nname = "x"\n# api_key = "sk-new"\n',
        ),
        # two entries: only the commented one is restored into its comment
        (
            '[[providers]]\nname = "a"\napi_key = "sk-a"\n'
            '[[providers]]\nname = "b"\napi_key = "sk-b"\n',
            lambda t: t.replace('name = "b"\napi_key', 'name = "b"\n# api_key'),
            '[[providers]]\nname = "a"\napi_key = "sk-a"\n'
            '[[providers]]\nname = "b"\n# api_key = "sk-b"\n',
        ),
    ],
)
def test_commenting_out_a_live_secret_keeps_its_value(
    client, isolate_user_config, original, edit, expected
):
    isolate_user_config.write_text(original)
    _save_as_shown(client, edit)
    assert isolate_user_config.read_text() == expected
