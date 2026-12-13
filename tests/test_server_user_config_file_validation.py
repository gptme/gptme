"""A user config-file write the strict loader rejects must not stay on disk."""

import pytest

pytest.importorskip("flask")


def test_patch_rejected_value_is_not_written(client, isolate_user_config):
    isolate_user_config.write_text("")
    r = client.patch("/api/v2/user/config-file", json={"key": "env", "value": "x"})
    assert r.status_code == 400, r.get_data(as_text=True)[:200]
    assert isolate_user_config.read_text() == ""
    assert client.get("/api/v2/user/settings").status_code == 200


def test_put_rejected_content_is_400_and_not_written(client, isolate_user_config):
    isolate_user_config.write_text("")
    r = client.put("/api/v2/user/config-file", json={"content": "env = 5\n"})
    assert r.status_code == 400, r.get_data(as_text=True)[:200]
    assert isolate_user_config.read_text() == ""
    assert client.get("/api/v2/user/settings").status_code == 200


def test_patch_without_reload_still_rejects_invalid_value(client, isolate_user_config):
    isolate_user_config.write_text("")
    r = client.patch(
        "/api/v2/user/config-file",
        json={"key": "env", "value": "x", "reload": False},
    )
    assert r.status_code == 400
    assert isolate_user_config.read_text() == ""


def test_valid_patch_and_put_still_persist(client, isolate_user_config):
    isolate_user_config.write_text("")
    r = client.patch(
        "/api/v2/user/config-file", json={"key": "env.FOO", "value": "bar"}
    )
    assert r.status_code == 200, r.get_data(as_text=True)[:200]
    assert 'FOO = "bar"' in isolate_user_config.read_text()
    r = client.put("/api/v2/user/config-file", json={"content": '[env]\nBAZ = "1"\n'})
    assert r.status_code == 200, r.get_data(as_text=True)[:200]
    assert 'BAZ = "1"' in isolate_user_config.read_text()


def test_patch_rejected_value_restores_non_utf8_original_bytes(
    client, isolate_user_config
):
    original = b"# caf\xe9\n"
    isolate_user_config.write_bytes(original)
    r = client.patch("/api/v2/user/config-file", json={"key": "env", "value": "x"})
    assert r.status_code == 400, r.get_data(as_text=True)[:200]
    assert isolate_user_config.read_bytes() == original
