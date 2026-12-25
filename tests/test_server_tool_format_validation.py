"""chat.tool_format is validated at the config API boundary.

An invalid value used to be persisted, crash prompt generation with a 500, and
leave later PATCH requests (and a retried PUT) broken. Only markdown, xml, tool,
or null are valid.
"""

import uuid
from pathlib import Path

import pytest

from gptme.config import ChatConfig

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(15)]


def _new_conversation(client: FlaskClient) -> str:
    cid = f"tool-format-{uuid.uuid4().hex[:10]}"
    response = client.put(f"/api/v2/conversations/{cid}", json={})
    assert response.status_code == 200
    return cid


@pytest.mark.parametrize("value", ["bogus", 5, "", ["xml"], True])
def test_chat_config_from_dict_rejects_invalid_tool_format(value: object) -> None:
    with pytest.raises(ValueError, match=r"chat\.tool_format"):
        ChatConfig.from_dict({"chat": {"tool_format": value}})


@pytest.mark.parametrize("value", ["markdown", "xml", "tool", None])
def test_chat_config_from_dict_accepts_valid_tool_format(value: str | None) -> None:
    assert ChatConfig.from_dict({"chat": {"tool_format": value}}).tool_format == value


def test_from_logdir_ignores_invalid_saved_tool_format(tmp_path: Path) -> None:
    """A config written before validation existed stays readable.

    from_dict stays strict for API input, but resume/list must not fail on a
    bogus value already saved on disk; treat it as unset and inherit the
    model/default format instead.
    """
    (tmp_path / "config.toml").write_text(
        '[chat]\ntool_format = "bogus"\nmodel = "test-model"\n',
        encoding="utf-8",
    )

    loaded = ChatConfig.from_logdir(tmp_path, create_workspace=False)

    assert loaded.model == "test-model"
    assert loaded.tool_format is None


def test_patch_bogus_tool_format_is_rejected_not_persisted(
    client: FlaskClient,
) -> None:
    cid = _new_conversation(client)

    response = client.patch(
        f"/api/v2/conversations/{cid}/config",
        json={"chat": {"tool_format": "bogus"}},
    )
    assert response.status_code == 400

    saved = client.get(f"/api/v2/conversations/{cid}/config")
    assert saved.status_code == 200
    assert saved.get_json()["chat"].get("tool_format") is None

    # The rejected value must not poison the next unrelated PATCH.
    after = client.patch(
        f"/api/v2/conversations/{cid}/config",
        json={"chat": {"temperature": 0.2}},
    )
    assert after.status_code == 200
    assert after.get_json()["config"]["chat"]["temperature"] == 0.2


def test_put_invalid_tool_format_is_rejected_before_creating_logdir(
    client: FlaskClient,
) -> None:
    cid = f"tool-format-put-{uuid.uuid4().hex[:10]}"

    response = client.put(
        f"/api/v2/conversations/{cid}",
        json={"config": {"chat": {"tool_format": 5}}},
    )
    assert response.status_code == 400

    # A rejected creation must not leave an orphaned logdir; retrying the same
    # id has to succeed instead of returning 409 for a directory that was never
    # populated.
    retry = client.put(f"/api/v2/conversations/{cid}", json={})
    assert retry.status_code == 200
    assert client.get(f"/api/v2/conversations/{cid}/config").status_code == 200
