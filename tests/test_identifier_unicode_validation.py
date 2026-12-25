"""Reject unencodable identifiers without turning invalid input into a 500."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gptme.util.conversation_ids import conversation_id_error, is_valid_conversation_id

if TYPE_CHECKING:
    from flask.testing import FlaskClient


@pytest.mark.parametrize("name", ["bad\ud800name", "bad\udc80name"])
def test_surrogate_conversation_name(name: str) -> None:
    assert conversation_id_error(name) is not None
    assert not is_valid_conversation_id(name)


@pytest.mark.parametrize("name", ["bad\ud800name", "bad\udc80name"])
def test_surrogate_conversation_lookup(name: str) -> None:
    from gptme.util.conversation_ids import conversation_id_lookup_error

    assert conversation_id_lookup_error(name) == "conversation id must be valid UTF-8."


@pytest.mark.parametrize("name", ["bad\ud800name", "bad\udc80name"])
def test_surrogate_branch_request(client: FlaskClient, name: str) -> None:
    # JSON permits escaped lone surrogates; validation must handle them before
    # computing the encoded filename length or accessing a conversation.
    response = client.post(
        "/api/v2/conversations/test-conv",
        json={"role": "user", "content": "hello", "branch": name},
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid branch name"}


def test_valid_unicode_identifiers() -> None:
    flask = pytest.importorskip("flask")
    from gptme.server.api_v2_common import _validate_branch

    assert conversation_id_error("对话-😀") is None
    assert conversation_id_error("😀" * 63) is None
    assert conversation_id_error("😀" * 64) == "conversation name too long."
    with flask.Flask(__name__).app_context():
        assert _validate_branch("分支-😀") is None
        assert _validate_branch("😀" * 62) is None
        result = _validate_branch("😀" * 63)
        assert result is not None
        response, status = result
        assert status == 400
        assert response.get_json() == {"error": "branch name too long"}


def test_non_breaking_space_is_a_legal_name_and_lookup() -> None:
    """A TUI-created chat with a non-breaking space must stay readable.

    ``str.isprintable()`` is False for U+00A0, but it is a legal filename
    character, so both naming and lookup validation must accept it.
    """
    from gptme.util.conversation_ids import conversation_id_lookup_error

    name = "draft\u00a0notes"
    assert conversation_id_error(name) is None
    assert conversation_id_lookup_error(name) is None


@pytest.mark.parametrize("name", ["bad\x00name", "zero\u200bwidth"])
def test_control_and_invisible_format_characters_still_rejected(name: str) -> None:
    """Only space separators were relaxing the rule, not control/format chars."""
    from gptme.util.conversation_ids import conversation_id_lookup_error

    assert conversation_id_error(name) is not None
    assert conversation_id_lookup_error(name) is not None


@pytest.mark.parametrize("name", ["\U0001f469\u200d\U0001f4bb", "mi\u200cxed"])
def test_joiners_are_legal_in_lookup(name: str) -> None:
    """A TUI-created chat named with a joined emoji must stay readable."""
    from gptme.util.conversation_ids import conversation_id_lookup_error

    assert conversation_id_lookup_error(name) is None
    # Other invisible format characters are still refused alongside a joiner.
    assert conversation_id_lookup_error(name + "\u200b") is not None
    assert conversation_id_lookup_error(name + "\u202e") is not None


def test_lookup_rejects_names_longer_than_a_filename() -> None:
    from gptme.util.conversation_ids import conversation_id_lookup_error

    assert conversation_id_lookup_error("a" * 255) is None
    assert conversation_id_lookup_error("a" * 256) == "conversation id too long."
