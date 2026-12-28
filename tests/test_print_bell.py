"""The bell before each prompt mentions the ding sound only if it was asked for."""

import logging
from unittest.mock import Mock

import pytest

from gptme.util import sound


@pytest.mark.parametrize(
    ("ding", "audio", "played", "told"),
    [
        (False, False, 0, False),
        (False, True, 0, False),
        (True, True, 1, False),
        (True, False, 0, True),
    ],
)
def test_print_bell(monkeypatch, caplog, capsys, ding, audio, played, told):
    config = Mock()
    config.get_env_bool.return_value = ding
    play = Mock()
    monkeypatch.setattr(sound, "get_config", lambda: config)
    monkeypatch.setattr(sound, "is_audio_available", lambda: audio)
    monkeypatch.setattr(sound, "play_ding", play)

    with caplog.at_level(logging.INFO, logger=sound.log.name):
        sound.print_bell()

    assert capsys.readouterr().out == "\a"
    assert play.call_count == played
    assert ("Audio not available" in caplog.text) is told
