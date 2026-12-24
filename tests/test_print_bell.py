"""``print_bell`` runs before every prompt, so it must stay quiet by default."""

import logging

import pytest

from gptme.util import sound


@pytest.fixture
def no_audio(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """A machine without audio. Returns a list that records each availability check."""
    checks: list[bool] = []

    def is_audio_available() -> bool:
        checks.append(True)
        return False

    monkeypatch.setattr(sound, "is_audio_available", is_audio_available)
    return checks


def test_bell_without_ding_does_not_look_for_audio(no_audio, monkeypatch, caplog):
    monkeypatch.delenv("GPTME_DING", raising=False)

    with caplog.at_level(logging.INFO, logger=sound.log.name):
        sound.print_bell()

    assert no_audio == []
    assert caplog.records == []


def test_bell_with_ding_and_no_audio_is_quiet(no_audio, monkeypatch, caplog):
    monkeypatch.setenv("GPTME_DING", "1")

    with caplog.at_level(logging.INFO, logger=sound.log.name):
        sound.print_bell()

    assert no_audio == [True]
    assert caplog.records == []
