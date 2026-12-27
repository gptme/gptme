"""The text-encoding hook flags read_text/write_text calls that leave it out."""

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_text_encoding",
    Path(__file__).resolve().parent.parent / "scripts" / "check_text_encoding.py",
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
missing_encoding = _MOD.missing_encoding


@pytest.mark.parametrize(
    "call",
    [
        "p.read_text()",
        "p.write_text(s)",
        "p.write_text(data=s)",
        "p.write_text(data=s, errors='replace')",
        "self.p.open('a')",
        "p.open(mode='w+')",
        "self.p.open()",
        "p.open(newline='')",
    ],
)
def test_flags_calls_without_encoding(call: str):
    assert missing_encoding(call) != []


@pytest.mark.parametrize(
    "call",
    [
        "p.read_text(encoding='utf-8')",
        "p.read_text('utf-8')",
        "p.write_text(s, encoding='utf-8')",
        "p.write_text(s, 'utf-8')",
        "p.write_text(data=s, encoding='utf-8')",
        "p.read_text(**kw)",
        "p.open('a', encoding='utf-8')",
        "p.open('r', -1, 'utf-8')",
        "p.open('rb')",
        "zf.open(name, mode='w')",
        "zf.open(name)",
        "webbrowser.open(url)",
        "p.open(mode)",
        "tarfile.open(fileobj=f)",
        "p.open(encoding='utf-8')",
    ],
)
def test_accepts_calls_with_encoding(call: str):
    assert missing_encoding(call) == []
