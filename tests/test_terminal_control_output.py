"""Tool output and messages are printed without terminal control sequences."""

import json
import re

import pytest

from gptme import llm
from gptme.message import Message, format_msgs, print_msg
from gptme.tools.chats import _format_message_with_context
from gptme.tools.shell import ShellSession, strip_ansi_codes
from gptme.util.ask_execute import print_preview
from gptme.util.terminal import LiveEchoFilter

CONTROLS = (
    "a\x1b]52;c;Zm9v\x07b\x1bcc\x1bMd\x9d52;c;Zm9v\x9ce\x1bPq\x1b\\f\x1b[2Ag\x1b[?25lh"
)
# Any C0/C1 control except whitespace.
RAW_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")
SAFE_CSI = re.compile(r"\x1b\[[0-9;:]*[mK]")


def test_stripped_shell_output_has_no_controls_but_keeps_carriage_returns():
    assert strip_ansi_codes(f"10%\r{CONTROLS}\n") == (
        "10%\ra]52;c;Zm9vbccMd52;c;Zm9vePq\\fgh\n"
    )


@pytest.mark.parametrize("oneline", [False, True])
@pytest.mark.parametrize("highlight", [False, True])
@pytest.mark.parametrize("role", ["system", "assistant", "user"])
@pytest.mark.parametrize("template", ["{}", "text\n```stdout\n{}\n```"])
def test_formatted_message_has_no_controls_from_content(
    template, role, highlight, oneline
):
    (out,) = format_msgs(
        [Message(role, template.format(CONTROLS))],
        highlight=highlight,
        oneline=oneline,
    )
    # Highlighting adds its own colour codes.
    assert not RAW_CONTROL.search(SAFE_CSI.sub("", out))
    assert "52;c;Zm9v" in out


@pytest.mark.parametrize(
    "params", [{"command": CONTROLS}, {"other": [{"k": CONTROLS}]}]
)
def test_printed_tool_call_has_no_controls_from_json_escapes(params, capsys):
    call = f"@shell(call-1): {json.dumps(params)}"
    assert not RAW_CONTROL.search(call)

    print_msg(Message("assistant", call))

    out = capsys.readouterr().out
    assert "52;c;Zm9v" in out
    assert not RAW_CONTROL.search(out)


def test_live_echo_keeps_colour_and_progress_lines():
    text = "\x1b[1;31mred\x1b[0m\n10%\r\x1b[K50%\r\x1b[2K100%\n"
    assert LiveEchoFilter().feed(text) == text


def test_live_echo_is_the_same_for_every_chunk_split():
    text = f"\x1b[31m{CONTROLS}\x1b[0m\x9b2Jend\n"
    whole = LiveEchoFilter().feed(text)
    assert not RAW_CONTROL.search(SAFE_CSI.sub("", whole))
    assert whole.startswith("\x1b[31ma]52;")

    for cut in range(len(text) + 1):
        echo = LiveEchoFilter()
        assert echo.feed(text[:cut]) + echo.feed(text[cut:]) == whole
    echo = LiveEchoFilter()
    assert "".join(map(echo.feed, text)) == whole


def test_live_echo_does_not_hold_back_an_endless_parameter_list():
    echo = LiveEchoFilter()
    out = "".join(echo.feed(chunk) for chunk in ["\x1b[", *["1" * 50] * 4])
    assert len(out) > 100
    assert "\x1b" not in out


@pytest.mark.parametrize("redirect", ["", " >&2"])
def test_shell_echoes_command_output_without_controls(redirect, tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text(f"\x1b[31m{CONTROLS}\x1b[0m\n", encoding="utf-8")
    shell = ShellSession()
    try:
        shell.run(f"cat {path}{redirect}")
    finally:
        shell.close()

    captured = capsys.readouterr()
    echoed = captured.err if redirect else captured.out
    assert "52;c;Zm9v" in echoed
    assert "\x1b[31m" in echoed
    assert not RAW_CONTROL.search(SAFE_CSI.sub("", echoed))


@pytest.mark.parametrize("char", ["\x00", "\x7f", "\x9b"])
@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_printed_tool_call_shows_the_real_command_beside_a_lookalike_key(
    char, ensure_ascii, capsys
):
    params = {"command": "echo first", f"com{char}mand": "echo second"}
    call = json.dumps(params, ensure_ascii=ensure_ascii)

    print_msg(Message("assistant", f"@shell(call-1): {call}"))

    out = capsys.readouterr().out
    assert "\necho first" in out
    assert "\necho second" not in out
    assert f'"com\\u{ord(char):04x}mand": "echo second"' in out
    assert not RAW_CONTROL.search(SAFE_CSI.sub("", out))


@pytest.mark.parametrize("args", ['{"command": nope}', '{"command": "x"'])
def test_printed_malformed_tool_call_has_no_controls(args, capsys):
    print_msg(Message("assistant", f"@shell(call-1): {args[:-1]}{CONTROLS}{args[-1]}"))

    assert not RAW_CONTROL.search(SAFE_CSI.sub("", capsys.readouterr().out))


def test_printed_tool_call_accepts_deeply_nested_arguments(capsys):
    nested = "[" * 600 + "]" * 600

    print_msg(Message("assistant", f'@foo(call-1): {{"command": "x", "o": {nested}}}'))

    assert "[" * 20 in capsys.readouterr().out


def test_approval_preview_shows_controls_and_copies_the_original(capsys, monkeypatch):
    """Hidden controls could make the preview show something else than what runs."""
    copied: list[str] = []
    monkeypatch.setattr("gptme.util.ask_execute.set_copytext", copied.append)
    code = f"echo ok\t1\r\nrm -r x\r{CONTROLS}"

    print_preview(code, "bash", copy=True)

    out = SAFE_CSI.sub("", capsys.readouterr().out)
    assert not RAW_CONTROL.search(out)
    assert "\r" not in out
    # Long lines wrap, so compare without white space.
    assert r"rm-rx\x0da\x1b]52;c;Zm9v\x07b" in re.sub(r"\s", "", out)
    assert copied == [code]


@pytest.mark.parametrize(
    "char", "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
def test_approval_preview_shows_characters_that_change_the_direction(char, capsys):
    """They show a command in another order than it runs. Hebrew stays readable."""
    print_preview(f"echo שלום {char}x", "bash")

    out = SAFE_CSI.sub("", capsys.readouterr().out)
    assert f"echo שלום \\u{ord(char):04x}x" in out
    assert char not in out


@pytest.mark.parametrize("split", [False, True])
def test_streamed_answer_has_no_controls(split, capsys, monkeypatch):
    call = f"@shell(call-1): {json.dumps({'command': CONTROLS})}"
    answer = f"<think>\n{CONTROLS}\n</think>\ntext {CONTROLS}\r\nnext\n{call}\n"
    chunks = list(answer) if split else [answer]

    def provider():
        yield from chunks
        return {"model": "echo/echo"}

    monkeypatch.setattr(
        llm,
        "_stream",
        lambda *args, **kwargs: llm._StreamWithMetadata(provider(), "echo/echo"),
    )

    message = llm._reply_stream([Message("user", "hi")], "echo/echo", None)

    out = SAFE_CSI.sub("", capsys.readouterr().out)
    assert not RAW_CONTROL.search(out)
    assert "text a]52;c;Zm9vb" in out
    # Only the display is cleaned.
    assert CONTROLS in message.content


def test_streamed_thinking_has_no_leftovers_of_a_sequence(capsys, monkeypatch):
    """The text arrives by character, a sequence is removed as a whole."""

    def provider():
        yield from ("<think>\n", "a \x1b[", "31mred\x1b[0m", " b\n", "</think>\nok")
        return {"model": "echo/echo"}

    monkeypatch.setattr(
        llm,
        "_stream",
        lambda *args, **kwargs: llm._StreamWithMetadata(provider(), "echo/echo"),
    )
    llm._reply_stream([Message("user", "hi")], "echo/echo", None)

    out = capsys.readouterr().out
    assert "a red b" in strip_ansi_codes(out)
    assert "31m" not in strip_ansi_codes(out)


def test_searched_and_read_conversations_have_no_controls(capsys):
    shown = _format_message_with_context(f"x\nneedle {CONTROLS}\ny", "needle")
    assert "needle" in shown
    assert not RAW_CONTROL.search(shown)


def test_undo_lists_removed_messages_without_controls(tmp_path, capsys):
    from gptme.logmanager import LogManager

    log = [Message("user", "hi"), Message("assistant", "a [/b] \x1b]52;c;cm0=\x07 b")]
    manager = LogManager(log, logdir=tmp_path / "log", lock=False)
    capsys.readouterr()
    manager.undo(1)
    # rich's global console keeps the colours of whichever test created it
    out = SAFE_CSI.sub("", capsys.readouterr().out)
    assert "assistant: a [/b] " in out  # not read as markup either
    assert not RAW_CONTROL.search(out)
