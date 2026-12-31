import shlex


def test_expand_unquoted_tilde(monkeypatch):
    from gptme.tools.watch import _expand_unquoted_tilde, _join_command

    monkeypatch.setenv("HOME", "/tmp/watch-home")
    raw = "until ~/probe.py --every 10s"
    assert _expand_unquoted_tilde(raw) == "until /tmp/watch-home/probe.py --every 10s"
    out = _join_command(shlex.split(_expand_unquoted_tilde(raw)))
    assert out == "until /tmp/watch-home/probe.py --every 10s"
    assert _expand_unquoted_tilde("run grep '~/' notes.txt") == (
        "run grep '~/' notes.txt"
    )
    assert _expand_unquoted_tilde("run grep \\~/x") == "run grep \\~/x"
    assert _expand_unquoted_tilde("run echo a~b") == "run echo a~b"
