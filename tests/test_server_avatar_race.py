"""Avatar routes must validate and serve the same, symlink-free bytes (check/use race)."""

import io
import os
import stat
from pathlib import Path

import pytest

pytest.importorskip("flask", reason="flask not installed (server extra)")

from flask.testing import FlaskClient  # fmt: skip
from PIL import Image  # fmt: skip

from gptme.util.open_beneath import open_beneath  # fmt: skip


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(params=["agent", "conversation"])
def avatar_request(
    request, client: FlaskClient, agent_dir: Path, tmp_path: Path, monkeypatch
):
    if request.param == "agent":
        return lambda: _get(client, agent_dir)

    from gptme.config import ChatConfig
    from gptme.logmanager import LogManager
    from gptme.message import Message

    logs_dir = tmp_path / "logs"
    logdir = logs_dir / "conv"
    LogManager.load(
        logdir=logdir, initial_msgs=[Message("user", "hi")], create=True
    ).write()
    chat_config = ChatConfig.load_or_create(logdir)
    chat_config.agent = agent_dir
    chat_config.save()
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)
    return lambda: client.get("/api/v2/conversations/conv/agent/avatar")


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd,
    reason="requires directory-relative no-follow opens",
)
def test_avatar_root_open_requires_nofollow(
    avatar_request, agent_dir: Path, monkeypatch
):
    """The real avatar caller must protect its initial directory open too."""
    real_open = os.open
    root_opens = []

    def checked_open(path, flags, *args, **kwargs):
        if Path(path) == agent_dir.resolve():
            root_opens.append(flags)
            assert flags & os.O_NOFOLLOW
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", checked_open)
    monkeypatch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, checked_open})
    assert avatar_request().status_code == 200
    assert root_opens


@pytest.mark.parametrize("case", ["missing", "invalid", "oversized", "unexpected"])
def test_avatar_read_errors(avatar_request, agent_dir: Path, monkeypatch, case: str):
    from gptme.server import api_v2

    avatar = agent_dir / "avatar.png"
    if case == "missing":
        avatar.unlink()
        expected = (404, "Avatar file not found")
    elif case == "invalid":
        avatar.write_bytes(b"not an image")
        expected = (400, "Avatar must be a valid image file")
    elif case == "oversized":
        monkeypatch.setattr(api_v2, "_MAX_AVATAR_BYTES", len(_png()) - 1)
        expected = (400, "Avatar file too large")
    else:

        def fail_image_open(*args, **kwargs):
            raise RuntimeError("image decoder failed")

        monkeypatch.setattr(Image, "open", fail_image_open)
        expected = (400, "Avatar must be a valid image file")
    resp = avatar_request()
    assert resp.status_code == expected[0]
    assert resp.json == {"error": expected[1]}


@pytest.fixture
def agent_dir(tmp_path: Path) -> Path:
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "gptme.toml").write_text('[agent]\nname = "x"\navatar = "avatar.png"\n')
    (agent / "avatar.png").write_bytes(_png())
    return agent


def _get(client: FlaskClient, agent: Path):
    return client.get("/api/v2/agents/avatar", query_string={"path": str(agent)})


def test_avatar_still_served_with_validators(client: FlaskClient, agent_dir: Path):
    resp = _get(client, agent_dir)
    assert resp.status_code == 200
    assert resp.data == _png()
    assert resp.mimetype == "image/png"
    assert resp.headers["Content-Length"] == str(len(_png()))
    assert resp.headers.get("ETag") and resp.headers.get("Last-Modified")
    again = client.get(
        "/api/v2/agents/avatar",
        query_string={"path": str(agent_dir)},
        headers={"If-None-Match": resp.headers["ETag"]},
    )
    assert again.status_code == 304


def test_avatar_internal_symlink_still_served(client: FlaskClient, agent_dir: Path):
    (agent_dir / "real.png").write_bytes(_png())
    (agent_dir / "avatar.png").unlink()
    (agent_dir / "avatar.png").symlink_to(agent_dir / "real.png")
    assert _get(client, agent_dir).status_code == 200


def test_avatar_swapped_for_outside_symlink_after_validation_is_not_served(
    client: FlaskClient, agent_dir: Path, tmp_path: Path, monkeypatch
):
    """Swap avatar.png for a symlink to an outside file right after the content
    check, i.e. between validation and the response."""
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    real_open = Image.open
    swapped: list[bool] = []

    def open_then_swap(*args, **kwargs):
        img = real_open(*args, **kwargs)
        if not swapped:
            swapped.append(True)
            (agent_dir / "avatar.png").unlink()
            (agent_dir / "avatar.png").symlink_to(secret)
        return img

    monkeypatch.setattr(Image, "open", open_then_swap)
    resp = _get(client, agent_dir)
    assert swapped
    assert b"SECRET" not in resp.data


def test_conversation_avatar_swapped_after_validation_is_not_served(
    client: FlaskClient, agent_dir: Path, tmp_path: Path, monkeypatch
):
    """Same swap on /api/v2/conversations/<id>/agent/avatar."""
    from unittest.mock import MagicMock

    from gptme.logmanager import LogManager
    from gptme.message import Message

    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    logs_dir = tmp_path / "logs"
    LogManager.load(
        logdir=logs_dir / "conv", initial_msgs=[Message("user", "hi")], create=True
    ).write()
    chat_config = MagicMock()
    chat_config.agent_config.avatar = "avatar.png"
    chat_config.agent = agent_dir
    monkeypatch.setattr("gptme.server.api_v2.get_logs_dir", lambda: logs_dir)
    monkeypatch.setattr(
        "gptme.server.api_v2.ChatConfig.load_or_create", lambda *a: chat_config
    )
    real_open = Image.open
    swapped: list[bool] = []

    def open_then_swap(*args, **kwargs):
        img = real_open(*args, **kwargs)
        if not swapped:
            swapped.append(True)
            (agent_dir / "avatar.png").unlink()
            (agent_dir / "avatar.png").symlink_to(secret)
        return img

    monkeypatch.setattr(Image, "open", open_then_swap)
    resp = client.get("/api/v2/conversations/conv/agent/avatar")
    assert swapped
    assert b"SECRET" not in resp.data


def test_avatar_parent_dir_swap_not_followed(tmp_path: Path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.png").write_bytes(b"SAFE")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.png").write_bytes(b"SECRET")
    resolved = (root / "sub" / "a.png").resolve()
    (root / "sub").rename(root / "sub-moved")
    (root / "sub").symlink_to(outside, target_is_directory=True)
    with pytest.raises(FileNotFoundError):
        open_beneath(root, resolved)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_open_beneath_fifo_does_not_block(tmp_path: Path):
    root = tmp_path
    fifo = root / "f.png"
    os.mkfifo(fifo)
    assert stat.S_ISFIFO(fifo.stat().st_mode)
    with pytest.raises(FileNotFoundError):
        open_beneath(root, fifo.resolve())


def test_open_beneath_reads_regular_file(tmp_path: Path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x.bin").write_bytes(b"abc")
    with open_beneath(tmp_path, (tmp_path / "d" / "x.bin").resolve()) as f:
        assert f.read() == b"abc"
