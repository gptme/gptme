"""POST /fork writes the forked transcript, then copies config.toml. If the
config save fails, the 500 leaves a listed fork with the default config:
its workspace is no longer the source's project directory."""

import errno

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir


def test_failed_fork_leaves_no_partial_conversation(client, monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    src = "hunt2a11-fork-src"
    r = client.put(
        f"/api/v2/conversations/{src}",
        json={
            "config": {"chat": {"workspace": str(project)}},
            "messages": [{"role": "user", "content": "hello"}],
        },
    )
    assert r.status_code == 200, r.get_json()
    before = {p.name for p in get_logs_dir().iterdir()}

    real_save = ChatConfig.save

    def save(self):
        if self.name and self.name.startswith("Fork of"):
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_save(self)

    monkeypatch.setattr(ChatConfig, "save", save)
    n = len(client.get(f"/api/v2/conversations/{src}").get_json()["log"])
    r = client.post(f"/api/v2/conversations/{src}/fork?after_message={n - 1}")
    monkeypatch.setattr(ChatConfig, "save", real_save)
    assert r.status_code == 500

    new = {p.name for p in get_logs_dir().iterdir()} - before
    for cid in new:
        cfg = client.get(f"/api/v2/conversations/{cid}/config").get_json()
        print("orphan fork", cid, cfg)
    assert not new, f"failed fork left conversation(s) behind: {new}"
