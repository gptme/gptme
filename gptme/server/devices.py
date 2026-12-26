"""Devices that have been paired with this server, and the codes that pair them.

A device (a phone, the browser extension, another browser) is paired once with a
short-lived code made on the computer. It then gets a key of its own, so it
keeps working after the server restarts, and "remove" ends only that device.

Everything is kept in ``<data dir>/devices.json`` (mode 0600, like
``server-token``). Keys and codes are stored only as hashes. Flask-free so the
command line can use it without starting a server.
"""

import contextlib
import hashlib
import json
import logging
import os
import secrets
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..dirs import get_data_dir

logger = logging.getLogger(__name__)

# No 0/O/1/I/L: a code is read off a screen and typed on a phone.
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
_CODE_LENGTH = 8
_LOCK_TRIES = (
    6  # Windows gives up after ~10 s per try; other processes hold it for milliseconds
)
PAIRING_CODE_TTL = 300  # seconds
# Wrong codes tolerated before every pending code is voided. They are counted
# for the server as a whole: a wrong code does not say which code it was after.
MAX_WRONG_TRIES = 5
# How often ``last_seen`` is written back, so a busy device does not rewrite
# the file on every request.
_LAST_SEEN_INTERVAL = 60
_MAX_REMOVED_KEPT = 100

_lock = threading.RLock()
_cache: tuple[tuple[int, int], dict[str, Any]] | None = None


def get_devices_file() -> Path:
    return get_data_dir() / "devices.json"


def cookie_secret() -> str:
    """The server's secret for signing device cookies, kept in its own 0600 file.

    It survives restarts (a cookie of an open tab keeps working) and is not in
    ``devices.json``, so a copy of that file alone cannot forge a cookie.
    """
    path = get_devices_file().with_name("devices.secret")
    secret = _read_secret(path)
    if secret:
        return secret
    with _locked():  # a second process must not make a second secret
        secret = _read_secret(path)
        if not secret:  # missing, or left empty by a write that failed
            secret = secrets.token_urlsafe(32)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"devices.secret.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(secret)
            os.replace(tmp, path)  # whole or not at all
    return secret


def _read_secret(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def _acquire(handle: Any) -> None:
    """Wait for the lock. Never carry on without it: that would let a stale copy
    written back undo another process's removal or pairing."""
    if sys.platform == "win32":  # pragma: no cover
        import msvcrt

        for attempt in range(_LOCK_TRIES):
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)  # waits ~10 s
                return
            except OSError:
                if attempt == _LOCK_TRIES - 1:
                    raise
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX)


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """Serialize read-modify-write across threads and processes.

    The server and ``gptme-server pair|devices remove`` both write the file, and
    a stale copy written back would undo a removal.
    """
    global _cache
    with _lock:
        lock_path = get_devices_file().with_name("devices.lock")
        # A lock that cannot be opened stops the change too: the data directory
        # may still be writable, and two writers would undo each other.
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path, "a", encoding="utf-8")
        try:
            _acquire(handle)
        except BaseException:
            handle.close()
            raise
        _cache = None  # another process may have written since we last looked
        try:
            yield
        finally:
            handle.close()  # releases the lock


def _empty() -> dict[str, Any]:
    return {"devices": [], "codes": [], "wrong_tries": 0}


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_code(code: str) -> str:
    return "".join(c for c in code.upper() if c.isalnum())


def format_code(code: str) -> str:
    half = _CODE_LENGTH // 2
    return f"{code[:half]}-{code[half:]}"


# Set when wrong tries could not be saved: until then no code is accepted.
_lockout_until = 0.0


def _load() -> dict[str, Any]:
    """The stored state, re-read only when the file changed."""
    global _cache
    path = get_devices_file()
    try:
        st = path.stat()
    except OSError:
        return _empty()
    stamp = (st.st_mtime_ns, st.st_size)
    cache = _cache  # one read: another thread may reset the global meanwhile
    if cache is not None and cache[0] == stamp:
        return cache[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as e:
        logger.warning(f"Could not read {path}: {e}")
        return _empty()
    for key, default in _empty().items():
        data.setdefault(key, default)
    _cache = (stamp, data)
    return data


def _set_aside_unreadable(path: Path) -> None:
    """Move a ``devices.json`` that cannot be read out of the way.

    ``_load`` treats such a file as empty; writing that over it would destroy
    every paired device and removal record. The copy stays for a person to fix.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return
    except FileNotFoundError:
        return
    except (OSError, ValueError):
        pass
    aside = path.with_name(f"{path.name}.unreadable-{int(time.time())}")
    logger.warning(f"{path} is unreadable; keeping it as {aside.name}")
    os.replace(path, aside)


def _save(data: dict[str, Any]) -> bool:
    """Atomically write ``data`` (0600). Returns False if it could not be written."""
    global _cache
    path = get_devices_file()
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _set_aside_unreadable(path)
        tmp.unlink(missing_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        logger.warning(f"Could not write {path}: {e}")
        _cache = None  # the cached copy may hold the change that was not saved
        return False
    _cache = None
    return True


def _drop_expired(data: dict[str, Any], now: float) -> None:
    data["codes"] = [c for c in data["codes"] if c["expires"] > now]


def create_pairing_code() -> tuple[str, int]:
    """Make a code that pairs one device. Returns ``(code, seconds valid)``.

    The code is not stored anywhere in clear: whoever calls this shows it to
    the user and must not log it.
    """
    code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(_CODE_LENGTH))
    now = time.time()
    with _locked():
        data = _load()
        _drop_expired(data, now)
        data["codes"].append({"hash": _hash(code), "expires": now + PAIRING_CODE_TTL})
        # A fresh code starts a fresh allowance of wrong tries.
        data["wrong_tries"] = 0
        if not _save(data):
            raise OSError(f"Could not save the pairing code to {get_devices_file()}")
    return code, PAIRING_CODE_TTL


def redeem_pairing_code(code: str, name: str = "") -> tuple[str, str] | None:
    """Use up ``code`` and make a device. Returns ``(device_id, key)`` or None.

    After ``MAX_WRONG_TRIES`` wrong codes in a row, every pending code is void.
    """
    global _lockout_until
    wanted = _hash(_normalize_code(code))
    now = time.time()
    if now < _lockout_until:
        return None
    with _locked():
        now = time.time()  # the lock may have been waited for: a code expires meanwhile
        data = _load()
        _drop_expired(data, now)
        match = next(
            (c for c in data["codes"] if secrets.compare_digest(c["hash"], wanted)),
            None,
        )
        if match is None:
            if data["codes"]:
                data["wrong_tries"] += 1
                if data["wrong_tries"] >= MAX_WRONG_TRIES:
                    data["codes"] = []
                    data["wrong_tries"] = 0
                    logger.warning("Too many wrong pairing codes; pending codes voided")
                if not _save(data):
                    # The count cannot be kept on disk: refuse every code for
                    # a while instead of allowing unlimited guesses.
                    _lockout_until = now + PAIRING_CODE_TTL
            return None
        data["codes"].remove(match)
        data["wrong_tries"] = 0
        key = secrets.token_urlsafe(32)
        device_id = uuid.uuid4().hex[:12]
        data["devices"].append(
            {
                "id": device_id,
                # Typed by the device, printed in terminals: no control characters.
                "name": "".join(c for c in (name or "") if c.isprintable()).strip()[:60]
                or "Unnamed device",
                "key_hash": _hash(key),
                "created": now,
                "last_seen": now,
                "removed_at": None,
            }
        )
        if not _save(data):
            return None
    return device_id, key


def find_device(key: str) -> tuple[dict[str, Any] | None, bool]:
    """Look up a device by its key. Returns ``(device, was_removed)``."""
    wanted = _hash(key)
    for device in _load()["devices"]:
        if secrets.compare_digest(device["key_hash"], wanted):
            if device["removed_at"]:
                return None, True
            return device, False
    return None, False


def get_device(device_id: str) -> dict[str, Any] | None:
    """A device that is still paired, by id."""
    for device in _load()["devices"]:
        if device["id"] == device_id and not device["removed_at"]:
            return device
    return None


def get_removed_device(device_id: str) -> dict[str, Any] | None:
    """A device that was paired and then removed, by id."""
    for device in _load()["devices"]:
        if device["id"] == device_id and device["removed_at"]:
            return device
    return None


def touch_device(device_id: str) -> None:
    """Note that the device was just here (written at most once a minute)."""
    now = time.time()
    for device in _load()["devices"]:  # no lock, no re-read, unless a write is due
        if device["id"] == device_id and not device["removed_at"]:
            if now - device["last_seen"] < _LAST_SEEN_INTERVAL:
                return
            break
    else:
        return
    try:
        with _locked():
            data = _load()
            for device in data["devices"]:
                if device["id"] == device_id and not device["removed_at"]:
                    if now - device["last_seen"] >= _LAST_SEEN_INTERVAL:
                        device["last_seen"] = now
                        _save(data)
                    return
    except (
        OSError
    ) as e:  # only a timestamp: a storage fault must not lock the device out
        logger.warning(f"Could not record that device {device_id} was seen: {e}")


def list_devices() -> list[dict[str, Any]]:
    """Paired devices, newest first. Never includes the key hash."""
    return [
        {k: d[k] for k in ("id", "name", "created", "last_seen")}
        for d in sorted(_load()["devices"], key=lambda d: -d["created"])
        if not d["removed_at"]
    ]


def remove_device(device_id: str) -> bool:
    """End a device. Its key is kept as a stub so its next request can say why.

    Returns False if there is no such device; raises ``OSError`` if the
    removal could not be written (the device is then still paired).
    """
    with _locked():
        data = _load()
        for device in data["devices"]:
            if device["id"] == device_id and not device["removed_at"]:
                device["removed_at"] = time.time()
                removed = [d for d in data["devices"] if d["removed_at"]]
                if len(removed) > _MAX_REMOVED_KEPT:
                    oldest = sorted(removed, key=lambda d: d["removed_at"])[
                        : len(removed) - _MAX_REMOVED_KEPT
                    ]
                    data["devices"] = [d for d in data["devices"] if d not in oldest]
                if not _save(data):
                    raise OSError(f"Could not save the removal to {get_devices_file()}")
                return True
    return False
