"""Read what another command pipes into gptme (``make test | gptme 'fix it'``)."""

from __future__ import annotations

import contextlib
import os
import select
import stat
import sys
import threading
import time

from ..util.text_encoding import encoding_note, guess_text

# How long to wait for the first byte. In automation stdin is often an open pipe
# that nobody writes to.
_STDIN_PIPE_GRACE_PERIOD = 1.0

# Once input has begun, say after this many seconds that gptme is still reading.
_NOTICE_AFTER = 3.0


def piped_at_a_terminal() -> bool:
    """Whether somebody typed ``command | gptme`` and is looking at the output."""
    try:
        is_pipe = stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode)
        return is_pipe and sys.stdout.isatty()
    except (OSError, ValueError, AttributeError):
        return False


def asks_into_a_file() -> bool:
    """Whether somebody typed ``gptme '...' > out.txt`` and can't see the questions.

    Not for a pipe: ``gptme '...' | tee out.txt`` does show them.
    """
    try:
        if not sys.stdin.isatty() or sys.stdout.isatty():
            return False
        return not stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
    except (OSError, ValueError, AttributeError):
        return False


def say_questions_go_into_the_file() -> None:
    print(
        "gptme's output goes to a file, and so do its questions: it will wait for "
        "answers to questions you can't see here. Stop it with Ctrl-C and use "
        "`gptme -n`, which runs everything without asking and exits when done.",
        file=sys.stderr,
        flush=True,
    )


def _say_still_reading() -> None:
    print(
        "Still reading piped input, until the other command ends (Ctrl-C to stop)",
        file=sys.stderr,
        flush=True,
    )


def _say_not_waiting() -> None:
    # Otherwise the model answers about output it never got, and nobody knows why.
    print(
        f"Nothing arrived on stdin within {_STDIN_PIPE_GRACE_PERIOD:g}s, so gptme is "
        "not waiting for it. If you piped a slow command, save its output to a file "
        "and give gptme the file.",
        file=sys.stderr,
        flush=True,
    )


def say_nothing_was_piped() -> None:
    print(
        "The other command wrote nothing into the pipe. To pass on its error "
        "messages too, write `command 2>&1 | gptme`.",
        file=sys.stderr,
        flush=True,
    )


def _read_first_chunk_windows(
    fd: int, timeout: float
) -> tuple[bool, bytes | None]:  # pragma: no cover - Windows
    """Bounded initial read on Windows using ``PeekNamedPipe`` for pipes."""
    if sys.platform != "win32":
        return False, None

    import ctypes
    import msvcrt

    file_type_disk = 0x0001
    file_type_pipe = 0x0003
    error_broken_pipe = 109

    try:
        handle = msvcrt.get_osfhandle(fd)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        file_type = kernel32.GetFileType(handle)
        if file_type == file_type_disk:
            return False, os.read(fd, 4096)
        if file_type != file_type_pipe:
            return True, None

        kernel32.PeekNamedPipe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        kernel32.PeekNamedPipe.restype = ctypes.c_int

        deadline = time.monotonic() + timeout
        avail = ctypes.c_uint32(0)
        while True:
            if kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
                if avail.value > 0:
                    return False, os.read(fd, 4096)
            else:
                return (
                    False,
                    b"" if ctypes.get_last_error() == error_broken_pipe else None,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True, None
            time.sleep(min(0.01, remaining))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False, None


def _read_first_chunk_with_timeout(
    fd: int, timeout: float
) -> tuple[bool, bytes | None]:
    """Read an initial chunk from ``fd`` with a bounded wait.

    Used when ``select.select`` is unsupported on ``fd`` (e.g. Windows pipes,
    or POSIX fds above ``FD_SETSIZE``) so an open idle pipe still returns
    promptly without leaving a background reader blocking on ``fd`` and
    swallowing late bytes.

    Returns ``(timed_out, chunk)``. When ``timed_out`` is False, ``chunk`` is
    the bytes read (``b""`` on EOF) or ``None`` if reading failed.
    """
    if sys.platform == "win32":  # pragma: no cover - Windows
        return _read_first_chunk_windows(fd, timeout)

    changed_blocking = False
    deadline = time.monotonic() + timeout
    try:
        if os.get_blocking(fd):
            os.set_blocking(fd, False)
            changed_blocking = True
        while True:
            try:
                return False, os.read(fd, 4096)
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return True, None
                time.sleep(min(0.01, remaining))
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False, None
    finally:
        if changed_blocking:
            with contextlib.suppress(OSError):
                os.set_blocking(fd, True)


def _wait_for_fd_readable(fd: int, timeout: float | None) -> bool:
    """Wait until ``fd`` is readable (data or EOF) or ``timeout`` expires.

    Returns True if the caller should retry ``os.read``, False if ``timeout``
    expired without readability.
    """
    try:
        readable, _, _ = select.select([fd], [], [], timeout)
        return bool(readable)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        # select() unsupported on this fd; sleep briefly before retrying os.read.
        time.sleep(0.01 if timeout is None else min(0.01, timeout))
        return True


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    guessed = guess_text(data)
    if guessed is None:
        return data.decode("utf-8", errors="replace")
    text, codec = guessed
    # UTF-16 says what it is. A guess can be wrong, and the model has to know.
    return f"{text}\n\n{encoding_note(codec, 'input')}" if codec == "cp1252" else text


def read_stdin(wait: bool = False) -> str:
    """Read piped input until its end.

    Gives up if nothing arrives within ``_STDIN_PIPE_GRACE_PERIOD``. ``wait``
    turns that off, for a pipe that surely has another command at its other end.
    """
    try:
        fd = sys.stdin.fileno()
    except (OSError, ValueError, AttributeError):
        # No real fd (e.g. StringIO in tests or piped stdin where fileno fails).
        # Use blocking read — safe because non-pipe fds return immediately.
        return sys.stdin.read()

    # In automation, stdin is often an open pipe with no bytes pending yet.
    # Wait briefly for readability so we don't block forever on read-until-EOF,
    # while still giving moderately slow pipeline producers time to write.
    initial_deadline = time.monotonic() + _STDIN_PIPE_GRACE_PERIOD
    initial_chunk: bytes | None = None
    if not wait:
        try:
            readable, _, _ = select.select([fd], [], [], _STDIN_PIPE_GRACE_PERIOD)
        except TimeoutError:
            raise
        except (OSError, ValueError):
            # select() does not support pipe/file fds on some platforms (e.g. Windows)
            # or fds >= FD_SETSIZE on POSIX. Fall back to a bounded initial read so
            # an idle open pipe still returns "" promptly instead of blocking.
            timed_out, initial_chunk = _read_first_chunk_with_timeout(
                fd, _STDIN_PIPE_GRACE_PERIOD
            )
            if timed_out:
                _say_not_waiting()
            if timed_out or not initial_chunk:
                return ""
        else:
            if not readable:
                _say_not_waiting()
                return ""

    # stdin is readable (data available or EOF), or worth waiting for. Read raw
    # bytes until EOF and decode them together, so characters split across 4096-byte
    # read boundaries are preserved and producers pausing between chunks are not
    # truncated.
    parts: list[bytes] = []
    saw_data = wait  # nothing to give up on

    if initial_chunk is not None:
        parts.append(initial_chunk)
        saw_data = True

    # Only the end of the input ends the wait, as with cat or jq. Say so when it
    # takes a while, or a writer that never closes the pipe looks like a hang.
    notice = threading.Timer(_NOTICE_AFTER, _say_still_reading)
    notice.daemon = True
    notice.start()
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                # Non-blocking fd with no data ready yet (producer paused).
                # Wait for more data or EOF.
                if not saw_data:
                    remaining = initial_deadline - time.monotonic()
                    if remaining <= 0 or not _wait_for_fd_readable(fd, remaining):
                        _say_not_waiting()
                        break
                else:
                    _wait_for_fd_readable(fd, None)
                continue
            if not chunk:
                break  # EOF
            saw_data = True
            parts.append(chunk)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        pass
    finally:
        notice.cancel()
        notice.join()

    return _decode(b"".join(parts))


# Fork-and-wait programs that share stdin and do not read it. Everything else
# that shares the stream may read it after gptme returns: a shell loop, a
# `ksh` whose binary is `ksh93`, or `producer | python drive.py`.
_LAUNCHERS = frozenset({"uv", "poetry", "hatch", "timeout", "time", "flock"})


def _parent_pid(pid: int) -> int:
    with open(f"/proc/{pid}/stat", "rb") as f:
        # "PID (COMM) STATE PPID ...", and COMM may itself contain ") ".
        return int(f.read().rsplit(b")", 1)[1].split()[1])


def _proc_name(raw: bytes, *, login: bool = False) -> str:
    """Basename of one argv entry. ``login`` strips the ``-sh`` dash on argv[0] only."""
    name = os.path.basename(raw.decode("utf-8", "surrogateescape"))
    if login and len(name) > 1 and name.startswith("-"):
        name = name[1:]
    return name


def _is_python(name: str) -> bool:
    rest = name.removeprefix("python")
    return rest != name and (rest == "" or rest[0] in "23.")


def _argv_names(pid: int, limit: int = 8) -> list[str]:
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        parts = [p for p in f.read(4096).split(b"\0") if p][:limit]
    if parts:
        # Only argv[0] is a login name (`-sh`). A later `-m` must keep the dash.
        return [_proc_name(parts[0], login=True), *(_proc_name(p) for p in parts[1:])]
    with open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as f:
        return [f.read().strip().removeprefix("-")]


def _is_launcher(pid: int) -> bool:
    """Whether ``pid`` forks, waits, and leaves stdin for its child.

    ``busybox time`` puts the applet in argv[1]; a ``time`` symlink puts it in
    argv[0]. ``poetry`` and ``hatch`` are Python scripts, so the exe is python
    and the script name is argv[1], or the word after ``-m`` when flags precede it.
    """
    names = _argv_names(pid)
    if not names:
        return False
    if names[0] == "busybox":
        return len(names) > 1 and names[1] in _LAUNCHERS
    if names[0] in _LAUNCHERS:
        return True
    exe = os.path.basename(os.readlink(f"/proc/{pid}/exe").removesuffix(" (deleted)"))
    if exe in _LAUNCHERS:
        return True
    if _is_python(names[0]) and len(names) > 1:
        return _python_module_is_launcher(names[1:])
    return False


def _python_module_is_launcher(args: list[str]) -> bool:
    """Whether python's own argv asks for a launcher module or script.

    ``python -u -m poetry`` is a launcher. ``python drive.py -m poetry`` is not:
    ``-m`` after the script name belongs to the script.
    """
    rest = args
    while rest and rest[0].startswith("-"):
        flag = rest[0]
        if flag == "-m":
            return len(rest) > 1 and rest[1] in _LAUNCHERS
        if flag == "-c":
            return False
        # `-X name` and `-W arg` take the next word. `-u` does not.
        rest = rest[2:] if flag in {"-X", "-W"} else rest[1:]
    return bool(rest) and rest[0] in _LAUNCHERS


def _fd_position(path: str) -> int | None:
    try:
        with open(path, encoding="ascii") as f:
            for line in f:
                if line.startswith("pos:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


# kcmp(KCMP_FILE). Same open file description compares equal; two opens of one
# inode do not, even when both offsets are still 0. The number belongs to the
# ABI this process runs in, not to the kernel: 32-bit userland on a 64-bit
# kernel makes 32-bit syscalls. Keyed by (kernel machine, 64-bit process).
_KCMP_NR = {
    ("x86_64", True): 312,
    ("aarch64", True): 272,
    # i386 and ARM EABI tables, also used by 32-bit processes on 64-bit kernels.
    **{(m, False): 349 for m in ("x86_64", "i386", "i486", "i586", "i686")},
    **{(m, False): 378 for m in ("aarch64", "armv6l", "armv7l", "armv8l")},
}


def _kcmp_number_for(machine: str, is_64bit: bool, multiarch: str) -> int | None:
    """kcmp's syscall number for a process ABI, or None where it is not known.

    x32 (64-bit kernel, 32-bit pointers, its own syscall table) is left out
    rather than given an unverified number.
    """
    if "x32" in multiarch:
        return None
    return _KCMP_NR.get((machine, is_64bit))


def _kcmp_number() -> int | None:
    return _kcmp_number_for(
        os.uname().machine,
        sys.maxsize > 2**32,
        getattr(sys.implementation, "_multiarch", ""),
    )


# Dash and bash park the fd a redirection replaced here.
_SAVED_STDIN_FD = 10


def _same_open_file(child_fd: int, pid: int, parent_fd: int) -> bool | None:
    """Whether the two descriptors are one open. None if ``kcmp`` cannot be asked."""
    number = _kcmp_number()
    if number is None:
        return None
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(number, os.getpid(), pid, 0, child_fd, parent_fd)
    if rc < 0:
        return None
    return rc == 0


def _saved_stdin_is_another_open(
    pid: int, stdin: os.stat_result, child_fd: int
) -> bool:
    """Dash points fd 0 at a command's `<file` and keeps the real stdin on fd 10."""
    try:
        if not os.path.samestat(stdin, os.stat(f"/proc/{pid}/fd/{_SAVED_STDIN_FD}")):
            return False
    except OSError:
        return False
    same = _same_open_file(child_fd, pid, _SAVED_STDIN_FD)
    if same is not None:
        return not same
    # No kcmp. Dash's fd 10 is the stdin the redirect replaced. Both opens
    # are still at 0 when nothing has read the file, so an offset check
    # cannot separate them.
    return _fd_position(f"/proc/{pid}/fdinfo/{_SAVED_STDIN_FD}") is not None


def _parent_has_this_stream(stdin: os.stat_result, fd: int, pid: int) -> bool | None:
    """Whether the parent's stdin is the same open stream as ``fd``, not just the same file.

    None when that cannot be proved either way.
    """
    if not os.path.samestat(stdin, os.stat(f"/proc/{pid}/fd/0")):
        return False
    if not stat.S_ISREG(stdin.st_mode):
        return True
    # Two opens of one file are not a `while read` sharing one redirect.
    # Offsets both at 0 still happen for a fresh `<file`.
    same = _same_open_file(fd, pid, 0)
    if same is False:
        return False
    child = _fd_position(f"/proc/self/fdinfo/{fd}")
    if same is None:
        parent = _fd_position(f"/proc/{pid}/fdinfo/0")
        if child is not None and parent is not None and child != parent:
            return False
    # A loop has already moved the shared offset. fd 0 still at the start,
    # with the previous stdin saved aside, is either the command's own
    # `gptme explain <err.log` in dash, or a redirect of a whole loop in any
    # shell (`while gptme explain; do read x; done <lines.txt`), which reads
    # the file after gptme. Dash applies both in the shell itself, and its
    # descriptors look the same in both, so neither owner is proved. fd 10
    # sitting at EOF does not break the tie: `cat >/dev/null; gptme explain
    # <err.log` and a whole-loop redirect whose previous stdin was that file,
    # already consumed, leave the same picture. (Bash applies a command's own
    # redirect in the child; the offset check above proves that.)
    if child == 0 and _saved_stdin_is_another_open(pid, stdin, fd):
        return None
    # Equal offsets alone cannot distinguish independent opens. Preserve the
    # uncertainty when kcmp is unavailable, rather than silently hiding input.
    return same


def _parent_reads_from(stdin: os.stat_result, fd: int) -> bool | None:
    """Whether an ancestor that shares stdin will read it.

    A ``while read`` loop and a program that runs gptme and then reads the
    pipe both own the text. Launchers that fork and wait (``uv run``,
    ``timeout``, ``poetry run``, ``hatch run``, ``time``, ``flock``) share
    the stdin too, but read none of it, so they are passed over. Any other
    program in between (``pdm run``, ``pipenv run``, a script) counts as a
    reader, so the run keeps its exit code; add a launcher here only after
    checking how it really runs its child. None where the process tree
    can't be read (no /proc, or another user's process), or where separate
    opens cannot be told apart (no kcmp, or a redirect still at offset 0
    with the shell's previous stdin saved aside).
    """
    try:
        pid = os.getppid()
        for _ in range(32):
            if pid <= 0:
                return False  # no parent in this PID namespace, e.g. a container's init
            shared = _parent_has_this_stream(stdin, fd, pid)
            if shared is not True:
                return shared
            if not _is_launcher(pid):
                return True
            pid = _parent_pid(pid)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _stream_has_unread_bytes(fd: int, *, wait: bool) -> bool:
    """Whether a pipe or socket holds bytes.

    With ``wait``, one FIONREAD just after the subcommand returns is empty
    when the producer writes a moment later, and the run then exits 0. A
    closed pipe is readable at once and stays empty, so the wait returns
    without blocking for the whole grace period.
    """
    import array
    import fcntl
    import termios

    waiting = array.array("i", [0])
    fcntl.ioctl(fd, termios.FIONREAD, waiting)
    if waiting[0] > 0 or not wait:
        return waiting[0] > 0
    try:
        readable, _, _ = select.select([fd], [], [], _STDIN_PIPE_GRACE_PERIOD)
    except (OSError, ValueError):
        return False
    if not readable:
        return False
    waiting[0] = 0
    fcntl.ioctl(fd, termios.FIONREAD, waiting)
    return waiting[0] > 0


def piped_text_left() -> bool | None:
    """Whether text piped or redirected to gptme was never read. Doesn't read any of it.

    In ``list | while read x; do gptme tools; done``, and when a program runs
    gptme and then reads the pipe, the text belongs to that parent, so the
    answer is False. None means text is waiting but gptme can't tell whether
    such a parent owns it; the caller prints a note and keeps the exit code.

    That uncertainty is expected in some loops over a file. Without kcmp
    (seccomp, an unknown architecture), a loop that reads a file and
    runs gptme on each line can get the note on every iteration, because
    two opens at one offset look like one. A loop whose whole body is
    redirected (``while gptme explain; do read x; done <lines.txt``) can
    get it on the first iteration, before anything has read the file, when
    the shell's own stdin is another open of that file.
    """
    if os.name != "posix":
        return False
    try:
        fd = sys.stdin.fileno()
        stdin = os.fstat(fd)
        if stat.S_ISREG(stdin.st_mode):
            # `gptme explain < err.log`: a command that read the file moved the
            # offset, since it shares the open file with gptme.
            if os.lseek(fd, 0, os.SEEK_CUR) >= stdin.st_size:
                return False
        elif stat.S_ISFIFO(stdin.st_mode) or stat.S_ISSOCK(stdin.st_mode):
            # Bytes already queued are decided below. An idle pipe whose parent
            # already shares it is that parent's; waiting would stall each
            # iteration of a loop. Wait only when arriving text would be ours.
            if not _stream_has_unread_bytes(fd, wait=False):
                parent_reads = _parent_reads_from(stdin, fd)
                if parent_reads is True:
                    return False
                if not _stream_has_unread_bytes(fd, wait=True):
                    return False
                return None if parent_reads is None else True
        else:
            return False  # a terminal, /dev/null or another device
    except (AttributeError, OSError, ValueError):
        return False  # no stdin, or a replaced one
    parent_reads = _parent_reads_from(stdin, fd)
    return None if parent_reads is None else not parent_reads
