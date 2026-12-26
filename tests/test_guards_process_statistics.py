"""``secret-path`` lets commands read statistics of a process or control group."""

from pathlib import Path

import pytest

from gptme.guards import check


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/1234/io",
        "grep VmRSS /proc/self/status",
        "for P in $(pgrep python); do awk '/write_bytes/' /proc/$P/io; done",
        'cut -d" " -f22 "/proc/${pid}/stat"',
        "cat /proc/$P/io",
        "readlink /proc/$P/exe; cat /proc/$P/comm",
        "cat /proc/42/cgroup /proc/42/limits",
        "cat /sys/fs/cgroup/memory.max",
        "cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/cpu.stat",
        "ls /sys/fs/cgroup/",
        "cat /sys/fs/cgroup/cpu,cpuacct/cpu.stat",  # cgroup v1
    ],
)
def test_statistics_are_not_secret(command: str, tmp_path: Path) -> None:
    assert check(command, cwd=tmp_path, env={}).action == "allow"


@pytest.mark.parametrize(
    "command",
    [
        "cat /proc/1234/environ",
        "cat /proc/$P/environ",
        "cat /proc/$P/cmdline",
        "cat /proc/1234/io /proc/1234/environ",
        "cat /proc/1234/{io,environ}",
        "cat /proc/1234/*",
        "cat /proc/*/environ",
        "cat /proc/1234/stat/../environ",
        "cat /proc/1234/fd/3",
        "cat /proc/1234/exe/../environ",
        "cat /proc/1234/root/etc/shadow",
        "cat /proc/$P/task/$T/environ",
        "cd /proc/1234 && cat environ",
        "cat /sys/fs/cgroup/../../../proc/1/environ",
        "cat /sys/fs/cgroup/../../firmware/efi/efivars/x",
        "cat /sys/firmware/efi/efivars/x",
        "cat /sys/fs/cgroup/server.key",
        "cat /sys/fs/cgroup/{cpu,../../firmware/efi/efivars}/x",
    ],
)
def test_other_files_stay_secret(command: str, tmp_path: Path) -> None:
    assert check(command, cwd=tmp_path, env={}).action == "deny"
