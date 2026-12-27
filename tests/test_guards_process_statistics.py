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
        "readlink /proc/$P/exe; cat /proc/$P/statm",
        "cat /proc/42/cgroup /proc/42/limits",
        "cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.stat /sys/fs/cgroup/io.stat",
        "cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/cpu.stat",
        "cat /sys/fs/cgroup/cpu,cpuacct/cpu.stat",  # cgroup v1
        "cat /sys/fs/cgroup/memory/memory.usage_in_bytes",  # cgroup v1
        "cat /sys/fs/cgroup/system.slice/docker-1f.scope/memory.current",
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


# The guard cannot tell a write from a read (``tee``, ``cp``, ``sed -i``), so a
# file that controls the system when written is refused for reading too.
@pytest.mark.parametrize(
    "command",
    [
        "cat /sys/fs/cgroup/cgroup.kill",
        "cat /sys/fs/cgroup/memory.max",
        "echo 1 | tee /sys/fs/cgroup/cgroup.kill",
        "echo $$ | tee -a /sys/fs/cgroup/cgroup.procs",
        "echo 1 |& tee /sys/fs/cgroup/cgroup.kill",
        "sed -i s/a/b/ /sys/fs/cgroup/user.slice/memory.max",
        "cp /tmp/x /proc/self/oom_score_adj",
        "echo -1000 > /proc/self/oom_score_adj",
        "echo max 2> /sys/fs/cgroup/pids.max",
        "echo 1 | tee /sys/fs/cgroup/memory/tasks",  # cgroup v1
        "echo /x > /sys/fs/cgroup/memory/release_agent",
        "echo 1 > /sys/fs/cgroup/cpu/notify_on_release",
        "cd /sys/fs/cgroup && echo 1 > cgroup.kill",
        "cd /sys/fs/cgroup/memory && echo /x > release_agent",
        "cd /sys/fs/cgroup/user.slice && echo $$ | tee -a cgroup.procs",
        "ls /sys/fs/cgroup/",
        "cat /sys/fs/cgroup/workload/dmem.max",  # a controller nobody listed
        "ln -s /sys/fs/cgroup/cgroup.kill x; echo 1 > x",
        "ln -s /proc/self/oom_score_adj y; echo -1000 > y",
        # A write renames the process, or resets the recorded peak.
        "echo x > /proc/self/comm",
        "echo x | tee /proc/$P/comm",
        "cat /proc/1234/comm",
        "echo 0 > /sys/fs/cgroup/memory/memory.max_usage_in_bytes",
        "echo 0 | tee /sys/fs/cgroup/memory/memory.max_usage_in_bytes",
        "echo 0 > /sys/fs/cgroup/user.slice/memory.peak",
        "echo 0 > /sys/fs/cgroup/user.slice/memory.swap.peak",
    ],
)
def test_files_that_control_the_system_stay_secret(
    command: str, tmp_path: Path
) -> None:
    assert check(command, cwd=tmp_path, env={}).action == "deny"


def test_link_to_a_control_file_is_secret(tmp_path: Path) -> None:
    (tmp_path / "x").symlink_to("/sys/fs/cgroup/cgroup.kill")
    assert check("echo 1 > x", cwd=tmp_path, env={}).action == "deny"


@pytest.mark.parametrize("tool", ["save", "append", "patch"])
@pytest.mark.parametrize(
    "path", ["/sys/fs/cgroup/cgroup.kill", "/proc/self/oom_score_adj"]
)
def test_file_tools_cannot_write_control_files(tool: str, path: str) -> None:
    from gptme.hooks.guardrails import _file_tool_secret_path_reason
    from gptme.tools.base import ToolUse

    assert _file_tool_secret_path_reason(ToolUse(tool, [path], "1")) is not None
