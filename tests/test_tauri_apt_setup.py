"""Guard the shared Tauri apt setup without installing packages on the host."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ACTION = ROOT / ".github/actions/setup-tauri-apt/action.yml"


def apt_deadlines() -> tuple[int, int]:
    """Install deadlines (seconds) the action applies on a cache hit and miss."""
    install = yaml.safe_load(ACTION.read_text())["runs"]["steps"][-1]
    assert install["name"] == "Install packages"
    return (
        int(install["env"]["APT_INSTALL_TIMEOUT_HIT"]),
        int(install["env"]["APT_INSTALL_TIMEOUT_MISS"]),
    )


def test_tauri_apt_setup_is_shared_and_bounded() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())
    hit, miss = apt_deadlines()
    expected = {"lint", "test", "e2e", "build", "build-sidecar", "release"}
    found = set()
    for name, job in workflow["jobs"].items():
        for step in job["steps"]:
            assert "apt-get" not in step.get("run", ""), name
            if step.get("uses", "").endswith("/.github/actions/setup-tauri-apt"):
                found.add(name)
                # The step ceiling is only a backstop; the action's own
                # cache-aware deadline is the operative bound, so the ceiling
                # must sit above the miss budget rather than cut it mid-flight.
                assert step["timeout-minutes"] * 60 > miss, name
                assert step["timeout-minutes"] <= 20, name
    assert found == expected
    assert 0 < hit < miss


def test_tauri_e2e_uses_supported_linux_build_baseline() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())
    # Ubuntu 26.04 renamed webkit2gtk-driver; keep the real webview test on
    # the supported Linux release baseline rather than following latest.
    assert workflow["jobs"]["e2e"]["runs-on"] == "ubuntu-24.04"
    assert "ubuntu-24.04" in workflow["jobs"]["build"]["strategy"]["matrix"]["include"]


def test_old_tag_build_loads_action_from_workflow_revision() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())
    for name in ("lint", "test", "e2e", "build", "build-sidecar", "release"):
        steps = workflow["jobs"][name]["steps"]
        install = next(
            step
            for step in steps
            if step.get("uses", "").endswith("/.github/actions/setup-tauri-apt")
        )
        # The source checkout may be an old tag with no local action at all.
        source = next(
            step for step in steps if step.get("uses") == "actions/checkout@v7"
        )
        assert source["with"]["ref"] == "${{ inputs.tag || github.ref }}"
        action_checkout = next(
            step for step in steps if step.get("name") == "Check out workflow actions"
        )
        assert action_checkout["with"]["ref"] == "${{ github.workflow_sha }}"
        assert action_checkout["with"]["path"] == ".workflow-actions"
        assert action_checkout["with"]["persist-credentials"] is False
        # These jobs also fetch build scripts from the workflow revision, so an
        # old tag without them can still be rebuilt.
        expected_sparse = ".github/actions/setup-tauri-apt"
        if name in ("build", "release"):
            expected_sparse += "\ntauri/scripts"
        if name == "release":
            expected_sparse += "\nscripts"
            smoke = next(
                step
                for step in steps
                if "smoke_frozen_server.py" in step.get("run", "")
            )
            assert ".workflow-actions/scripts/smoke_frozen_server.py" in smoke["run"]
        assert action_checkout["with"]["sparse-checkout"].strip() == expected_sparse
        assert steps.index(source) < steps.index(action_checkout) < steps.index(install)
        # release stamps the version on every platform, not only Linux.
        expected_if = None if name == "release" else install.get("if")
        assert action_checkout.get("if") == expected_if
        assert install["uses"] == "./.workflow-actions/.github/actions/setup-tauri-apt"


def test_tauri_apt_cache_rotates_with_stable_restore_prefix() -> None:
    action = yaml.safe_load(ACTION.read_text())
    steps = action["runs"]["steps"]
    cache = next(step for step in steps if step.get("uses") == "actions/cache@v6")
    prefix = cache["with"]["restore-keys"].strip()
    assert prefix.endswith("${{ steps.packages.outputs.hash }}-")
    assert cache["with"]["key"] == prefix + "${{ steps.packages.outputs.day }}"
    assert "date -u +%Y-%m-%d" in steps[0]["run"]


def test_tauri_apt_cache_and_download_bounds() -> None:
    action = yaml.safe_load(ACTION.read_text())
    steps = action["runs"]["steps"]
    cache = next(step for step in steps if step.get("uses") == "actions/cache@v6")
    assert cache["with"]["path"] == "/var/cache/apt/archives/*.deb"
    assert "steps.packages.outputs.hash" in cache["with"]["key"]
    assert "runner.arch" in cache["with"]["key"]
    commands = "\n".join(step.get("run", "") for step in steps)
    apt_lines = [
        line
        for line in commands.splitlines()
        if line.startswith("sudo ") and "apt-get" in line
    ]
    assert len(apt_lines) == 2
    for line in apt_lines:
        assert "Acquire::Retries=5" in line
        assert "Acquire::http::Timeout=30" in line
    assert "APT::Update::Error-Mode=any" in apt_lines[0]
    # Ubuntu's docker-clean hook otherwise deletes the very archives we cache.
    assert "/etc/apt/apt.conf.d/docker-clean" in commands
    assert "Keep-Downloaded-Packages=true" in commands
    # The runner user must be able to restore archives before apt runs as root.
    prepare = next(i for i, step in enumerate(steps) if "chown" in step.get("run", ""))
    assert prepare < steps.index(cache)


def run_install(
    tmp_path: Path,
    *,
    cache_hit: str | None,
    install_exit: int = 0,
    archive_probe_exit: int = 0,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Execute the action's install script against a recording `sudo` stub."""
    install = yaml.safe_load(ACTION.read_text())["runs"]["steps"][-1]["run"]
    calls = tmp_path / "calls"
    sudo = tmp_path / "sudo"
    sudo.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$*" >> "$CALLS"\n'
        'if [[ "$*" == *"--no-download"* ]]; then exit "$ARCHIVE_PROBE_EXIT"; fi\n'
        'if [[ "$*" == *" install -y "* ]]; then exit "$INSTALL_EXIT"; fi\n'
        "exit 0\n"
    )
    sudo.chmod(0o755)
    hit, miss = apt_deadlines()
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CALLS": str(calls),
        "INSTALL_EXIT": str(install_exit),
        "ARCHIVE_PROBE_EXIT": str(archive_probe_exit),
        "PACKAGES": "python3-dev",
        "EXTRA_PACKAGES": "",
        # The workflow passes these from the step env; mirror that here so the
        # declared budget is the one exercised.
        "APT_INSTALL_TIMEOUT_HIT": str(hit),
        "APT_INSTALL_TIMEOUT_MISS": str(miss),
    }
    if cache_hit is not None:
        env["CACHE_HIT"] = cache_hit
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", install],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result, calls.read_text().splitlines()


@pytest.mark.parametrize(
    ("cache_hit", "archive_probe_exit", "use_hit_budget"),
    [
        ("true", 0, True),
        ("true", 100, False),  # Exact hit, but apt now selects newer archives.
        ("true", 124, False),  # Inconclusive probe must not shorten downloads.
        ("false", 0, False),
        (None, 0, False),
    ],
)
def test_tauri_apt_install_deadline_follows_cache_state(
    tmp_path: Path, cache_hit: str | None, archive_probe_exit: int, use_hit_budget: bool
) -> None:
    """Only an exact hit with confirmed local archives can use the short deadline."""
    hit, miss = apt_deadlines()
    result, commands = run_install(
        tmp_path, cache_hit=cache_hit, archive_probe_exit=archive_probe_exit
    )
    assert result.returncode == 0, result.stderr
    probes = [line for line in commands if "--no-download" in line]
    assert len(probes) == (1 if cache_hit == "true" else 0)
    if probes:
        assert "--download-only" in probes[0]
        assert "timeout --kill-after=5s 30s apt-get" in probes[0]
        assert probes[0].endswith("install -y python3-dev")
    installs = [
        line
        for line in commands
        if " install -y " in line and "--no-download" not in line
    ]
    assert len(installs) == 1
    budget = hit if use_hit_budget else miss
    assert f"timeout --kill-after=30s {budget} apt-get" in installs[0]
    assert f"install deadline {budget}s" in result.stdout


def test_tauri_apt_install_deadline_defaults_match_declared_env() -> None:
    """The script's fallbacks must agree with the declared env, or a dropped env silently unbounds apt."""
    hit, miss = apt_deadlines()
    run = yaml.safe_load(ACTION.read_text())["runs"]["steps"][-1]["run"]
    assert f"${{APT_INSTALL_TIMEOUT_HIT:-{hit}}}" in run
    assert f"${{APT_INSTALL_TIMEOUT_MISS:-{miss}}}" in run


def test_tauri_apt_install_reports_deadline_check(tmp_path: Path) -> None:
    result, _ = run_install(tmp_path, cache_hit="false", install_exit=124)
    assert result.returncode == 124
    assert "::error::apt-get install exited 124" in result.stdout


@pytest.mark.parametrize(
    ("packages", "extra_packages"),
    [
        ("python3-dev build-essential libffi-dev", "xvfb webkit2gtk-driver"),
        ("python3-dev\nbuild-essential\tlibffi-dev", "xvfb\nwebkit2gtk-driver"),
        ("python3-dev\r\nbuild-essential libffi-dev", "xvfb\r\nwebkit2gtk-driver\n"),
    ],
)
@pytest.mark.parametrize("update_status", [0, 100])
def test_tauri_apt_executes_real_script(
    tmp_path: Path, update_status: int, packages: str, extra_packages: str
) -> None:
    action = yaml.safe_load(ACTION.read_text())
    install = action["runs"]["steps"][-1]["run"]
    calls = tmp_path / "calls"
    # Stub sudo, not the script: no host modifications or network requests.
    sudo = tmp_path / "sudo"
    sudo.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$*" >> "$CALLS"\n'
        'if [[ "$1" == apt-get && " $* " == *" update "* ]]; then\n'
        '  exit "$UPDATE_STATUS"\n'
        "fi\n"
    )
    sudo.chmod(0o755)
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", install],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CALLS": str(calls),
            "UPDATE_STATUS": str(update_status),
            "PACKAGES": packages,
            "EXTRA_PACKAGES": extra_packages,
        },
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == update_status, result.stderr
    commands = calls.read_text().splitlines()
    installs = [
        line
        for line in commands
        if " install -y " in line and "--no-download" not in line
    ]
    if update_status:
        assert not installs  # Failed/partial index refresh must not continue.
    else:
        assert len(installs) == 1
        assert installs[0].endswith(
            "install -y python3-dev build-essential libffi-dev xvfb webkit2gtk-driver"
        )


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="Preparation uses Linux /etc/os-release and GNU sha256sum",
)
def test_tauri_apt_hash_includes_all_lines(tmp_path: Path) -> None:
    action = yaml.safe_load(ACTION.read_text())
    prepare = action["runs"]["steps"][0]["run"]
    sudo = tmp_path / "sudo"
    sudo.write_text("#!/usr/bin/env bash\nexit 0\n")
    sudo.chmod(0o755)

    def package_hash(packages: str, extras: str) -> str:
        output = tmp_path / "outputs"
        output.write_text("")
        subprocess.run(
            ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", prepare],
            env={
                "PATH": f"{tmp_path}:{os.environ['PATH']}",
                "GITHUB_OUTPUT": str(output),
                "PACKAGES": packages,
                "EXTRA_PACKAGES": extras,
            },
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return dict(line.split("=", 1) for line in output.read_text().splitlines())[
            "hash"
        ]

    expected = package_hash("python3-dev build-essential", "xvfb webkit2gtk-driver")
    assert (
        package_hash("python3-dev\nbuild-essential", "xvfb\nwebkit2gtk-driver")
        == expected
    )
    assert (
        package_hash("python3-dev\r\nbuild-essential", "xvfb\r\nwebkit2gtk-driver")
        == expected
    )
    assert package_hash("python3-dev build-essential", "xvfb\npatchelf") != expected


def test_action_changes_trigger_all_platforms() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/tauri.yml").read_text())
    # PyYAML's YAML 1.1 loader interprets the GitHub Actions `on` key as True.
    events = workflow[True]
    action_path = ".github/actions/setup-tauri-apt/**"
    for event in ("push", "pull_request"):
        assert action_path in events[event]["paths"]
    changes = workflow["jobs"]["changes"]
    filter_step = next(step for step in changes["steps"] if step.get("id") == "filter")
    filters = yaml.safe_load(filter_step["with"]["filters"])
    # With predicate-quantifier=every, two positive paths in one filter never
    # match a single file. Action edits need their own OR-ed filter.
    assert filters["apt"] == [action_path]
    assert "steps.filter.outputs.apt == 'true'" in changes["outputs"]["tauri"]
