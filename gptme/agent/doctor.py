"""Agent workspace health checks (gptme-agent doctor).

Validates that an agent workspace is properly configured for autonomous operation.
Checks core files, configuration, directory structure, tools, and more.
"""

import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import tomlkit

from ..config.user import _read_config_text
from ..util import resolve_path
from ..util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env

try:
    import yaml

    HAS_YAML = True
except ImportError:
    HAS_YAML = False

logger = logging.getLogger(__name__)


@dataclass
class CheckResult:
    """Result of a single health check."""

    name: str
    status: str  # "pass", "warn", "fail"
    message: str

    @property
    def emoji(self) -> str:
        return {"pass": "✓", "warn": "!", "fail": "✗"}[self.status]


@dataclass
class DoctorReport:
    """Aggregated report from all health checks."""

    results: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, status: str, message: str) -> None:
        self.results.append(CheckResult(name=name, status=status, message=message))

    def passed(self, name: str, message: str) -> None:
        self.add(name, "pass", message)

    def warn(self, name: str, message: str) -> None:
        self.add(name, "warn", message)

    def fail(self, name: str, message: str) -> None:
        self.add(name, "fail", message)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.status == "fail")

    @property
    def warnings(self) -> int:
        return sum(1 for r in self.results if r.status == "warn")

    @property
    def passes(self) -> int:
        return sum(1 for r in self.results if r.status == "pass")


def check_core_files(workspace: Path, report: DoctorReport) -> None:
    """Check that core identity files exist and have content."""
    core_files = [
        ("ABOUT.md", "Agent identity", 10),
        ("gptme.toml", "gptme configuration", 3),
        ("ARCHITECTURE.md", "Architecture docs", 10),
    ]

    for filename, desc, min_lines in core_files:
        path = workspace / filename
        if not path.exists():
            report.fail(desc, f"{filename} not found")
            continue

        try:
            # gptme.toml goes through the same config reader as check_gptme_toml:
            # a legacy-encoded file must not be reported unreadable here while
            # the TOML check parses it fine.
            content = (
                _read_config_text(path)
                if filename == "gptme.toml"
                else path.read_text(encoding="utf-8")
            )
        except (UnicodeDecodeError, OSError):
            report.warn(desc, f"{filename} exists but could not be read")
            continue
        lines = len(content.splitlines())
        if lines < min_lines:
            report.warn(
                desc,
                f"{filename} exists but only {lines} lines (expected >={min_lines})",
            )
        else:
            report.passed(desc, f"{filename} ({lines} lines)")

    # Check for AGENTS.md or CLAUDE.md (at least one)
    has_agents = (workspace / "AGENTS.md").exists()
    has_claude = (workspace / "CLAUDE.md").exists()
    if has_agents or has_claude:
        found = []
        if has_agents:
            found.append("AGENTS.md")
        if has_claude:
            found.append("CLAUDE.md")
        report.passed("Agent instructions", f"{' + '.join(found)} present")
    else:
        report.fail("Agent instructions", "neither AGENTS.md nor CLAUDE.md found")


def check_gptme_toml(workspace: Path, report: DoctorReport) -> None:
    """Check gptme.toml configuration."""
    toml_path = workspace / "gptme.toml"
    if not toml_path.exists():
        return  # Already reported in core_files

    try:
        config = tomlkit.loads(_read_config_text(toml_path))
    except Exception as e:
        report.fail("gptme.toml", f"could not parse TOML: {e}")
        return

    # Check for agent name
    agent_section = config.get("agent", {})
    name_val = agent_section.get("name") if agent_section else None
    if name_val:
        report.passed("Agent name", f"configured: {name_val}")
    else:
        report.warn("Agent name", "no [agent] name configured in gptme.toml")

    # Check for prompt config. The legacy flat form (top-level files/context_cmd)
    # is still loaded by ProjectConfig, so accept it too.
    prompt_section = config.get("prompt")
    if "prompt" in config:
        report.passed("Prompt config", "section present")
    elif "files" in config:
        report.passed("Prompt config", "legacy top-level files (consider [prompt])")
    else:
        report.warn("Prompt config", "no [prompt] section (auto-includes won't work)")

    # Match ProjectConfig's precedence: a [prompt] table disables flat settings,
    # even when the table is empty or has no context_cmd of its own.
    prompt_config = prompt_section if isinstance(prompt_section, dict) else config
    if "context_cmd" in prompt_config:
        report.passed("Context command", "configured")
    else:
        report.warn("Context command", "not configured (no dynamic context)")


def check_directories(workspace: Path, report: DoctorReport, fix: bool = False) -> None:
    """Check required directory structure."""
    required_dirs = [
        ("tasks", "Task directory"),
        ("journal", "Journal directory"),
        ("knowledge", "Knowledge base"),
        ("lessons", "Lessons directory"),
    ]
    optional_dirs = [
        ("people", "People directory"),
        ("skills", "Skills directory"),
        ("scripts", "Scripts directory"),
    ]

    for dirname, desc in required_dirs:
        path = workspace / dirname
        if path.is_dir():
            md_count = len(list(path.glob("*.md")))
            report.passed(desc, f"{dirname}/ ({md_count} .md files)")
        elif fix:
            try:
                path.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                report.fail(desc, f"{dirname}/ could not be created: {e.strerror}")
            else:
                report.passed(desc, f"{dirname}/ was missing, created it")
        else:
            report.fail(desc, f"{dirname}/ not found")

    for dirname, desc in optional_dirs:
        path = workspace / dirname
        if path.is_dir():
            report.passed(desc, f"{dirname}/ present")
        else:
            report.warn(desc, f"{dirname}/ not found (optional)")


def check_git(workspace: Path, report: DoctorReport) -> None:
    """Check git configuration."""
    git_dir = workspace / ".git"
    if not git_dir.exists():
        report.fail("Git repo", "not a git repository")
        return

    report.passed("Git repo", "initialized")

    # Check for remote
    try:
        result = subprocess.run(
            [GIT_CMD, "remote", "get-url", "origin"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            report.passed("Git remote", f"origin: {result.stdout.strip()}")
        else:
            report.warn("Git remote", "no 'origin' remote configured")
    except (subprocess.TimeoutExpired, FileNotFoundError):
        report.warn("Git remote", "could not check (git not available)")

    # Check for pre-commit hooks
    hooks_dir = workspace / ".git" / "hooks"
    pre_commit = hooks_dir / "pre-commit"
    if pre_commit.exists() and pre_commit.stat().st_size > 0:
        report.passed("Pre-commit hooks", "installed")
    else:
        report.warn(
            "Pre-commit hooks",
            "not installed (run: prek install or pre-commit install)",
        )


def check_tools(report: DoctorReport) -> None:
    """Check required tools are available."""
    required_tools = [
        ("gptme", "gptme agent framework"),
        ("git", "version control"),
        ("python3", "Python runtime"),
    ]
    optional_tools = [
        ("uv", "Python package manager"),
        ("gh", "GitHub CLI"),
        ("prek", "fast pre-commit runner"),
        ("pre-commit", "pre-commit hooks"),
    ]

    for tool, desc in required_tools:
        if shutil.which(tool):
            report.passed(desc, f"{tool} available")
        else:
            report.fail(desc, f"{tool} not found in PATH")

    for tool, desc in optional_tools:
        if shutil.which(tool):
            report.passed(desc, f"{tool} available")
        else:
            report.warn(desc, f"{tool} not found (optional)")


def check_python_env(workspace: Path, report: DoctorReport) -> None:
    """Check Python environment setup."""
    pyproject = workspace / "pyproject.toml"
    if pyproject.exists():
        report.passed("pyproject.toml", "present")
    else:
        report.warn("pyproject.toml", "not found (no Python project configuration)")
        return

    venv = workspace / ".venv"
    if venv.is_dir():
        report.passed("Virtual environment", ".venv/ present")
    else:
        report.warn("Virtual environment", ".venv/ not found (run: uv sync)")

    lockfile = workspace / "uv.lock"
    if lockfile.exists():
        report.passed("Lock file", "uv.lock present")
    else:
        lockfile_poetry = workspace / "poetry.lock"
        if lockfile_poetry.exists():
            report.passed("Lock file", "poetry.lock present")
        else:
            report.warn("Lock file", "no lock file found")


def check_submodules(workspace: Path, report: DoctorReport, fix: bool = False) -> None:
    """Check git submodules are initialized."""
    gitmodules = workspace / ".gitmodules"
    if not gitmodules.exists():
        return  # No submodules to check

    try:
        result = subprocess.run(
            [*git_inspect_cmd(), "submodule", "status"],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env=git_inspect_env(),
        )
        if result.returncode != 0:
            report.warn("Submodules", "could not check status")
            return

        uninitialized = []
        for line in result.stdout.strip().splitlines():
            if line.startswith("-"):
                # Uninitialized submodule
                parts = line.split()
                if len(parts) >= 2:
                    uninitialized.append(parts[1])

        if uninitialized:
            names = f"{len(uninitialized)} uninitialized: {', '.join(uninitialized)}"
            if not fix:
                report.warn("Submodules", names)
                return
            try:
                update = subprocess.run(
                    [GIT_CMD, "submodule", "update", "--init", "--recursive"],
                    cwd=workspace,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                report.warn("Submodules", f"{names} (download took over 60 s)")
                return
            if update.returncode == 0:
                report.passed("Submodules", f"initialized {', '.join(uninitialized)}")
            else:
                reason = (update.stderr.strip().splitlines() or ["git failed"])[-1]
                report.warn("Submodules", f"{names} (could not initialize: {reason})")
        else:
            report.passed("Submodules", "all initialized")

    except (subprocess.TimeoutExpired, FileNotFoundError):
        report.warn("Submodules", "could not check (git not available)")


def check_context_script(workspace: Path, report: DoctorReport) -> None:
    """Check context generation script exists and is executable."""
    # Check common locations
    candidates = [
        workspace / "scripts" / "context.sh",
        workspace / "scripts" / "context.py",
    ]

    for path in candidates:
        if path.exists():
            if path.stat().st_mode & 0o111:  # executable
                report.passed("Context script", f"{path.name} (executable)")
            else:
                report.warn("Context script", f"{path.name} exists but not executable")
            return

    report.warn("Context script", "no context script found in scripts/")


def check_lessons(workspace: Path, report: DoctorReport) -> None:
    """Check lesson system health: count, frontmatter validity, sizing."""
    # Collect lesson directories from gptme.toml or default
    lesson_dirs: list[Path] = []
    toml_path = workspace / "gptme.toml"

    if toml_path.exists():
        try:
            config = tomlkit.loads(_read_config_text(toml_path))
            configured_dirs = (
                config.get("lessons", {}).get("dirs") if config.get("lessons") else None
            )
            if configured_dirs:
                for d in configured_dirs:
                    p = workspace / d
                    if p.is_dir():
                        lesson_dirs.append(p)
        except Exception:
            pass

    # Default: workspace lessons/ directory
    default_lessons = workspace / "lessons"
    if default_lessons.is_dir() and default_lessons not in lesson_dirs:
        lesson_dirs.insert(0, default_lessons)

    if not lesson_dirs:
        report.warn("Lessons", f"no lesson directories found in {workspace}")
        return

    # Scan all lesson files (track seen files to avoid double-counting overlapping dirs)
    total = 0
    no_frontmatter = 0
    no_keywords = 0
    oversized = []
    parse_errors = []
    unreadable = []
    seen_files: set[Path] = set()

    for lesson_dir in lesson_dirs:
        for md_file in sorted(lesson_dir.rglob("*.md")):
            # Skip READMEs and already-counted files (overlapping dirs)
            if md_file.name.lower() == "readme.md":
                continue
            try:
                resolved = resolve_path(md_file)
            except OSError:  # e.g. a looping symlink
                # Key on the resolved parent so overlapping (even aliased) dirs
                # count it once
                key = resolve_path(md_file.parent) / md_file.name
                if key in seen_files:
                    continue
                seen_files.add(key)
                total += 1
                unreadable.append(md_file.name)
                continue
            if resolved in seen_files:
                continue
            seen_files.add(resolved)

            total += 1
            try:
                content = md_file.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                unreadable.append(md_file.name)
                continue

            line_count = len(content.splitlines())

            # Check frontmatter presence
            if not content.startswith("---"):
                no_frontmatter += 1
                continue

            # Check frontmatter validity
            parts = content.split("---", 2)
            if len(parts) < 3:
                no_frontmatter += 1
                continue

            if HAS_YAML:
                try:
                    fm = yaml.safe_load(parts[1])
                except (yaml.YAMLError, ValueError):
                    parse_errors.append(md_file.name)
                    continue

                if fm is not None:
                    if not isinstance(fm, dict):
                        parse_errors.append(md_file.name)
                        continue
                    # Check for keywords (lesson format) or name (skill format)
                    match_data = fm.get("match", {})
                    has_keywords = bool(
                        match_data.get("keywords")
                        if isinstance(match_data, dict)
                        else False
                    )
                    has_name = bool(fm.get("name"))
                    has_globs = bool(fm.get("globs"))
                    if not (has_keywords or has_name or has_globs):
                        no_keywords += 1
                else:
                    # Empty frontmatter (---\n---) has no matching config
                    no_keywords += 1

            # Check size (primary lessons should be <=100 lines)
            if line_count > 100:
                oversized.append(md_file.name)

    # Report results
    if total == 0:
        report.warn("Lessons", "lesson directories exist but contain no .md files")
        return

    # Build summary
    dirs_desc = ", ".join(d.name for d in lesson_dirs)
    report.passed(
        "Lessons", f"{total} lessons across {len(lesson_dirs)} dir(s) ({dirs_desc})"
    )

    if unreadable:
        report.warn(
            "Lesson files",
            f"{len(unreadable)} file(s) could not be read (broken link, no access, or not UTF-8): {', '.join(unreadable[:3])}",
        )

    if parse_errors:
        report.warn(
            "Lesson parse errors",
            f"{len(parse_errors)} file(s) with invalid frontmatter: {', '.join(parse_errors[:3])}",
        )

    if no_frontmatter:
        report.warn(
            "Lesson frontmatter",
            f"{no_frontmatter}/{total} lessons missing YAML frontmatter",
        )

    if no_keywords:
        report.warn(
            "Lesson matching",
            f"{no_keywords}/{total} lessons have no keywords, name, or globs (won't auto-match)",
        )

    if oversized:
        # Only warn if a significant portion is oversized
        report.warn(
            "Lesson sizing",
            f"{len(oversized)}/{total} lessons exceed 100 lines (target: <=100 for primaries)",
        )

    if not (unreadable or parse_errors or no_frontmatter or no_keywords or oversized):
        report.passed(
            "Lesson quality", "all lessons have valid frontmatter and matching config"
        )


def check_autonomous_run(workspace: Path, report: DoctorReport) -> None:
    """Check autonomous run infrastructure."""
    candidates = [
        workspace / "scripts" / "runs" / "autonomous" / "autonomous-run.sh",
        workspace / "scripts" / "run.sh",
        workspace / "run.sh",
    ]

    for path in candidates:
        if path.exists():
            if path.stat().st_mode & 0o111:
                report.passed(
                    "Run script", f"{path.relative_to(workspace)} (executable)"
                )
            else:
                report.warn(
                    "Run script",
                    f"{path.relative_to(workspace)} exists but not executable",
                )
            return

    report.warn("Run script", "no autonomous run script found")


def check_config_approval(workspace: Path, report: DoctorReport) -> None:
    """Warn when unattended runs would skip the workspace's own gptme.toml."""
    from ..config.project import get_project_config
    from ..config.trust import is_project_trusted, trust_source

    try:
        project = get_project_config(workspace)
    except Exception as e:
        report.warn("Config approval", f"could not read gptme.toml: {e}")
        return
    if project is None:
        return
    if is_project_trusted(trust_source(project), workspace, stored_only=True):
        report.passed("Config approval", "gptme.toml approved for unattended runs")
    else:
        report.warn(
            "Config approval",
            "gptme.toml not fully approved: scheduled runs skip the parts you "
            "haven't approved (context_cmd, MCP, plugins, env). Run `gptme` here "
            "once to approve it",
        )


def run_doctor(workspace: Path, fix: bool = False) -> DoctorReport:
    """Run all health checks on the workspace.

    Args:
        workspace: Path to the agent workspace root.
        fix: If True, attempt to fix simple issues automatically.

    Returns:
        DoctorReport with all check results.
    """
    report = DoctorReport()

    check_core_files(workspace, report)
    check_gptme_toml(workspace, report)
    check_directories(workspace, report, fix=fix)
    check_git(workspace, report)
    check_tools(report)
    check_python_env(workspace, report)
    check_submodules(workspace, report, fix=fix)
    check_lessons(workspace, report)
    check_context_script(workspace, report)
    check_config_approval(workspace, report)
    check_autonomous_run(workspace, report)

    return report
