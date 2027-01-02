"""
Minimal project scaffold for gptme.

Creates a lightweight project directory with gptme configuration,
basic agent instructions, and the standard directory structure.

Usage:
    gptme init                # Scaffold current directory
    gptme init my-project     # Create my-project/ with scaffold
    gptme init --interactive  # Prompt for project details
"""

import datetime
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

import click
import tomlkit

from ..util.git_cmd import GIT_CMD
from ..util.stdio import allow_unencodable_stdout

logger = logging.getLogger(__name__)

GPTME_TOML_TEMPLATE = """\
[agent]
name = {name}

[prompt]
files = [
  {readme},
  "AGENTS.md",
  {config}
]

[lessons]
dirs = ["lessons", "skills"]
"""

AGENTS_MD_TEMPLATE = """\
# Agent Instructions for {name}

This file defines how AI agents should work in this project.
It is auto-loaded by Claude Code and other agent runtimes.

## Project

{description}

## Core Rules

### 1. Absolute Paths

Use `git rev-parse --show-toplevel` for the repo root:

```bash
REPO_ROOT=$(git rev-parse --show-toplevel)
```

### 2. Conventional Commits

- `feat:` — new feature
- `fix:` — bug fix
- `docs:` — documentation
- `refactor:` — code restructuring
- `test:` — tests
- `chore:` — maintenance

### 3. Stage Files Explicitly

Use `git add <files>`, never `git add .` or `git commit -a`.

### 4. Tasks

Tasks live in `tasks/` with YAML frontmatter.
CLI: `gptodo status|show|edit`

### 5. Journal

Append-only logs in `journal/YYYY-MM-DD/`.
Never modify historical entries.

## Getting Started

```bash
gptme "help me understand this project"
```
"""

TASKS_README_TEMPLATE = """\
# Tasks

Tasks are managed using Markdown files with YAML frontmatter.
CLI: `gptodo` (task management CLI)

## Quick Reference

```bash
gptodo status              # Show all tasks
gptodo show <task-id>      # Task details
gptodo edit <task-id> --set state active
```

## State Machine

backlog → todo → active → ready_for_review → done

Also: waiting (blocked), cancelled, someday

## Template

```yaml
---
state: backlog
created: {date}
priority: medium
---
# Task Title

## Problem
What needs to be done.

## Verification
How to confirm it's done.
```
"""

README_TEMPLATE = """\
# {name}

{description}

## Getting Started

```bash
# Install gptme
pipx install gptme

# Start working
gptme "help me understand this project"
```

## Structure

| Directory | Purpose |
|-----------|---------|
| `tasks/` | Task files with YAML frontmatter |
| `journal/` | Append-only session logs |
| `knowledge/` | Long-term documentation |
"""


def _prompt_name(target: Path, default: str | None = None) -> str:
    """Prompt for project name."""
    from rich.prompt import Prompt

    return Prompt.ask("Project name", default=default or target.name)


def _prompt_description(default: str = "") -> str:
    """Prompt for project description."""
    from rich.prompt import Prompt

    return Prompt.ask(
        "Short description",
        default=default or "A gptme-powered project",
    )


def _confirm(message: str, default: bool = True) -> bool:
    """Ask for confirmation."""
    from rich.prompt import Confirm

    return Confirm.ask(message, default=default)


def _toml_string(value: str) -> str:
    """Render ``value`` as a quoted, correctly escaped TOML string."""
    return tomlkit.string(value).as_string()


def _render_gptme_toml(name: str, readme: str, config_path: str) -> str:
    """The scaffold's config, listing ``config_path`` as its own prompt file.

    Prompt files are looked up from the project root, so a config kept in
    ``.github/`` names itself there. Each value is quoted on its own, which keeps
    a project name that looks like a path from being rewritten.
    """
    return GPTME_TOML_TEMPLATE.format(
        name=_toml_string(name),
        readme=_toml_string(readme),
        config=_toml_string(config_path),
    )


def _find_obstacle(path: Path, *, target: Path) -> tuple[str, Path] | None:
    """First component of ``path`` below ``target`` that is no plain directory."""
    current = target
    for part in path.relative_to(target).parts:
        current = current / part
        # One lstat per component decides both the symlink and the junction
        # case. Checking ``is_symlink()`` first would need a second stat and
        # would leave the reparse-tag test looking conditional on it.
        try:
            component_stat = current.lstat()
        except FileNotFoundError:
            # The component does not exist yet, so it cannot be a link.
            continue
        if stat.S_ISLNK(component_stat.st_mode):
            return "symlink", current
        # Path.is_junction() only exists on Python 3.12+. lstat exposes this
        # tag on Windows on every supported Python, including 3.11.
        reparse_tag = getattr(component_stat, "st_reparse_tag", 0)
        if reparse_tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003):
            return "junction", current
        if not stat.S_ISDIR(component_stat.st_mode):
            return "file", current
    return None


def _create_directory(path: Path, *, target: Path) -> None:
    """Create scaffold directories without following existing directory links."""
    if obstacle := _find_obstacle(path, target=target):
        kind, found = obstacle
        if kind == "file":
            raise click.ClickException(f"Not a directory: {found}")
        raise click.ClickException(
            f"Refusing to write through {kind} directory: {found}"
        )
    path.mkdir(parents=True, exist_ok=True)


def _write_file_atomic(path: Path, content: str, *, newline: str | None = None) -> None:
    """Replace ``path`` with ``content`` without ever leaving it truncated.

    The contents are staged in a temporary file beside the destination, flushed
    to disk, and then renamed over it. An interrupt or crash before the rename
    leaves any previous file intact.
    """
    try:
        mode: int | None = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        mode = None
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # Create the staging file with the destination's mode up front, so a
        # 0600 file's replacement content is never readable under a wider mode.
        fd = os.open(
            staged,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o666 if mode is None else mode,
        )
        # Keep the creating descriptor: reopening a read-only staging file
        # would fail even though this descriptor is already writable.
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if mode is not None and hasattr(os, "chmod"):
            os.chmod(staged, mode)
        os.replace(staged, path)
    except BaseException:
        try:
            staged.unlink()
        except FileNotFoundError:
            pass
        raise


def _existing_readme(target: Path) -> str | None:
    """Name of an existing plain-text README, in any case."""
    text_suffixes = {"", ".md", ".markdown", ".rst", ".txt", ".adoc", ".org"}
    names = sorted(
        p.name
        for p in target.iterdir()
        if p.stem.lower() == "readme"
        and p.suffix.lower() in text_suffixes
        and p.is_file()
    )
    markdown = (n for n in names if n.lower() == "readme.md")
    return next(markdown, next(iter(names), None))


def _create_file(
    path: Path, content: str, *, target: Path, overwrite: bool = True
) -> None:
    """Create a file with given content, or keep the one that is there."""
    if not overwrite:
        # lexists: a dangling symlink is the user's too, and must not be written through.
        if os.path.lexists(path):
            click.echo(f"  Kept {path.relative_to(target)} (already exists)")
            return
        if obstacle := _find_obstacle(path.parent, target=target):
            kind, found = obstacle
            click.echo(
                f"  Skipped {path.relative_to(target)} "
                f"({found.relative_to(target)} is a {kind})"
            )
            return
    _create_directory(path.parent, target=target)
    if path.is_symlink():
        # Replace the link itself: writing through it would overwrite the
        # link's target, which may be another project file or outside the project.
        logger.warning("Replacing existing symlink: %s", path)
        path.unlink()
    elif path.exists():
        logger.warning("Overwriting existing file: %s", path)
    _write_file_atomic(path, content)
    click.echo(f"  Created {path.relative_to(target)}")


def _scaffold_project(
    target: Path,
    name: str,
    description: str,
    *,
    with_tasks: bool = True,
    with_journal: bool = True,
    with_knowledge: bool = True,
    with_ci: bool = False,
    with_makefile: bool = False,
    with_lessons: bool = False,
    with_skills: bool = False,
    template_repo: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Create the project scaffold.

    Args:
        target: Target directory.
        name: Project name.
        description: Short description.
        with_tasks: Create tasks/ directory.
        with_journal: Create journal/ directory.
        with_knowledge: Create knowledge/ directory.
        with_ci: Create GitHub Actions workflow.
        with_makefile: Create Makefile.
        with_lessons: Create lessons/ directory.
        with_skills: Create skills/ directory.
        template_repo: Custom template repository (org/repo).
        overwrite: Replace existing files instead of keeping them.

    Returns:
        Path to the created project.
    """
    target = target.resolve()

    if template_repo:
        return _scaffold_from_template(target, name, description, template_repo)

    # Create directories
    dirs = []
    if with_tasks:
        dirs.append("tasks")
    if with_journal:
        dirs.append("journal")
    if with_knowledge:
        dirs.append("knowledge")
    if with_lessons:
        dirs.append("lessons")
    if with_skills:
        dirs.append("skills")

    if with_ci:
        dirs.append(".github/workflows")

    for subdir in dirs:
        if subdir in ("tasks", ".github/workflows"):
            # Without overwrite, a link or file in the way is kept as it is.
            if overwrite or not _find_obstacle(target / subdir, target=target):
                _create_directory(target / subdir, target=target)
        elif overwrite or not os.path.lexists(target / subdir):
            # These directories receive no scaffold files. Existing directory
            # links are safe to leave in place; only write paths need guarding.
            (target / subdir).mkdir(parents=True, exist_ok=True)

    # Project files. A project with a README.rst keeps it as its only README.
    readme = _existing_readme(target) or "README.md"
    github_toml = target / ".github" / "gptme.toml"
    if github_toml.is_file() and not (target / "gptme.toml").exists():
        # gptme reads this one only while there is none in the root, so a root
        # file would shadow the project's config instead of replacing it.
        _create_file(
            github_toml,
            _render_gptme_toml(name, readme, ".github/gptme.toml"),
            target=target,
            # A linked .github is shared with other projects: keep its config.
            overwrite=overwrite
            and not _find_obstacle(github_toml.parent, target=target),
        )
    else:
        _create_file(
            target / "gptme.toml",
            _render_gptme_toml(name, readme, "gptme.toml"),
            target=target,
            overwrite=overwrite,
        )
    _create_file(
        target / "AGENTS.md",
        AGENTS_MD_TEMPLATE.format(name=name, description=description),
        target=target,
        overwrite=overwrite,
    )
    _create_file(
        target / readme,
        README_TEMPLATE.format(name=name, description=description),
        target=target,
        # The template is Markdown: never write it into a README.rst.
        overwrite=overwrite and Path(readme).suffix.lower() == ".md",
    )
    if with_tasks:
        _create_file(
            target / "tasks" / "README.md",
            TASKS_README_TEMPLATE.format(
                date=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
            ),
            target=target,
            overwrite=overwrite,
        )

    # Symlink CLAUDE.md -> AGENTS.md
    agents_path = target / "AGENTS.md"
    claude_path = target / "CLAUDE.md"
    if overwrite and claude_path.is_symlink() and not claude_path.exists():
        # Dangling link: replace the link itself (never write through it, the
        # target may be outside the project) so CLAUDE.md is readable again.
        logger.warning("Replacing dangling symlink: %s", claude_path)
        claude_path.unlink()
    if os.path.lexists(claude_path):
        reason = (
            "dangling symlink"
            if claude_path.is_symlink() and not claude_path.exists()
            else "already exists"
        )
        click.echo(f"  Kept {claude_path.name} ({reason})")
    else:
        try:
            claude_path.symlink_to("AGENTS.md")
            click.echo(f"  Created {claude_path.name} -> AGENTS.md")
        except OSError:
            # Symlinks may fail on some platforms; copy instead
            claude_path.write_text(
                agents_path.read_text(encoding="utf-8"), encoding="utf-8"
            )
            click.echo(f"  Created {claude_path.name} (copy)")

    # Optional: GitHub Actions CI
    if with_ci:
        ci_dir = target / ".github" / "workflows"
        ci_file = ci_dir / "test.yml"
        ci_content = """\
name: Test

on:
  push:
    branches: [master, main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v4
    - uses: actions/setup-python@v5
      with:
        python-version: "3.12"
    - name: Check gptme works
      run: |
        pip install gptme
        gptme --version
"""
        _create_file(ci_file, ci_content, target=target, overwrite=overwrite)

    # Optional: Makefile
    if with_makefile:
        makefile_content = """\
.PHONY: test typecheck format

test:
\tgptme --version

format:
\truff format .

typecheck:
\tmypy .
"""
        _create_file(
            target / "Makefile", makefile_content, target=target, overwrite=overwrite
        )

    return target


def _is_junction_stat(st: os.stat_result) -> bool:
    return getattr(st, "st_reparse_tag", 0) == getattr(
        stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003
    )


def _preflight_template_tree(src: Path, dst: Path) -> None:
    """Raise the copy's predictable refusals before anything is replaced.

    Walks the template with the same rules as :func:`_copy_template_entries`:
    a junction at a destination path, or an existing directory where the
    template has a file, is refused. Without this, an earlier entry could be
    replaced before a later one is refused, leaving a half-applied template.
    """
    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        if entry.name == ".git":
            continue
        out = dst / entry.name
        try:
            out_stat = out.lstat()
        except FileNotFoundError:
            continue  # Nothing there yet, so nothing below can conflict.
        if _is_junction_stat(out_stat):
            raise click.ClickException(
                f"Refusing to write through junction directory: {out}"
            )
        if entry.is_dir() and not entry.is_symlink():
            if stat.S_ISDIR(out_stat.st_mode):
                _preflight_template_tree(entry, out)
            # A file or symlink in the way is swapped out whole; no conflict.
        elif stat.S_ISDIR(out_stat.st_mode):
            raise click.ClickException(
                f"Refusing to replace existing directory with template file: {out}"
            )


def _copy_template_tree(src: Path, dst: Path) -> None:
    """Copy a cloned template into ``dst``, skipping ``.git``.

    Existing destination files are replaced rather than written through,
    so a symlink in the target is never followed. Junctions and replacing
    existing directories with non-directory template entries are rejected,
    and those refusals happen before any destination file is replaced.
    """
    _create_directory(dst, target=dst.parent)
    _preflight_template_tree(src, dst)
    _copy_template_entries(src, dst)


def _copy_template_entries(src: Path, dst: Path) -> None:
    """Recursive worker for :func:`_copy_template_tree` (no preflight)."""
    _create_directory(dst, target=dst.parent)
    # A hard kill between moving an original aside and swapping in the new
    # subtree leaves the original only in a hidden copy folder. Point at it
    # rather than leaving it there silently.
    for copy_dir in sorted(dst.glob(".gptme-init-copy-*")):
        leftover = copy_dir / "old"
        if os.path.lexists(leftover):
            click.echo(
                f"Original from an interrupted earlier run preserved at {leftover}",
                err=True,
            )
    for entry in src.iterdir():
        if entry.name == ".git":
            continue
        out = dst / entry.name
        try:
            out_stat = out.lstat()
        except FileNotFoundError:
            out_stat = None
        if out_stat is not None and _is_junction_stat(out_stat):
            raise click.ClickException(
                f"Refusing to write through junction directory: {out}"
            )
        if entry.is_dir() and not entry.is_symlink():
            if out_stat is None or stat.S_ISDIR(out_stat.st_mode):
                _copy_template_entries(entry, out)
                continue
            # A file or symlink is in the way. Build the subtree beside it and
            # only then swap it in, so a failed copy leaves the original file.
            tmp_dir = Path(tempfile.mkdtemp(dir=dst, prefix=".gptme-init-copy-"))
            aside = tmp_dir / "old"
            installed = False
            try:
                built = tmp_dir / "new"
                _copy_template_entries(entry, built)
                os.replace(out, aside)
                try:
                    os.replace(built, out)
                    installed = True
                except BaseException:
                    # KeyboardInterrupt/SystemExit need the same rollback as
                    # filesystem errors; re-raise after restoring the original.
                    os.replace(aside, out)
                    raise
            finally:
                if not installed and os.path.lexists(aside):
                    # Rollback failed (or was interrupted). Never clean up the
                    # only surviving original, including a dangling symlink.
                    click.echo(f"Original preserved at {aside}", err=True)
                else:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            continue
        if out_stat is not None:
            if stat.S_ISDIR(out_stat.st_mode):
                raise click.ClickException(
                    f"Refusing to replace existing directory with template file: {out}"
                )
        # Copy beside the destination first, then atomically replace it. This
        # keeps the original file intact if the copy fails, and never writes
        # through an existing symlink or FIFO at the destination.
        tmp_dir = Path(tempfile.mkdtemp(dir=dst, prefix=".gptme-init-copy-"))
        try:
            tmp_path = tmp_dir / entry.name
            shutil.copy2(entry, tmp_path, follow_symlinks=False)
            os.replace(tmp_path, out)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _scaffold_from_template(
    target: Path, name: str, description: str, template_repo: str
) -> Path:
    """Create project from a custom template repository."""
    template_url = f"https://github.com/{template_repo}.git"

    # Clone into a fresh temporary directory, then copy into the target.
    # git/gh refuse to clone into a non-empty directory, which made
    # ``--force`` unusable with ``--template``, and cloning in place would
    # also mean deleting the target's own ``.git`` afterwards.
    with tempfile.TemporaryDirectory(prefix="gptme-init-") as tmp:
        clone_dir = Path(tmp) / "template"

        # Check if gh is available
        has_gh = shutil.which("gh") is not None

        if has_gh:
            click.echo(f"  Cloning template from {template_repo}...")
            result = subprocess.run(
                ["gh", "repo", "clone", template_repo, str(clone_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
        else:
            click.echo(f"  Cloning template from {template_url}...")
            result = subprocess.run(
                [GIT_CMD, "clone", template_url, str(clone_dir)],
                capture_output=True,
                text=True,
                check=False,
            )

        if result.returncode != 0:
            raise click.ClickException(
                f"Failed to clone template: {result.stderr.strip()}"
            )

        # Only regular files supplied by the template may be personalized.
        # Existing user files and template symlinks must never be written through.
        personalize = {
            filename
            for filename in ("gptme.toml", "README.md", "AGENTS.md")
            if (clone_dir / filename).is_file()
            and not (clone_dir / filename).is_symlink()
        }
        # Copy without the template's git history to start fresh
        _copy_template_tree(clone_dir, target)

    # Apply user-supplied name/description to standard template files
    toml_path = target / "gptme.toml"
    if "gptme.toml" in personalize and not toml_path.is_symlink():
        with toml_path.open(encoding="utf-8", newline="") as f:
            content = f.read()
        content = re.sub(
            r'^(name\s*=\s*)"[^"]*"',
            lambda m: m.group(1) + _toml_string(name),
            content,
            count=1,
            flags=re.MULTILINE,
        )
        _write_file_atomic(toml_path, content, newline="")

    for md_path in (target / "README.md", target / "AGENTS.md"):
        if md_path.name in personalize and not md_path.is_symlink():
            with md_path.open(encoding="utf-8", newline="") as f:
                content = f.read()
            first = re.match(r"([^\r\n]*)(\r\n|\n|\r)?", content)
            assert first is not None  # the pattern matches any string
            if first.group(1).startswith("# "):
                ending = first.group(2) or ""
                rest = content[first.end() :]
                _write_file_atomic(md_path, f"# {name}{ending}{rest}", newline="")

    click.echo(f"  Created from template {template_repo}")
    return target


@click.command(
    name="init",
    help="Create a gptme project, or add what is missing to an existing one.",
    context_settings={"auto_envvar_prefix": "GPTME"},
)
@click.argument(
    "path",
    type=click.Path(path_type=Path),
    required=False,
    default=None,
)
@click.option(
    "--interactive",
    "-i",
    is_flag=True,
    help="Prompt for project details interactively.",
)
@click.option(
    "--template",
    "-t",
    "template_repo",
    type=str,
    default=None,
    help="Custom template repository (org/repo). Not with --ci/--makefile/--lessons/--skills.",
)
@click.option(
    "--name",
    "-n",
    type=str,
    default=None,
    help="Project name (default: directory basename).",
)
@click.option(
    "--description",
    "-d",
    type=str,
    default="",
    help="Short project description.",
)
@click.option(
    "--ci",
    is_flag=True,
    help="Include GitHub Actions CI workflow.",
)
@click.option(
    "--makefile",
    is_flag=True,
    help="Include a Makefile.",
)
@click.option(
    "--lessons",
    is_flag=True,
    help="Include lessons/ directory.",
)
@click.option(
    "--skills",
    is_flag=True,
    help="Include skills/ directory.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Overwrite existing files instead of keeping them.",
)
def main(
    path: Path | None,
    interactive: bool,
    template_repo: str | None,
    name: str | None,
    description: str,
    ci: bool,
    makefile: bool,
    lessons: bool,
    skills: bool,
    force: bool,
):
    """Create a new gptme project scaffold.

    Creates a minimal project structure with gptme configuration,
    agent instructions, and standard directories. In an existing project,
    only what is missing is added.

    Examples:

        \b
        gptme init my-project          # Create in subdirectory
        gptme init                     # Scaffold current directory
        gptme init --interactive       # Interactive prompts
        gptme init --template gptme/gptme-agent-template my-agent
    """
    allow_unencodable_stdout()
    # A template is copied as it is, so these options would be ignored.
    extras = {
        "--ci": ci,
        "--makefile": makefile,
        "--lessons": lessons,
        "--skills": skills,
    }
    ignored = [flag for flag, enabled in extras.items() if enabled]
    if template_repo and ignored:
        raise click.UsageError(
            f"--template cannot be combined with {', '.join(ignored)}"
        )

    # Resolve target directory
    if path is not None:
        target = path.expanduser().resolve()
    else:
        target = Path.cwd().resolve()

    # Interactive mode
    if interactive:
        name = _prompt_name(target=target, default=name)
        description = _prompt_description(description)
        if not template_repo:
            ci = _confirm("Include GitHub Actions CI workflow?", default=ci)
            makefile = _confirm("Include Makefile?", default=makefile)
            lessons = _confirm("Include lessons/ directory?", default=lessons)
            skills = _confirm("Include skills/ directory?", default=skills)
    else:
        name = name or target.name
        description = description or f"{name} — a gptme-powered project"

    # Check if target exists
    try:
        target_exists = target.exists()
        if target_exists and not target.is_dir():
            raise click.ClickException(
                f"Target {target} exists and is not a directory."
            )
        # A fresh `git init` leaves only .git, which init never writes to.
        target_is_nonempty = target_exists and any(
            p.name != ".git" for p in target.iterdir()
        )
    except OSError as e:
        raise click.ClickException(f"Cannot inspect {target}: {e.strerror or e}") from e
    # Protect even an empty home (or one containing only .git).
    # expanduser: Path.home() raises for a user without a home directory.
    if not force and target == Path(os.path.expanduser("~")).resolve():
        raise click.ClickException(
            f"{target} is your home directory. Run `gptme init my-project` "
            "to create a project in a new directory."
        )
    if target_is_nonempty and force:
        click.echo(f"Overwriting files in {target}...")
    elif target_is_nonempty:
        if template_repo:
            raise click.ClickException(
                f"Target directory {target} already exists and is not empty. "
                "Use --force to overwrite the files that are also in the template."
            )
        click.echo(f"Adding missing project files to {target}...")
    else:
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise click.ClickException(
                f"Cannot create {target}: {e.strerror or e}"
            ) from e
        click.echo(f"Creating project in {target}...")

    if template_repo and "/" not in template_repo:
        # Allow bare repo name -> gptme/org convention
        template_repo = f"gptme/{template_repo}"

    try:
        _scaffold_project(
            target,
            name=name,
            description=description,
            with_ci=ci,
            with_makefile=makefile,
            with_lessons=lessons,
            with_skills=skills,
            template_repo=template_repo,
            overwrite=force,
        )
    except Exception as e:
        raise click.ClickException(str(e)) from e

    click.echo()
    click.echo(f"✅ Initialized {name} in {target}")
    click.echo()
    click.echo("Next steps:")
    click.echo(f"  cd {target}")
    click.echo("  gptme 'help me understand this project'")
