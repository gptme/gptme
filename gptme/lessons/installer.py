"""Skill installer for gptme marketplace.

Supports installing skills from:
- Git URLs (cloned to user skills directory)
- Local paths (copied to user skills directory)
- Registry names (resolved from gptme-contrib index)
"""

import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..dirs import get_config_dir
from ..util.frontmatter_yaml import load_frontmatter_yaml
from ..util.git_cmd import GIT_CMD
from ..util.install import _shell_join

logger = logging.getLogger(__name__)

# Default registry: gptme-contrib GitHub repo
DEFAULT_REGISTRY_REPO = "https://github.com/gptme/gptme-contrib.git"
DEFAULT_REGISTRY_SKILLS_PATH = "skills"

# Where user-installed skills live
SKILLS_DIR_NAME = "skills"
MANIFEST_FILE = "installed-skills.yaml"


@dataclass
class InstalledSkill:
    """Record of an installed skill."""

    name: str
    version: str
    source: str  # git URL, local path, or "registry"
    install_path: str
    installed_at: str = ""


@dataclass
class SkillManifest:
    """Tracks all installed skills."""

    skills: dict[str, InstalledSkill] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Save manifest to YAML file atomically.

        Requires a writable parent and a replaceable target. For containers,
        mount the config directory rather than the individual manifest file.
        """
        data = {
            "version": "1",
            "skills": {
                name: {
                    "name": skill.name,
                    "version": skill.version,
                    "source": skill.source,
                    "install_path": skill.install_path,
                    "installed_at": skill.installed_at,
                }
                for name, skill in self.skills.items()
            },
        }
        target_path = Path(os.path.realpath(path))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        content = yaml.dump(data, default_flow_style=False)
        existing_mode = (
            stat.S_IMODE(target_path.stat().st_mode) if target_path.exists() else None
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            dir=target_path.parent,
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            if existing_mode is not None:
                os.chmod(tmp_path, existing_mode)
            os.replace(tmp_path, target_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> "SkillManifest":
        """Load manifest from YAML file."""
        if not path.exists():
            return cls()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not data or "skills" not in data:
                return cls()
            manifest = cls()
            for name, skill_data in data["skills"].items():
                manifest.skills[name] = InstalledSkill(**skill_data)
            return manifest
        except Exception as e:
            logger.warning(f"Failed to load manifest: {e}")
            return cls()


def get_skills_dir() -> Path:
    """Get the user skills installation directory."""
    return get_config_dir() / SKILLS_DIR_NAME


def get_manifest_path() -> Path:
    """Get the path to the installed skills manifest."""
    return get_config_dir() / MANIFEST_FILE


def get_manifest() -> SkillManifest:
    """Load the current skill manifest."""
    return SkillManifest.load(get_manifest_path())


def _parse_skill_frontmatter(skill_md: Path) -> dict:
    """Parse SKILL.md frontmatter to extract metadata."""
    # Match the lesson parser: a UTF-8 BOM must not hide the frontmatter fence.
    content = skill_md.read_text(encoding="utf-8").removeprefix("\ufeff")
    if not content.startswith("---"):
        return {}

    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}

    try:
        data = load_frontmatter_yaml(parts[1])
        return data if isinstance(data, dict) else {}
    except (yaml.YAMLError, ValueError):
        return {}


def _set_skill_name(skill_md: Path, metadata_path: Path, name: str) -> Path:
    """Write ``name`` into the frontmatter of a staged SKILL.md.

    Skills are listed and looked up by this field, not by their directory.
    Returns the path to read its metadata from: ``metadata_path`` if there was
    nothing to change. Raises ValueError if the field can't be edited in place.
    """
    fm = _parse_skill_frontmatter(metadata_path)
    if not isinstance(fm.get("name"), str) or fm["name"] == name:
        return metadata_path  # validation reports a missing or malformed name
    head, frontmatter, body = metadata_path.read_bytes().decode("utf-8").split("---", 2)
    field = f"name: {json.dumps(name, ensure_ascii=False)}"
    edited = re.sub(
        r"""^(["']?)name\1[ \t]*:[^\r\n]*(?:\r?\n[ \t]+[^\r\n]*)*""",
        lambda _: field,
        frontmatter,
        count=1,
        flags=re.MULTILINE,
    )
    mode = stat.S_IMODE(metadata_path.stat().st_mode)
    # SKILL.md can be a link to the user's own file: replace it, don't write to it.
    skill_md.unlink()
    skill_md.write_bytes(f"{head}---{edited}---{body}".encode())
    skill_md.chmod(mode)
    if _parse_skill_frontmatter(skill_md) != {**fm, "name": name}:
        raise ValueError(f"Can't set the name '{name}' in {skill_md.name}")
    return skill_md


def _sanitize_skill_name(name: str) -> str:
    """Sanitize a skill name to prevent path traversal attacks.

    Strips directory components (e.g. '../../evil') leaving only the
    final path component so names cannot escape the skills directory.
    Note: Path('..').name returns '..' unchanged, so we handle that explicitly.
    """
    safe = Path(name).name
    # Path(".").name → ".", Path("..").name → ".." — must reject these
    if safe in ("", ".", ".."):
        return "unnamed-skill"
    return safe


def _find_skill_md(directory: Path) -> Path | None:
    """Find SKILL.md in a directory (case-insensitive)."""
    if not directory.is_dir():
        return None
    for f in directory.iterdir():
        if f.name.lower() == "skill.md":
            return f
    return None


def _resolve_registry_skill(name: str) -> str | None:
    """Resolve a skill name to a git URL + path using the registry.

    Checks gptme-contrib for a matching skill directory.
    Returns the clone URL if found, None otherwise.
    """
    # Validate name is a reasonable skill identifier before constructing a URL.
    # This makes the None branch reachable (preventing a 60-second git clone
    # timeout on typos) and ensures the resolved URL is safe.
    safe = _sanitize_skill_name(name)
    if not safe or not re.match(r"^[a-zA-Z0-9][a-zA-Z0-9\-_]*$", safe):
        return None
    # Skills in gptme-contrib follow the convention: skills/<name>/
    # In the future this could query a remote index.json.
    return f"{DEFAULT_REGISTRY_REPO}#skills/{safe}"


def _is_git_url(source: str) -> bool:
    """Check if source looks like a git URL."""
    return source.startswith(("https://", "git@", "ssh://", "git://"))


def _clone_skill_from_git(url: str, skill_path: str | None, tmp: Path) -> Path | None:
    """Clone a git repository into ``tmp`` and return the skill source directory.

    The caller owns ``tmp`` and publishes the returned directory through the
    staged local install, so nothing in the skills directory is touched here.

    Args:
        url: Git repository URL
        skill_path: Optional path within the repo to the skill directory
        tmp: Scratch directory to clone into (must not exist)

    Returns:
        Path to the skill directory inside the clone, or None on failure
    """
    # Only a #path install restricts the checkout; a whole-repo skill needs
    # every subdirectory (cone-mode --sparse checks out top-level files only).
    if skill_path and os.path.normpath(skill_path) == ".":
        skill_path = None  # '#.' (or 'a/..') selects the repository root
    sparse = ["--sparse"] if skill_path else []
    try:
        subprocess.run(
            [
                GIT_CMD,
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                *sparse,
                "--",
                url,
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.CalledProcessError as e:
        logger.error(f"Git clone failed: {e.stderr}")
        return None
    except subprocess.TimeoutExpired:
        logger.error("Git clone timed out after 60 seconds")
        return None
    except FileNotFoundError:
        logger.error("git command not found")
        return None

    if skill_path:
        for args, failure in (
            (["set", "--", skill_path], "Sparse checkout failed, using full clone"),
            (["disable"], "Disabling sparse checkout failed"),
        ):
            try:
                subprocess.run(
                    [GIT_CMD, "sparse-checkout", *args],
                    cwd=tmp,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                break
            except subprocess.CalledProcessError as e:
                logger.warning(f"{failure}: {e.stderr}")
            except subprocess.TimeoutExpired:
                logger.warning(f"{failure}: timed out")
        else:
            # Neither a sparse nor a full checkout is known to be complete.
            logger.error("Could not check out the skill path")
            return None
        source_dir = tmp / skill_path
    else:
        source_dir = tmp
    # Check containment before looking for or reading any metadata.
    if not source_dir.is_dir() or not source_dir.resolve().is_relative_to(
        tmp.resolve()
    ):
        logger.error(f"Skill path not found in repository: {skill_path}")
        return None
    if not _copy_shared_skill_md(tmp, source_dir):
        return None
    if source_dir.resolve() == tmp.resolve():
        # Repository metadata is not part of the skill.
        try:
            shutil.rmtree(tmp / ".git")
        except OSError as e:
            logger.error(f"Could not drop .git from clone: {e}")
            return None

    return source_dir


def _copy_shared_skill_md(tmp: Path, source_dir: Path) -> bool:
    """Normalize every metadata candidate before later directory scans select one."""
    candidates = [p for p in source_dir.iterdir() if p.name.lower() == "skill.md"]
    if not all(_copy_skill_md_link(tmp, source_dir, path) for path in candidates):
        return False
    # Discovery scans every case variant, so they must contain the same skill,
    # including its instructions, regardless of which one validation selects.
    if len(candidates) > 1:
        try:
            content = candidates[0].read_bytes()
            if any(path.read_bytes() != content for path in candidates[1:]):
                logger.error("Conflicting SKILL.md filename variants")
                return False
        except OSError as e:
            logger.error(f"Could not compare SKILL.md filename variants: {e}")
            return False
    return True


def _copy_skill_md_link(tmp: Path, source_dir: Path, skill_md: Path) -> bool:
    """Replace a SKILL.md link to a file elsewhere in the clone with a copy.

    The skill is published without the rest of the checkout, so such a link
    would dangle. Reject metadata links outside the clone or into .git before
    reading them. Non-metadata links are handled when the skill is staged.
    """
    if not skill_md.is_symlink():
        return True
    root = tmp.resolve()
    try:
        target = skill_md.resolve()
        if not target.is_relative_to(root) or target.is_relative_to(root / ".git"):
            logger.error(f"{skill_md.name} resolves outside the clone or into .git")
            return False
        if target.is_relative_to(source_dir.resolve()):
            if not target.is_file():
                logger.error(f"{skill_md.name} does not resolve to a regular file")
                return False
            # Anchor the link inside the skill, not to its checkout name or
            # location. Both frontmatter and --name can rename it on install.
            relative = target.relative_to(source_dir.resolve())
            skill_md.unlink()
            skill_md.symlink_to(relative)
            return True
        if not target.exists() and target.parent != root:
            # Outside the sparse cone: check out the directory holding it.
            subprocess.run(
                [
                    GIT_CMD,
                    "sparse-checkout",
                    "add",
                    "--",
                    target.parent.relative_to(root).as_posix(),
                ],
                cwd=tmp,
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
        # The checkout may have replaced the target with a link; re-resolve it
        # and only read a regular file that is still inside the clone.
        real = target.resolve()
        if (
            not real.is_relative_to(root)
            or real.is_relative_to(root / ".git")
            or not real.is_file()
        ):
            logger.error(
                f"Shared {skill_md.name} resolves outside the clone or is not a file"
            )
            return False
        content = real.read_bytes()
        skill_md.unlink()
        skill_md.write_bytes(content)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        logger.error(f"Could not copy shared {skill_md.name}: {e}")
        return False
    return True


def _staged_metadata_path(path: Path, dest: Path, staged: Path) -> Path:
    """Resolve metadata links against the future tree without publishing it."""
    # Walk components rather than normalizing '..' before symlink traversal.
    pending = list(path.absolute().parts[1:])
    current = Path(path.anchor)
    links = 0
    dest = dest.parent.resolve() / dest.name
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            current = current.parent
            continue
        current /= part
        physical = (
            staged / current.relative_to(dest)
            if current.is_relative_to(dest)
            else current
        )
        if physical.is_symlink():
            links += 1
            if links > 40:
                raise OSError("Too many symbolic links in skill metadata")
            # Path.readlink() normalizes away trailing '/' and '/.', which
            # require the preceding component to be a directory on disk.
            target = os.readlink(physical)
            if os.altsep:
                target = target.replace(os.altsep, os.sep)
            target_path = Path(target)
            current = (
                Path(target_path.anchor)
                if target_path.is_absolute()
                else current.parent
            )
            pending = target[len(target_path.anchor) :].split(os.sep) + pending
        elif pending and not physical.is_dir():
            raise OSError(
                f"Skill metadata path component is not a directory: {current}"
            )
    return (
        staged / current.relative_to(dest) if current.is_relative_to(dest) else current
    )


def _drop_escaping_links(staged: Path, dest: Path) -> None:
    """Remove links that would leave the skill once it is published at ``dest``.

    Links are resolved against the final location, not the checkout: a relative
    link can stay inside the clone and still point elsewhere after publication.
    """
    escaping: list[Path] = []
    for root, dirs, files in os.walk(staged, followlinks=False):
        for entry in (Path(root) / n for n in (*dirs, *files)):
            if not entry.is_symlink():
                continue
            relative = entry.relative_to(staged)
            try:
                resolved = _staged_metadata_path(dest / relative, dest, staged)
            except OSError:
                # A loop or a path through a missing component: unusable anyway.
                escaping.append(entry)
                continue
            if not resolved.is_relative_to(staged):
                escaping.append(entry)
    for entry in escaping:
        logger.warning(
            f"Dropping link that leaves the skill: {entry.relative_to(staged)}"
        )
        entry.unlink()


def _install_local_skill(
    source: str,
    local_path: Path,
    name: str | None,
    force: bool,
    manifest: SkillManifest,
    *,
    drop_escaping_links: bool = False,
) -> tuple[bool, str]:
    """Stage local replacements before publishing either the tree or manifest.

    ``drop_escaping_links`` is for fetched skills. A local source is the user's
    own tree, whose links out of the skill are kept as they are.

    Rollback covers ordinary filesystem errors, not concurrent installers or
    process/power loss. If rollback itself fails, keep the backup for recovery
    and report its location rather than deleting the last good installation.
    """
    from datetime import datetime, timezone

    if local_path.is_file() and local_path.name.lower() == "skill.md":
        local_path = local_path.parent
    skill_md = _find_skill_md(local_path)
    if not skill_md:
        return False, f"No SKILL.md found in {local_path}"

    try:
        fm = _parse_skill_frontmatter(skill_md) if not name else {}
    except OSError as exc:
        return False, f"Failed to read skill metadata: {exc}"
    raw_name = name or fm.get("name") or local_path.name
    if not isinstance(raw_name, str):
        return False, "Skill name must be a string"
    skill_name = _sanitize_skill_name(raw_name)
    skills_dir = get_skills_dir()
    dest = skills_dir / skill_name
    # Publication renames the entry, not its symlink target. Check both views.
    for target in (skills_dir.resolve() / skill_name, dest.resolve()):
        if (
            local_path == target
            or local_path.is_relative_to(target)
            or target.is_relative_to(local_path)
        ):
            return (
                False,
                f"Skill source and destination overlap: {local_path} and {dest}",
            )
    if (dest.exists() or dest.is_symlink()) and not force:
        return (
            False,
            f"Skill '{skill_name}' already installed. Use --force to overwrite.",
        )

    # Stage each artifact on its publication filesystem: skills/ may be a mount
    # or symlink to another device. Hidden directories are excluded by discovery.
    staging: Path | None = None
    manifest_staging: Path | None = None
    staged: Path | None = None
    backup: Path | None = None
    published = False
    preserve_backup = False
    try:
        staging = Path(tempfile.mkdtemp(prefix=".skill-install-", dir=skills_dir))
        copied = staging / "new"
        backup = staging / "old"
        # Publish to the symlink's target: replacing the link itself would turn
        # a manifest kept elsewhere (dotfiles, a persistent volume) into a local
        # file. realpath() also accepts a target that does not exist yet.
        manifest_path = Path(os.path.realpath(get_manifest_path()))
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_staging = Path(
            tempfile.mkdtemp(prefix=".skill-manifest-", dir=manifest_path.parent)
        )
        shutil.copytree(local_path, copied, symlinks=True)
        # Keep the copied tree private during validation. Metadata resolution
        # projects links onto its final path without publishing or rewriting them.
        tree_mode = stat.S_IMODE(copied.stat().st_mode)
        copied.chmod(0o700)
        staged = Path(tempfile.mkdtemp(prefix=".skill-new-", dir=skills_dir))
        staged.rmdir()
        copied.rename(staged)
        if drop_escaping_links:
            _drop_escaping_links(staged, dest)
        staged_md = _find_skill_md(staged)
        if staged_md is None:
            return False, "Skill validation failed:\nMissing SKILL.md file"
        metadata_path = _staged_metadata_path(dest / staged_md.name, dest, staged)
        if name:
            # Discovery reads every spelling of SKILL.md, so rename each of them.
            for entry in [e for e in staged.iterdir() if e.name.lower() == "skill.md"]:
                entry_metadata = _staged_metadata_path(dest / entry.name, dest, staged)
                try:
                    entry_metadata = _set_skill_name(entry, entry_metadata, skill_name)
                except ValueError as exc:
                    return False, str(exc)
                if entry == staged_md:
                    metadata_path = entry_metadata
        errors = [
            e
            for e in validate_skill(staged, metadata_path=metadata_path)
            if not e.startswith("Missing recommended marketplace field:")
        ]
        if errors:
            return False, "Skill validation failed:\n" + "\n".join(errors)
        fm = _parse_skill_frontmatter(metadata_path)
        metadata = fm.get("metadata", {})
        version = (
            metadata.get("version", "unknown")
            if isinstance(metadata, dict)
            else "unknown"
        )
        if fm.get("version"):
            version = fm["version"]
        manifest.skills[skill_name] = InstalledSkill(
            name=skill_name,
            version=str(version),
            source=source,
            install_path=str(dest),
            installed_at=datetime.now(timezone.utc).isoformat(),
        )
        staged_manifest = manifest_staging / MANIFEST_FILE
        manifest.save(staged_manifest)
        manifest_mode = (
            stat.S_IMODE(manifest_path.stat().st_mode)
            if manifest_path.exists()
            else 0o600
        )
        staged_manifest.chmod(manifest_mode)

        staged.chmod(tree_mode)
        if dest.exists() or dest.is_symlink():
            dest.rename(backup)
        staged.rename(dest)
        published = True
        # The old manifest is never truncated: this is the final publication step.
        staged_manifest.replace(manifest_path)
    except (OSError, shutil.Error) as exc:
        try:
            if published:
                dest.chmod(0o700)
                shutil.rmtree(dest)
            if backup is not None and (backup.exists() or backup.is_symlink()):
                backup.rename(dest)
        except OSError as rollback_exc:
            preserve_backup = True
            return False, (
                f"Failed to install skill: {exc}. Rollback failed: {rollback_exc}. "
                f"Recovery files retained at {staging}"
            )
        return False, f"Failed to install skill: {exc}"
    finally:
        for directory in (
            staged if not published else None,
            manifest_staging,
            None if preserve_backup else staging,
        ):
            if directory is not None and directory.exists():
                try:
                    if directory == staged:
                        directory.chmod(0o700)
                    shutil.rmtree(directory)
                except OSError as exc:
                    logger.warning(
                        "Could not remove skill staging directory %s: %s",
                        directory,
                        exc,
                    )

    return True, f"Installed '{skill_name}' v{version} to {dest}"


def install_skill(
    source: str,
    name: str | None = None,
    force: bool = False,
) -> tuple[bool, str]:
    """Install a skill from a source.

    Args:
        source: Skill source — one of:
            - Skill name (resolved from registry)
            - Git URL (with optional #path suffix)
            - Local filesystem path
        name: Override skill name (auto-detected from SKILL.md if not provided)
        force: Overwrite existing installation

    Returns:
        Tuple of (success, message)
    """
    skills_dir = get_skills_dir()
    skills_dir.mkdir(parents=True, exist_ok=True)
    manifest = get_manifest()

    git_url: str | None = None
    git_skill_path: str | None = None
    local_path: Path | None = None

    # Determine source type
    if _is_git_url(source.split("#")[0]):
        # Git URL, possibly with #path suffix
        if "#" in source:
            git_url, git_skill_path = source.rsplit("#", 1)
        else:
            git_url = source
    elif Path(source).expanduser().exists():
        # Local path
        local_path = Path(source).expanduser().resolve()
    else:
        # Assume registry name
        resolved = _resolve_registry_skill(source)
        if resolved and "#" in resolved:
            git_url, git_skill_path = resolved.rsplit("#", 1)
        elif resolved:
            git_url = resolved
        else:
            return False, f"Skill '{source}' not found in registry"

    if git_url:
        # Clone to scratch space, then publish through the same staged,
        # validated, rollback-safe path as local installs: the destination is
        # derived from the cloned SKILL.md, never from the URL.
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = _clone_skill_from_git(
                git_url, git_skill_path, Path(tmpdir) / "repo"
            )
            if source_dir is None:
                return False, f"Failed to install skill from {git_url}"
            return _install_local_skill(
                source,
                source_dir.resolve(),
                name,
                force,
                manifest,
                drop_escaping_links=True,
            )
    if local_path:
        return _install_local_skill(source, local_path, name, force, manifest)
    return False, "Could not determine source type"


def uninstall_skill(name: str) -> tuple[bool, str]:
    """Uninstall a skill by name.

    Args:
        name: Skill name to uninstall

    Returns:
        Tuple of (success, message)
    """
    manifest = get_manifest()
    skills_dir = get_skills_dir()
    safe_name = _sanitize_skill_name(name)

    # Check manifest first
    if safe_name in manifest.skills:
        recorded = Path(manifest.skills[safe_name].install_path)
        # Installing always records skills_dir/<name>. Anything else is a changed
        # manifest: the skills directory itself, another skill, or a path outside.
        if (
            recorded.name != safe_name
            or recorded.parent.resolve() != skills_dir.resolve()
        ):
            return (
                False,
                f"Refusing to delete '{recorded}': not the directory of skill '{safe_name}'",
            )
        # Not resolved: for a symlinked skill, move the link, never its target.
        install_path = skills_dir / safe_name
        # Keep the entry recoverable until the atomic manifest write succeeds.
        # In particular, a single-file bind mount cannot be replaced with rename.
        staging: Path | None = None
        backup: Path | None = None
        try:
            if install_path.exists() or install_path.is_symlink():
                staging = Path(
                    tempfile.mkdtemp(
                        prefix=".skill-uninstall-", dir=install_path.parent
                    )
                )
                backup = staging / "old"
                install_path.rename(backup)
            del manifest.skills[safe_name]
            manifest.save(get_manifest_path())
        except OSError as exc:
            if backup is not None and (backup.exists() or backup.is_symlink()):
                try:
                    backup.rename(install_path)
                except OSError as rollback_exc:
                    return False, (
                        f"Failed to uninstall skill: {exc}. Rollback failed: {rollback_exc}. "
                        f"Recovery files retained at {staging}"
                    )
            if staging is not None:
                try:
                    staging.rmdir()
                except OSError as cleanup_exc:
                    logger.warning(
                        "Could not remove empty uninstall staging at %s: %s",
                        staging,
                        cleanup_exc,
                    )
            return False, f"Failed to uninstall skill: {exc}"
        if staging is not None:
            try:
                shutil.rmtree(staging)
            except OSError as exc:
                logger.warning(
                    "Skill uninstalled, but could not remove backup at %s: %s",
                    staging,
                    exc,
                )
        return True, f"Uninstalled '{safe_name}'"

    # Try direct directory match
    skill_dir = skills_dir / safe_name
    if skill_dir.is_symlink():
        # Typically a skill developed in place: remove the link, keep the source.
        skill_dir.unlink()
        return True, f"Removed '{name}' (not in manifest)"
    if skill_dir.exists():
        shutil.rmtree(skill_dir)
        return True, f"Removed '{name}' (not in manifest)"

    return False, f"Skill '{name}' not found"


def validate_skill(path: Path, *, metadata_path: Path | None = None) -> list[str]:
    """Validate a skill directory.

    Args:
        path: Path to skill directory or SKILL.md file
        metadata_path: Resolved metadata in a staged installation's future view.

    Returns:
        List of validation errors (empty if valid)
    """
    errors = []

    if path.is_file():
        if path.name.lower() != "skill.md":
            errors.append(f"Expected SKILL.md, got {path.name}")
            return errors
        path = path.parent

    skill_md = _find_skill_md(path)
    if not skill_md:
        errors.append("Missing SKILL.md file")
        return errors

    fm = _parse_skill_frontmatter(metadata_path or skill_md)
    if not fm:
        errors.append("SKILL.md has no YAML frontmatter")
        return errors

    # Required fields
    if not fm.get("name"):
        errors.append("Missing required field: name")
    elif not isinstance(fm["name"], str):
        errors.append("Field 'name' must be a string")

    if not fm.get("description"):
        errors.append("Missing required field: description")
    elif not isinstance(fm["description"], str):
        errors.append("Field 'description' must be a string")

    # Dependency declarations (optional — validated if present)
    depends = fm.get("depends", [])
    if isinstance(depends, str):
        depends = [depends]
    if not isinstance(depends, list):
        errors.append("Field 'depends' must be a list of strings")
    elif depends:
        for dep in depends:
            if not isinstance(dep, str) or not dep.strip():
                errors.append(f"Invalid dependency entry: {dep!r}")
            elif not re.match(r"^[a-zA-Z0-9][\w.\-]*$", dep.strip()):
                errors.append(
                    f"Dependency '{dep}' contains invalid characters. "
                    "Use skill names (alphanumeric, underscores, hyphens, dots)."
                )

    # Marketplace metadata (recommended but not required)
    metadata = fm.get("metadata", {})
    if isinstance(metadata, dict):
        recommended = ["author", "version", "tags"]
        errors.extend(
            f"Missing recommended marketplace field: metadata.{field_name}"
            for field_name in recommended
            if field_name not in metadata
        )

    return errors


def list_installed() -> list[InstalledSkill]:
    """List all installed skills from the manifest."""
    manifest = get_manifest()
    return list(manifest.skills.values())


def _extract_depends(fm: dict) -> list[str]:
    """Extract and normalise the ``depends`` field from parsed SKILL.md frontmatter.

    Handles ``str``, ``list``, ``None`` (YAML null), and other scalars gracefully.
    """
    raw = fm.get("depends", [])
    if isinstance(raw, str):
        raw = [raw]
    elif not isinstance(raw, list):
        # YAML null parses as None; other scalars (int, float) are also invalid
        raw = []
    return [d for d in raw if isinstance(d, str) and d.strip()]


def check_dependencies(
    skill_names: list[str] | None = None,
) -> list[dict[str, str]]:
    """Check if all skill dependencies are satisfied.

    Args:
        skill_names: Specific skills to check (None = check all installed)

    Returns:
        List of dicts with unsatisfied dependencies:
        [{"skill": "my-skill", "depends": "missing-dep"}, ...]

    Raises:
        KeyError: If any name in ``skill_names`` is not a known installed skill.
    """
    from .index import LessonIndex

    index = LessonIndex()
    manifest = get_manifest()

    # Build set of available skill names
    available: set[str] = set()
    for item in index.lessons:
        if item.metadata.name:
            available.add(item.metadata.name)
    for name in manifest.skills:
        available.add(name)

    missing: list[dict[str, str]] = []

    if skill_names is not None:
        unknown = [n for n in skill_names if n not in available]
        if unknown:
            raise KeyError(
                f"Unknown skill(s): {', '.join(sorted(unknown))}. "
                "Check installed skills with `gptme --list-skills`."
            )
        targets = skill_names
    else:
        # Include all known skills: indexed + manifest-only
        indexed_names = {
            item.metadata.name for item in index.lessons if item.metadata.name
        }
        targets = list(indexed_names) + [
            name for name in manifest.skills if name not in indexed_names
        ]

    for skill_name in targets:
        if not skill_name:
            continue
        # Find the skill in index or manifest
        deps: list[str] = []
        found_in_index = False
        for item in index.lessons:
            if item.metadata.name == skill_name:
                deps = item.metadata.depends
                found_in_index = True
                break
        if not found_in_index and skill_name in manifest.skills:
            # Check manifest entry's SKILL.md
            skill_path = Path(manifest.skills[skill_name].install_path)
            skill_md = _find_skill_md(skill_path)
            if skill_md:
                fm = _parse_skill_frontmatter(skill_md)
                deps = _extract_depends(fm)

        missing.extend(
            {"skill": skill_name, "depends": dep}
            for dep in deps
            if dep not in available
        )

    return missing


def dependency_graph() -> dict[str, list[str]]:
    """Build a dependency graph of all skills with dependencies.

    Returns:
        Dict mapping skill name to its dependency list.
        Only includes skills that have dependencies.

    Raises:
        ValueError: If circular dependencies are detected.
    """
    from .index import LessonIndex

    index = LessonIndex()
    manifest = get_manifest()
    graph: dict[str, list[str]] = {}

    indexed_names: set[str] = set()
    for item in index.lessons:
        if item.metadata.name and item.metadata.depends:
            graph[item.metadata.name] = list(item.metadata.depends)
        if item.metadata.name:
            indexed_names.add(item.metadata.name)

    # Include manifest-only skills (installed via git URL or local path, not in index)
    for name, skill_info in manifest.skills.items():
        if name not in indexed_names:
            skill_path = Path(skill_info.install_path)
            skill_md = _find_skill_md(skill_path)
            if skill_md:
                fm = _parse_skill_frontmatter(skill_md)
                deps = _extract_depends(fm)
                if deps:
                    graph[name] = deps

    # Detect circular dependencies (iterative DFS — no recursion limit risk)
    cycles: list[str] = []
    visited: set[str] = set()

    for start in graph:
        if start in visited:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        path: set[str] = set()
        while stack:
            node, idx = stack.pop()
            if idx == 0:
                if node in path:
                    # Back-edge — cycle detected
                    cycle = f"{stack[-1][0]} -> {node}" if stack else node
                    cycles.append(cycle)
                    logger.warning(f"Circular dependency detected: {cycle}")
                    continue
                if node in visited:
                    continue
                visited.add(node)
                path.add(node)
            deps = graph.get(node, [])
            if idx < len(deps):
                # Push current node back with incremented index, then push child
                stack.append((node, idx + 1))
                stack.append((deps[idx], 0))
            else:
                path.discard(node)

    if cycles:
        raise ValueError(f"Circular dependencies detected: {', '.join(cycles)}")

    return graph


# --- Skill template for init ---

SKILL_BODY = """\
# {title}

## Instructions

Describe what this skill does and when to use it.

## Examples

```bash
# Example usage
```
"""


def _yaml_double_quoted(value: str) -> str:
    """JSON strings are valid YAML double-quoted scalars and stay one line.

    Unquoted YAML would treat ``: ``, ``#``, ``*``, and booleans as syntax,
    so user-supplied name/description/author must always be quoted.
    """
    return json.dumps(value, ensure_ascii=False)


def init_skill(
    path: Path,
    name: str | None = None,
    description: str = "A new gptme skill",
    author: str = "",
    tags: str = "",
) -> tuple[bool, str]:
    """Scaffold a new skill directory with SKILL.md template.

    Args:
        path: Directory to create the skill in
        name: Skill name (defaults to directory name)
        description: Short description
        author: Author name
        tags: Comma-separated tags

    Returns:
        Tuple of (success, message)
    """
    skill_name = name or path.name

    if path.exists():
        skill_md = _find_skill_md(path)
        if skill_md:
            return False, f"Skill already exists at {path} (has SKILL.md)"

    path.mkdir(parents=True, exist_ok=True)

    tag_items = [t.strip() for t in tags.split(",") if t.strip()]
    title = skill_name.replace("-", " ").replace("_", " ").title()
    content = (
        "---\n"
        f"name: {_yaml_double_quoted(skill_name)}\n"
        f"description: {_yaml_double_quoted(description)}\n"
        "# depends: [other-skill]  # Optional: list skill dependencies\n"
        "metadata:\n"
        f"  author: {_yaml_double_quoted(author or 'your-name')}\n"
        '  version: "0.1.0"\n'
        f"  tags: {json.dumps(tag_items, ensure_ascii=False)}\n"
        "  license: MIT\n"
        "---\n"
        "\n" + SKILL_BODY.replace("{title}", title)
    )

    skill_md_path = path / "SKILL.md"
    skill_md_path.write_text(content, encoding="utf-8")

    return True, f"Created skill '{skill_name}' at {path}"


def publish_skill(path: Path) -> tuple[bool, str, Path | None]:
    """Validate and package a skill for sharing/submission.

    Creates a .tar.gz archive of the skill directory, ready for
    submission to the gptme-contrib registry or manual sharing.

    Args:
        path: Path to skill directory or SKILL.md file

    Returns:
        Tuple of (success, message, archive_path or None)
    """
    import tarfile

    if path.is_file():
        if path.name.lower() == "skill.md":
            path = path.parent
        else:
            return False, f"Expected a directory or SKILL.md, got {path.name}", None

    # Validate first
    errors = validate_skill(path)
    real_errors = [e for e in errors if "recommended" not in e.lower()]
    warnings = [e for e in errors if "recommended" in e.lower()]

    if real_errors:
        error_list = "\n".join(f"  - {e}" for e in real_errors)
        return False, f"Skill validation failed:\n{error_list}", None

    # Get skill metadata
    skill_md = _find_skill_md(path)
    if skill_md is None:
        return False, "SKILL.md disappeared unexpectedly after validation", None
    fm = _parse_skill_frontmatter(skill_md)
    # Sanitize skill_name and version from frontmatter to prevent archive path traversal.
    # A crafted SKILL.md with name: ../../../../tmp/evil could write outside the dir.
    skill_name = _sanitize_skill_name(fm.get("name", path.name))
    metadata = fm.get("metadata", {})
    version_raw = (
        metadata.get("version", "0.0.0") if isinstance(metadata, dict) else "0.0.0"
    )
    version = re.sub(r"[^\w.\-]", "_", str(version_raw))

    # Create archive
    archive_name = f"{skill_name}-{version}.tar.gz"
    archive_path = path.parent / archive_name

    with tarfile.open(archive_path, "w:gz") as tar:
        # Add all files in the skill directory under the skill name prefix
        for item in sorted(path.rglob("*")):
            # Skip symlinks (could expose files outside the skill directory)
            if item.is_symlink():
                continue
            if item.is_file():
                # Skip hidden files and __pycache__
                rel = item.relative_to(path)
                if any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
                    continue
                arcname = f"{skill_name}/{rel}"
                tar.add(item, arcname=arcname)

    warning_text = ""
    if warnings:
        warning_text = "\n  Warnings:\n" + "\n".join(f"    - {w}" for w in warnings)

    message = (
        f"Packaged '{skill_name}' v{version} → {archive_path}{warning_text}\n\n"
        f"To share this skill:\n"
        f"  1. Send {archive_name} to others. They unpack and install it with:\n"
        # Quoted: the name comes from the skill and may hold spaces or a `$`.
        f"     {_shell_join(['tar', '-xzf', archive_name])}\n"
        f"     {_shell_join(['gptme-util', 'skills', 'install', './' + skill_name])}\n"
        f"  2. To submit to the registry, open a PR to gptme-contrib:\n"
        f"     - Copy your skill directory to skills/{skill_name}/\n"
        f"     - PR: https://github.com/gptme/gptme-contrib/compare/master...your-branch"
    )

    return True, message, archive_path
