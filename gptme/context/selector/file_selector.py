"""Enhanced file selection using context selector."""

import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ...message import Message
from ...util import resolve_path
from ...util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env
from .base import check_cap
from .file_config import FileSelectorConfig
from .file_integration import FileItem
from .hybrid import HybridSelector
from .llm_based import LLMSelector

if TYPE_CHECKING:
    from .base import ContextSelector

logger = logging.getLogger(__name__)


def get_workspace_files(workspace: Path) -> list[Path]:
    """Get all tracked files in the workspace."""
    files: list[Path] = []
    # Try git first
    try:
        # -z outputs NUL-delimited paths without C-style quoting so filenames
        # with non-ASCII characters, quotes, or backslashes are returned verbatim.
        p = subprocess.run(
            [*git_inspect_cmd(), "ls-files", "-z"],
            cwd=workspace,
            capture_output=True,
            check=True,
            timeout=30,
            env=git_inspect_env(),
        )
        names = os.fsdecode(p.stdout).split("\0")
        files = [workspace / f for f in names if f]
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # Fallback to glob if not a git repo or git fails
        # We exclude hidden files/dirs
        files = [
            f
            for f in workspace.rglob("*")
            if f.is_file()
            and not any(p.startswith(".") for p in f.relative_to(workspace).parts)
        ]
    try:
        root = workspace.resolve()
    except (OSError, RuntimeError):
        return []
    resolved_files: dict[Path, None] = {}
    for file in files:
        try:
            resolved = file.resolve()
            # Automatic discovery must not follow symlinks at any component:
            # a leaf link or a swapped-in parent-directory link can point at
            # an ignored file inside the workspace. A link-free path resolves
            # to itself under the resolved root.
            if resolved != root / file.relative_to(workspace):
                continue
            if resolved.is_relative_to(root) and resolved.is_file():
                resolved_files[resolved] = None
        except (OSError, RuntimeError, ValueError):
            # A broken or looping link must not abort selection for other files.
            continue
    return list(resolved_files)


def get_git_status_files(workspace: Path) -> dict[Path, str]:
    """Get files with their git status.

    Returns:
        Dict mapping file paths to their status:
        - 'staged': Files staged for commit
        - 'modified': Files with unstaged changes
        - 'untracked': New files not yet tracked
    """
    try:
        # Porcelain paths are repository-root-relative, even from a subdirectory.
        root_result = subprocess.run(
            [GIT_CMD, "rev-parse", "--show-toplevel"],
            cwd=workspace,
            capture_output=True,
            check=True,
            timeout=30,
        )
        root = Path(os.fsdecode(root_result.stdout).removesuffix("\n"))
        result = subprocess.run(
            [
                *git_inspect_cmd(workspace),
                "status",
                "--porcelain=v1",
                "-z",
                "--ignore-submodules=dirty",
            ],
            cwd=workspace,
            capture_output=True,
            check=True,
            timeout=30,
            env=git_inspect_env(),
        )

        status_map = {}
        entries = iter(os.fsdecode(result.stdout).split("\0"))
        for entry in entries:
            if not entry:
                continue

            # NUL-delimited porcelain leaves paths unquoted, including whitespace.
            # Rename/copy entries put the destination first, then a separate source.
            status_code = entry[:2]
            filepath = entry[3:]
            if "R" in status_code or "C" in status_code:
                next(entries, None)
            try:
                path = resolve_path(root / filepath)
            except OSError:
                continue  # e.g. a looping symlink; keep the rest of the status

            # Determine status priority. Unmerged (UU/AA/DD/AU/UA/DU/UD),
            # intent-to-add (" A") and typechange (" T") entries are active work
            # too, and the hybrid fallback uses membership as its filter.
            if status_code == "??":
                status_map[path] = "untracked"
            elif "U" in status_code or status_code in ("AA", "DD"):
                status_map[path] = "modified"
            elif status_code[0] in ("M", "A", "D", "R", "C", "T"):
                status_map[path] = "staged"
            elif status_code[1] in ("M", "T", "A"):
                status_map[path] = "modified"

        return status_map
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {}


def select_relevant_files(
    msgs: list[Message],
    workspace: Path | None,
    query: str | None = None,
    max_files: int | None = None,
    use_selector: bool = False,
    config: FileSelectorConfig | None = None,
) -> list[Path]:
    """Select most relevant files from messages using context selector.

    Args:
        msgs: Conversation messages to analyze
        workspace: Workspace path for resolving relative paths
        query: Optional query for semantic selection (uses last message if None)
        max_files: Maximum number of files to return. Defaults to the
            config's ``max_selected`` (``[context.selector]`` in gptme.toml).
        use_selector: Whether to use context selector (vs simple sorting)
        config: Configuration for file selection

    Returns:
        List of most relevant file paths, ordered by relevance
    """
    # Import here to avoid circular dependency
    from ...util.context import get_mentioned_files

    # Get files with mention counts
    mention_counts = get_mentioned_files(msgs, workspace)

    # Load config if not provided
    if config is None:
        if workspace:
            from dataclasses import asdict

            from ...config import get_project_config

            if pc := get_project_config(workspace):
                # Create FileSelectorConfig from project's unified context config
                config = FileSelectorConfig(**asdict(pc.context.selector))

    config = config or FileSelectorConfig()
    if max_files is None:
        max_files = config.max_selected
    # Validate before the try below: its fallback slices with max_files too.
    check_cap("max_files", max_files)
    if max_files == 0:
        # Nothing to select, so skip the disk scan, git and any LLM call.
        return []

    if not use_selector or not config.enabled:
        # Fallback: return top N by mention count + recency (existing behavior)
        return list(mention_counts.keys())[:max_files]

    # Gather all candidate files
    # 1. Mentioned files
    candidates = dict.fromkeys(mention_counts.keys(), 0)

    # 2. Workspace files (if available)
    if workspace:
        for f in get_workspace_files(workspace):
            if f not in candidates:
                candidates[f] = 0

    # Convert to FileItems with metadata
    now = datetime.now(tz=timezone.utc).timestamp()
    file_items = []

    for f in candidates:
        try:
            mtime = f.stat().st_mtime if f.exists() else 0
            count = mention_counts.get(f, 0)
            file_items.append(FileItem(f, count, mtime))
        except OSError:
            logger.debug(f"Skipping file {f}: stat failed")
            continue

    if not file_items:
        return []

    # Get git status for additional boosting
    git_status_map = get_git_status_files(workspace) if workspace else {}

    # Apply metadata boosts before selection
    scored_items = []

    # Extract query terms for name matching
    query_terms = set(query.lower().split()) if query else set()
    num_query_terms = max(len(query_terms), 1)  # Avoid division by zero

    for item in file_items:
        # Calculate boost factors
        hours_since_modified = (
            (now - item.mtime) / 3600 if item.mtime > 0 else float("inf")
        )
        recency_boost = config.get_recency_boost(hours_since_modified)
        file_type = item.metadata["file_type"]
        type_weight = config.get_file_type_weight(file_type)

        # Git status boost - STRONG signal for active work
        git_boost = 1.0
        if item.path in git_status_map:
            status = git_status_map[item.path]
            if status == "staged":
                git_boost = 3.0  # Staged files: very relevant
            elif status == "modified":
                git_boost = 2.5  # Modified files: actively working on
            elif status == "untracked":
                git_boost = 1.8  # New files: potentially relevant

        # Name matching boost - normalized by query length
        name_boost = 1.0
        stem = item.path.stem.lower()
        matched_terms = 0.0  # Use float to allow fractional partial matches

        # Count exact matches
        if stem in query_terms:
            matched_terms += 1

        # Count partial matches (only for longer terms)
        for term in query_terms:
            if len(term) > 3 and term in stem:
                matched_terms += 0.5  # Partial match worth less

        if matched_terms > 0:
            # Normalize boost by total query terms to prevent single-term domination
            # Max boost of 3x, but divided by query length
            name_boost = 1.0 + (2.0 * matched_terms / num_query_terms)

        # Additive base score (so zero-mention files aren't crushed)
        base_score = 1.0 + (item.mention_count * 0.3)

        # Multiplicative boosts
        final_score = base_score * recency_boost * type_weight * name_boost * git_boost
        scored_items.append((item, final_score))

    # Sort by score (for rule-based, this is the final ranking)
    scored_items.sort(key=lambda x: x[1], reverse=True)

    if config.strategy == "rule":
        # Rule-based: use scored ranking directly
        return [item.path for item, _ in scored_items[:max_files]]

    # For LLM/hybrid: use context selector for semantic refinement
    selector: ContextSelector
    ranked = [item for item, _ in scored_items]
    if config.strategy == "llm":
        # Pure LLM: the model chooses from the top max_candidates of the scored
        # ranking every time, so it can also drop files when they already fit.
        selector = LLMSelector(config)
        ranked = ranked[: config.max_candidates]
    else:
        selector = HybridSelector(config)

    # Build query from recent conversation context
    # This provides continuity across turns by considering multiple recent messages
    if query is None:
        # Extract terms from recent messages with decay weighting
        term_weights: dict[str, float] = {}
        recent_msgs = list(reversed(msgs))[:5]  # Last 5 messages (user + assistant)

        for i, msg in enumerate(recent_msgs):
            if msg.role not in ("user", "assistant") or not msg.content.strip():
                continue

            content = msg.content.lower()

            # Skip very short messages
            if len(content) < 10:
                continue

            # Extract meaningful terms (filter stopwords, short words)
            # Weight decays: most recent = 1.0, then 0.5, 0.33, 0.25, 0.2
            weight = 1.0 / (i + 1)

            # Simple tokenization
            words = content.split()
            for word in words:
                # Filter stopwords and short words
                if len(word) > 3 and word not in {
                    "this",
                    "that",
                    "with",
                    "from",
                    "have",
                    "were",
                    "been",
                    "what",
                    "when",
                    "where",
                    "which",
                    "their",
                    "there",
                    "does",
                    "about",
                    "would",
                    "could",
                    "should",
                    "these",
                    "those",
                }:
                    # Accumulate weights for repeated terms across messages
                    term_weights[word] = term_weights.get(word, 0) + weight

        # Build query from top weighted terms (preserves multi-message context)
        sorted_terms = sorted(term_weights.items(), key=lambda x: x[1], reverse=True)
        top_terms = [term for term, _ in sorted_terms[:20]]  # Top 20 terms
        query = " ".join(top_terms) if top_terms else ""

    # Select using context selector (sync)
    try:
        selected = selector.select(
            query=query,
            candidates=ranked,
            max_results=max_files,
        )
        if (
            not selected
            and ranked
            and isinstance(selector, HybridSelector)
            and not selector.rule_selector.select(
                query=query, candidates=ranked, max_results=config.max_candidates
            )
        ):
            # The keyword pre-filter only sees terms from the last few messages,
            # so files ranked by older mentions or git status can all be dropped
            # before the LLM ever sees them. Keep those signals in scored order,
            # but don't fill context with unrelated clean workspace files
            # (gptme/gptme#5138 item 9). An empty LLM refinement stays empty.
            logger.debug("Hybrid pre-filter kept no files, using active scored files")
            return [
                item.path
                for item, _ in scored_items
                if item.mention_count > 0 or item.path in git_status_map
            ][:max_files]
        return [cast(FileItem, item).path for item in selected]
    except Exception as e:
        logger.error(f"Context selector failed: {e}, falling back to scored ranking")
        return [item.path for item, _ in scored_items[:max_files]]
