"""Selection caps: zero selects nothing without paying for it, negatives are rejected."""

from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.context.selector.config import ContextSelectorConfig
from gptme.context.selector.file_config import FileSelectorConfig
from gptme.context.selector.file_integration import FileItem
from gptme.context.selector.file_selector import select_relevant_files
from gptme.context.selector.hybrid import HybridSelector
from gptme.context.selector.llm_based import LLMSelector
from gptme.context.selector.rule_based import RuleBasedSelector
from gptme.message import Message

SELECTORS = [RuleBasedSelector, LLMSelector, HybridSelector]


def _items(tmp_path: Path) -> list[FileItem]:
    items = []
    for name in ("alpha.py", "alpha_two.py"):
        f = tmp_path / name
        f.write_text("x = 1\n")
        items.append(FileItem(f, mention_count=1, mtime=f.stat().st_mtime))
    return items


@pytest.mark.parametrize("strategy", ["llm", "hybrid"])
def test_toml_max_selected_zero_makes_no_llm_call(tmp_path: Path, strategy: str):
    """`max_selected = 0` in gptme.toml used to pay for a call that returned []."""
    (tmp_path / "gptme.toml").write_text(
        f'[context.selector]\nstrategy = "{strategy}"\nmax_selected = 0\n'
    )
    (tmp_path / "alpha.py").write_text("def alpha(): pass\n")
    (tmp_path / "alpha_two.py").write_text("def alpha_two(): pass\n")
    msgs = [Message("user", "check alpha.py and alpha_two.py")]

    with patch("gptme.llm.reply") as mock_reply:
        out = select_relevant_files(msgs, tmp_path, use_selector=True)

    assert out == []
    mock_reply.assert_not_called()


@pytest.mark.parametrize("selector_cls", SELECTORS)
def test_selector_zero_max_results_makes_no_llm_call(tmp_path: Path, selector_cls):
    selector = selector_cls(ContextSelectorConfig(strategy="hybrid", max_candidates=5))

    with patch("gptme.llm.reply") as mock_reply:
        out = selector.select("alpha", _items(tmp_path), max_results=0)

    assert out == []
    mock_reply.assert_not_called()


@pytest.mark.parametrize("selector_cls", SELECTORS)
@pytest.mark.parametrize("bad", [-1, True, "3"])
def test_selector_rejects_invalid_max_results(tmp_path: Path, selector_cls, bad):
    selector = selector_cls(ContextSelectorConfig(strategy="hybrid"))

    with pytest.raises(ValueError, match="max_results must be a non-negative integer"):
        selector.select("alpha", _items(tmp_path), max_results=bad)


@pytest.mark.parametrize("bad", [-1, True, "3"])
def test_hybrid_selector_rejects_invalid_max_candidates(tmp_path: Path, bad):
    config = ContextSelectorConfig(strategy="hybrid")
    config.max_candidates = bad  # type: ignore[assignment]
    selector = HybridSelector(config)

    with pytest.raises(
        ValueError, match="max_candidates must be a non-negative integer"
    ):
        selector.select("alpha", _items(tmp_path), max_results=2)


@pytest.mark.parametrize("use_selector", [False, True])
@pytest.mark.parametrize("bad", [-1, True, "2"])
def test_select_relevant_files_rejects_invalid_max_files(
    tmp_path: Path, use_selector: bool, bad
):
    """A negative cap sliced [:-1] and returned all but one file."""
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_text("x = 1\n")
    msgs = [Message("user", "check a.py b.py c.py")]

    with pytest.raises(ValueError, match="max_files must be a non-negative integer"):
        select_relevant_files(
            msgs,
            tmp_path,
            max_files=bad,
            use_selector=use_selector,
            config=FileSelectorConfig(strategy="rule"),
        )
