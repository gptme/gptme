"""Regression tests for gptme/gptme#5175 items 12, 13 and 14.

- Item 12: ``extractive_compress`` dropped all prose when the top-scored
  sentence did not fit the budget, glued code fences onto the previous
  sentence, and corrupted nested fences.
- Item 13: ``AdaptiveCompressor.compress`` raised ``OSError`` when
  ``context_files`` contained content strings that are not valid paths.
- Item 14: ``classify_task`` always reported confidence 1.0, and prompt
  keywords were matched as substrings.
"""

import pytest

from gptme.codeblock import Codeblock
from gptme.context.adaptive_compressor import (
    AdaptiveCompressor,
    extract_code_blocks,
    extractive_compress,
)
from gptme.context.task_analyzer import (
    TaskFeatures,
    _extract_prompt_signals,
    classify_task,
    extract_features,
)

FILLER = " ".join(f"This is filler sentence {i} about nothing." for i in range(12))
SHORTS = (
    "Second sentence is short.",
    "Third sentence is short too.",
    "Fourth sentence closes it.",
    "Fifth one here.",
)


# ──────────────────── Item 12: extractive_compress ────────────────────


class TestExtractiveCompressBudget:
    def test_oversized_top_sentence_does_not_drop_shorter_ones(self):
        big = (
            "This oversized opening sentence rambles on and on "
            + "with many extra descriptive words " * 12
            + "before it finally ends."
        )
        text = big + " " + " ".join(SHORTS)
        out = extractive_compress(text, target_ratio=0.5)
        assert big not in out
        for short in SHORTS:
            assert short in out

    def test_long_first_sentence_keeps_later_short_notes(self):
        first = (
            "ERROR: " + "the build failed because of a missing dependency " * 20 + "."
        )
        rest = " ".join(f"Short note number {i} here." for i in range(10))
        content = first + " " + rest
        out = extractive_compress(content, target_ratio=0.5)
        assert len(out) > 0.2 * len(content)

    def test_kept_sentences_stay_in_original_order(self):
        big = "Opening " + "very long words here " * 20 + "end."
        later = (
            "Alpha sentence one.",
            "Beta sentence two.",
            "Gamma sentence three.",
            "Delta sentence four.",
            "Epsilon sentence five.",
        )
        out = extractive_compress(big + " " + " ".join(later), target_ratio=0.5)
        positions = [out.index(s) for s in later if s in out]
        assert len(positions) >= 2
        assert positions == sorted(positions)

    def test_oversized_middle_sentence_is_skipped(self):
        sentences = [f"Sentence number {i} with some detail here." for i in range(20)]
        sentences[7] = "Huge " + "padding words " * 40 + "sentence."
        content = " ".join(sentences)
        out = extractive_compress(content, target_ratio=0.5)
        assert sentences[7] not in out
        assert len(out) < len(content)
        assert sum(s in out for s in sentences) >= 3

    def test_empty_content(self):
        assert extractive_compress("", target_ratio=0.5) == ""

    def test_single_oversized_sentence_unchanged(self):
        content = "One " + "very long " * 50 + "sentence."
        assert extractive_compress(content, target_ratio=0.1) == content

    def test_nothing_fits_does_not_crash(self):
        sentences = ["Long sentence " + "word " * 30 + f"number {i}." for i in range(6)]
        content = " ".join(sentences)
        out = extractive_compress(content, target_ratio=0.05)
        assert isinstance(out, str)
        assert len(out) <= len(content)


class TestExtractiveCompressFences:
    def test_fence_stays_at_line_start(self):
        content = FILLER + "\n```python\nprint('hi')\n```\nDone."
        assert len(Codeblock.iter_from_markdown(content)) == 1
        out = extractive_compress(content, target_ratio=0.5)
        assert "print('hi')" in out
        assert len(Codeblock.iter_from_markdown(out)) == 1, repr(out)

    def test_nested_fence_body_preserved(self):
        block = (
            "````markdown\n"
            "# Usage\n"
            "```python\n"
            "# Load the config. Validate it. Apply defaults. Then run.\n"
            "run()\n"
            "```\n"
            "````"
        )
        content = FILLER + "\n" + block + "\n" + FILLER
        out = extractive_compress(content, target_ratio=0.3)
        assert block in out, repr(out)

    def test_extract_nested_fence_as_single_block(self):
        block = "````markdown\n```python\nx = 1\n```\n````"
        cleaned, blocks = extract_code_blocks("Intro.\n" + block + "\nOutro.")
        assert [b for _, b in blocks] == [block]
        assert "```" not in cleaned

    def test_tilde_fence_with_backticks_inside(self):
        block = "~~~\n```\nnot a fence\n```\n~~~"
        _, blocks = extract_code_blocks("Intro.\n" + block + "\nOutro.")
        assert [b for _, b in blocks] == [block]

    def test_unterminated_fence_left_as_text(self):
        content = "Intro.\n```python\nx = 1\nno closing fence here."
        cleaned, blocks = extract_code_blocks(content)
        assert blocks == []
        assert cleaned == content

    def test_round_trip_restores_content(self):
        content = "A.\n```py\ncode1\n```\nB.\n  ```js\ncode2\n```\nC."
        cleaned, blocks = extract_code_blocks(content)
        assert len(blocks) == 2
        for marker, block in blocks:
            cleaned = cleaned.replace(marker, block)
        assert cleaned == content

    def test_inline_fence_after_prose_still_preserved(self):
        content = (
            "First sentence about setup. "
            "Second explains the context. "
            "Third is more detail. "
            "Fourth adds background. "
            "```python\ndef important():\n    return True\n```\n"
            "Fifth wraps up the discussion."
        )
        out = extractive_compress(content, target_ratio=0.5)
        assert "def important():" in out

    def test_adjacent_sentences_keep_newline_separator(self):
        content = "\n".join(f"Line number {i} sentence." for i in range(6))
        out = extractive_compress(content, target_ratio=1.0)
        assert out == content


# ──────────────────── Item 13: content strings as context ────────────────────


class TestAdaptiveCompressorContentStrings:
    def test_long_content_string_does_not_crash(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "x" * 300 + ". More text. Even more. And more. Last one."
        result = c.compress("Fix the bug", context_files=[content])
        assert result.original_content == content

    def test_long_content_is_compressed_as_content(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "z" * 300 + ". " + "This is a sentence about utils.py. " * 6
        result = c.compress("fix bug", context_files=[content])
        assert result.original_content == content
        assert len(result.compressed_content) <= len(content)
        # The content itself (not a placeholder) is what gets compressed
        assert (
            "utils.py" in result.compressed_content or "z" in result.compressed_content
        )

    def test_content_with_nul_byte(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "abc\x00def. " + "Some sentence here. " * 6
        result = c.compress("fix bug", context_files=[content])
        assert result.original_content == content

    def test_content_with_too_long_path_component(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "dir/" + "y" * 300 + ". Next sentence. Third sentence. Fourth one."
        result = c.compress("fix bug", context_files=[content])
        assert result.original_content == content

    def test_content_with_too_long_total_path(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "a/" * 3000 + "b. Next sentence. Third sentence. Fourth one."
        result = c.compress("fix bug", context_files=[content])
        assert result.original_content == content

    def test_multiline_content_strings(self):
        c = AdaptiveCompressor(enable_logging=False)
        content = "line one.\nline two.\nline three.\nline four."
        result = c.compress("fix bug", context_files=[content])
        assert result.original_content == content

    def test_mixed_paths_and_content(self, tmp_path):
        (tmp_path / "real.py").write_text("x = 1\n")
        c = AdaptiveCompressor(workspace_root=tmp_path, enable_logging=False)
        content = "w" * 400 + ". Another sentence. And a third. Fourth sentence."
        result = c.compress("fix bug", context_files=["real.py", content])
        assert result.original_content == "real.py\n\n" + content

    def test_real_paths_still_resolved(self, tmp_path):
        f = tmp_path / "real.py"
        f.write_text("x" * 123)
        c = AdaptiveCompressor(workspace_root=tmp_path, enable_logging=False)
        assert c._context_entry_path("real.py") == f
        assert c._context_entry_path("real.py").stat().st_size == 123
        assert c._context_entry_path(str(f)) == f
        # Non-existent but valid path names keep being treated as paths
        assert c._context_entry_path("missing.py") == tmp_path / "missing.py"

    def test_content_entries_still_counted(self, tmp_path):
        c = AdaptiveCompressor(workspace_root=tmp_path, enable_logging=False)
        paths = [c._context_entry_path(e) for e in ["a" * 300, "b" * 300, "c.py"]]
        assert len(paths) == 3
        assert all(p.parent == tmp_path for p in paths)


# ──────────────────── Item 14: confidence and keywords ────────────────────


class TestClassifyTaskConfidence:
    def test_no_evidence_is_not_full_confidence(self):
        cls = classify_task(extract_features(prompt=""))
        assert cls.confidence <= 0.5

    def test_prompt_without_keywords_has_low_confidence(self):
        cls = classify_task(extract_features(prompt="hello there"))
        assert cls.confidence <= 0.5

    @pytest.mark.parametrize(
        "prompt",
        [
            "Debug the failing test in parser.py",
            "Implement a new parser module",
            "Refactor the parser",
            "fix the bug",
            "debug this error, why is it failing?",
            "implement a new feature to create the API",
            "explore options and compare alternatives",
        ],
    )
    def test_confidence_is_not_always_one(self, prompt):
        cls = classify_task(extract_features(prompt=prompt))
        assert 0.0 <= cls.confidence < 1.0

    def test_confidence_varies_with_evidence(self):
        clear = classify_task(extract_features(prompt="fix the bug"))
        vague = classify_task(extract_features(prompt="hello there"))
        assert clear.confidence > vague.confidence

    def test_confidence_is_share_of_total_score(self):
        cls = classify_task(extract_features(prompt="fix the bug"))
        expected = cls.all_scores[cls.primary_type] / sum(cls.all_scores.values())
        assert cls.confidence == pytest.approx(expected)

    def test_unambiguous_evidence_can_be_full_confidence(self):
        features = TaskFeatures(
            files_to_modify=5,
            new_files_count=0,
            prompt_signals={"refactor_score": 0.6},
        )
        cls = classify_task(features)
        assert cls.primary_type == "refactor"
        assert cls.confidence == pytest.approx(1.0)

    def test_all_scores_still_normalized_to_max(self):
        cls = classify_task(extract_features(prompt="fix the bug"))
        assert max(cls.all_scores.values()) == pytest.approx(1.0)


class TestPromptSignalWordBoundaries:
    def test_bug_inside_debug_and_add_inside_padding(self):
        signals = _extract_prompt_signals("Please debug the padding")
        assert signals["diagnostic_score"] > 0
        assert signals["fix_score"] == 0.0
        assert signals["implementation_score"] == 0.0

    @pytest.mark.parametrize(
        ("prompt", "key"),
        [
            ("address the problem", "implementation_score"),  # "add"
            ("prefix the output", "fix_score"),  # "fix"
            ("newsletter", "implementation_score"),  # "new"
            ("debugging session", "fix_score"),  # "bug"
            ("newest contest", "diagnostic_score"),  # "test" is not a keyword
        ],
    )
    def test_keywords_do_not_match_inside_words(self, prompt, key):
        assert _extract_prompt_signals(prompt)[key] == 0.0

    def test_whole_words_still_match(self):
        signals = _extract_prompt_signals("fix the bug and resolve the issue")
        assert signals["fix_score"] == pytest.approx(0.9)

    def test_keywords_next_to_punctuation_match(self):
        signals = _extract_prompt_signals("Fix: the bug, please!")
        assert signals["fix_score"] == pytest.approx(0.6)

    def test_hyphenated_words(self):
        signals = _extract_prompt_signals("bug-fix in parser.py")
        assert signals["fix_score"] == pytest.approx(0.6)

    def test_case_insensitive(self):
        signals = _extract_prompt_signals("DEBUG THIS ERROR")
        assert signals["diagnostic_score"] > 0
        assert signals["fix_score"] == 0.0
