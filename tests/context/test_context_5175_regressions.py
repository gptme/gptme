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
    TaskClassification,
    TaskFeatures,
    _extract_prompt_signals,
    classify_task,
    extract_features,
    select_compression_ratio,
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


# ──────────────────── Review follow-ups on PR #6779 ────────────────────


class TestFenceNewlineAfterDroppedSentence:
    def test_fence_keeps_newline_when_preceding_sentence_dropped(self):
        long = "This " + "very long descriptive sentence " * 10 + "end."
        content = FILLER + " " + long + "\n```python\nprint('hi')\n```\nDone."
        out = extractive_compress(content, target_ratio=0.5)
        assert long not in out
        assert "\n```python" in out, repr(out)
        assert len(Codeblock.iter_from_markdown(out)) == 1, repr(out)

    def test_fence_keeps_paragraph_break_when_preceding_sentence_dropped(self):
        long = "This " + "very long descriptive sentence " * 10 + "end."
        content = FILLER + " " + long + "\n\n```python\nprint('hi')\n```\nDone."
        out = extractive_compress(content, target_ratio=0.5)
        assert "\n```python" in out, repr(out)
        assert len(Codeblock.iter_from_markdown(out)) == 1, repr(out)

    def test_indented_fence_keeps_newline_when_preceding_sentence_dropped(self):
        long = "This " + "very long descriptive sentence " * 10 + "end."
        content = FILLER + " " + long + "\n  ```python\n  print('hi')\n  ```\nDone."
        out = extractive_compress(content, target_ratio=0.5)
        assert "\n  ```python\n  print('hi')\n  ```" in out, repr(out)

    def test_second_fence_keeps_newline_after_gap(self):
        long = "This " + "very long descriptive sentence " * 10 + "end."
        content = (
            FILLER + "\n```py\na = 1\n```\n" + long + "\n```py\nb = 2\n```\n" + FILLER
        )
        out = extractive_compress(content, target_ratio=0.5)
        assert "\n```py\nb = 2" in out, repr(out)
        assert len(Codeblock.iter_from_markdown(out)) == 2, repr(out)

    def test_inline_marker_does_not_force_newline(self):
        # An inline block stays inline; only line-starting blocks need a break
        long = "This " + "very long descriptive sentence " * 10 + "end."
        content = (
            FILLER
            + " "
            + long
            + " Use ```py\nx = 1\n``` here. More prose follows. End here."
        )
        out = extractive_compress(content, target_ratio=0.5)
        # The oversized sentence before the inline block is dropped ...
        assert long not in out, repr(out)
        # ... but the inline block stays inline, on the same line as "Use"
        assert "Use ```py" in out, repr(out)
        assert "\n```py" not in out, repr(out)
        assert "x = 1" in out, repr(out)


class TestMixedInlineAndLineStartingFences:
    MIXED = (
        "Intro text. Use ```py\nx = 1\n``` to set x. Then more prose here. "
        "Another sentence.\n```python\n"
        'message = "First sentence. Second sentence."\n'
        "print(message)\n```\nAfter block. Final line."
    )

    def test_inline_block_closing_fence_not_treated_as_opener(self):
        cleaned, blocks = extract_code_blocks(self.MIXED)
        assert [b for _, b in blocks] == [
            "```py\nx = 1\n```",
            '```python\nmessage = "First sentence. Second sentence."\nprint(message)\n```',
        ]
        assert "```" not in cleaned

    def test_mixed_blocks_survive_compression(self):
        out = extractive_compress(self.MIXED, target_ratio=0.5)
        assert 'message = "First sentence. Second sentence."' in out, repr(out)
        assert "x = 1" in out, repr(out)
        # The line-starting block keeps its fence at the start of a line
        assert "\n```python\nmessage" in out, repr(out)
        assert "``` to set x." in out, repr(out)

    def test_round_trip_mixed_blocks(self):
        cleaned, blocks = extract_code_blocks(self.MIXED)
        for marker, block in blocks:
            cleaned = cleaned.replace(marker, block, 1)
        assert cleaned == self.MIXED

    def test_nested_fence_still_single_block(self):
        block = "````markdown\n```python\nx = 1\n```\n````"
        _, blocks = extract_code_blocks("Intro.\n" + block + "\nOutro.")
        assert [b for _, b in blocks] == [block]

    def test_single_line_fence_at_line_start(self):
        _, blocks = extract_code_blocks("```inline code```  Done.\nNext sentence.")
        assert [b for _, b in blocks] == ["```inline code```"]


class TestInflectedKeywordMatching:
    @pytest.mark.parametrize(
        ("prompt", "key"),
        [
            ("Implementing caching for the API", "implementation_score"),
            ("implemented the parser", "implementation_score"),
            ("the tests are failing with errors", "diagnostic_score"),
            ("fixing bugs", "fix_score"),
            ("fixed the bug", "fix_score"),
            ("fixes", "fix_score"),
            ("debugging the crash", "diagnostic_score"),
            ("debugged it", "diagnostic_score"),
            ("creating a parser", "implementation_score"),
            ("created a parser", "implementation_score"),
            ("refactoring the module", "refactor_score"),
            ("refactored the module", "refactor_score"),
            ("issues", "diagnostic_score"),
            ("problems", "diagnostic_score"),
            ("simplified the code", "refactor_score"),
            ("investigated the failure", "diagnostic_score"),
            ("adding logging", "implementation_score"),
        ],
    )
    def test_inflected_keywords_match(self, prompt, key):
        assert _extract_prompt_signals(prompt)[key] > 0

    def test_implementing_prompt_classified_as_implementation_signal(self):
        signals = _extract_prompt_signals("Implementing caching for the API")
        assert signals["implementation_score"] == pytest.approx(0.3)

    def test_errors_plural_counts_alongside_failing(self):
        signals = _extract_prompt_signals("the tests are failing with errors")
        assert signals["diagnostic_score"] == pytest.approx(0.6)

    def test_debugging_does_not_count_as_bug(self):
        signals = _extract_prompt_signals("debugging the crash")
        assert signals["fix_score"] == 0.0

    @pytest.mark.parametrize(
        ("prompt", "key"),
        [
            ("Please debug the padding", "fix_score"),  # "bug" in "debug"
            ("Please debug the padding", "implementation_score"),  # "add" in "padding"
            ("address the problem", "implementation_score"),  # "add" prefix
            ("addressing the problem", "implementation_score"),
            ("prefix the output", "fix_score"),
            ("newsletter", "implementation_score"),
            ("renew the certificate", "implementation_score"),
            ("debugger output", "fix_score"),
        ],
    )
    def test_false_substring_matches_still_rejected(self, prompt, key):
        assert _extract_prompt_signals(prompt)[key] == 0.0


# ──────────── Review follow-ups on PR #6779 (second round) ────────────


class TestLongerClosingFence:
    def test_three_backtick_opener_closed_by_six_backticks(self):
        content = (
            "```\ncode_a = 1\n``````\n"
            "Prose between the blocks. More prose here. "
            "Even more prose follows. And a final sentence.\n"
            "```python\ncode_b = 2\n```\nDone."
        )
        cleaned, blocks = extract_code_blocks(content)
        assert [b for _, b in blocks] == [
            "```\ncode_a = 1\n``````",
            "```python\ncode_b = 2\n```",
        ]
        assert "Prose between the blocks." in cleaned
        assert "`" not in cleaned

    def test_four_backtick_opener_closed_by_seven_backticks(self):
        content = (
            "````markdown\ncode_a\n```````\n"
            "Prose between the blocks. More prose here. "
            "Even more prose follows. And a final sentence.\n"
            "```python\ncode_b = 2\n```\nDone."
        )
        cleaned, blocks = extract_code_blocks(content)
        assert [b for _, b in blocks] == [
            "````markdown\ncode_a\n```````",
            "```python\ncode_b = 2\n```",
        ]
        assert "Prose between the blocks." in cleaned
        assert "`" not in cleaned

    def test_longer_close_does_not_swallow_following_inline_block(self):
        content = "```\ncode\n``````\nProse. More ```x``` here."
        cleaned, blocks = extract_code_blocks(content)
        assert [b for _, b in blocks] == ["```\ncode\n``````", "```x```"]
        assert cleaned == "__CODE_BLOCK_0__\nProse. More __CODE_BLOCK_1__ here."

    def test_tilde_opener_closed_by_longer_tilde_fence(self):
        content = "~~~\ncode\n~~~~~\nProse. More ```x``` here."
        cleaned, blocks = extract_code_blocks(content)
        assert [b for _, b in blocks] == ["~~~\ncode\n~~~~~", "```x```"]
        assert cleaned == "__CODE_BLOCK_0__\nProse. More __CODE_BLOCK_1__ here."

    def test_prose_between_blocks_can_be_compressed(self):
        prose = " ".join(f"Prose sentence number {i} here." for i in range(12))
        content = "```\ncode_a = 1\n``````\n" + prose + "\n```python\ncode_b = 2\n```"
        out = extractive_compress(content, target_ratio=0.5)
        assert "code_a = 1" in out
        assert "code_b = 2" in out
        assert len(out) < len(content), repr(out)

    def test_round_trip_longer_closing_fence(self):
        content = "```\ncode_a = 1\n``````\nProse.\n````\nx\n```````\nEnd."
        cleaned, blocks = extract_code_blocks(content)
        for marker, block in blocks:
            cleaned = cleaned.replace(marker, block, 1)
        assert cleaned == content


class TestCompressionRatioConfidenceScale:
    def test_implementation_prompt_keeps_implementation_ratio(self):
        f = extract_features(prompt="implement a new feature to create the API")
        c = classify_task(f)
        assert c.primary_type == "implementation"
        assert c.confidence < 0.6  # share-based confidence is below old threshold
        assert select_compression_ratio(c, f) == pytest.approx(0.35)

    def test_diagnostic_prompt_keeps_diagnostic_ratio(self):
        f = extract_features(prompt="Debug the failing test in parser.py")
        c = classify_task(f)
        assert c.primary_type == "diagnostic"
        assert c.confidence < 0.6
        assert select_compression_ratio(c, f) == pytest.approx(0.12)

    def test_fix_prompt_keeps_fix_ratio(self):
        f = extract_features(prompt="fix the bug")
        c = classify_task(f)
        assert c.primary_type == "fix"
        assert select_compression_ratio(c, f) == pytest.approx(0.17)

    @pytest.mark.parametrize("prompt", ["", "hello there"])
    def test_no_keyword_prompt_falls_back_to_moderate_ratio(self, prompt):
        f = extract_features(prompt=prompt)
        c = classify_task(f)
        assert select_compression_ratio(c, f) == pytest.approx(0.25)

    def test_low_confidence_with_primary_keyword_support_keeps_default(self):
        c = TaskClassification(primary_type="implementation", confidence=0.45)
        f = TaskFeatures(prompt_signals={"implementation_score": 0.9})
        assert select_compression_ratio(c, f) == pytest.approx(0.35)

    def test_low_confidence_without_primary_keyword_support_is_moderate(self):
        c = TaskClassification(primary_type="diagnostic", confidence=0.45)
        f = TaskFeatures(prompt_signals={"fix_score": 0.9})
        assert select_compression_ratio(c, f) == pytest.approx(0.25)

    def test_adaptive_compressor_uses_type_ratio_for_clear_prompt(self, tmp_path):
        comp = AdaptiveCompressor(workspace_root=tmp_path, enable_logging=False)
        result = comp.compress(
            prompt="implement a new feature to create the API",
            context_files=["a.py"],
        )
        assert result.task_classification.primary_type == "implementation"
        assert result.compression_ratio == pytest.approx(0.35)


# ──────────── Review follow-up on PR #6779 (derived keyword forms) ────────────


class TestDerivedKeywordForms:
    def test_implementation_noun_scores_implementation(self):
        signals = _extract_prompt_signals("Finish the implementation of the parser")
        assert signals["implementation_score"] == pytest.approx(0.3)

    def test_implementation_noun_prompt_classification_and_ratio(self):
        # On master (substring matching) this prompt scored
        # implementation_score 0.3 but was still classified as "fix" by the
        # default file rule, with ratio 0.17. Restoring the keyword match
        # restores that behaviour; it does not by itself make the prompt
        # classify as "implementation".
        f = extract_features(prompt="Finish the implementation of the parser")
        c = classify_task(f)
        assert f.prompt_signals["implementation_score"] == pytest.approx(0.3)
        assert c.all_scores["implementation"] > 0
        assert c.primary_type == "fix"
        assert select_compression_ratio(c, f) == pytest.approx(0.25)

    @pytest.mark.parametrize(
        ("prompt", "key"),
        [
            ("implementations of the API", "implementation_score"),
            ("the improvement is needed", "refactor_score"),
            ("improvements to the module", "refactor_score"),
            ("apply the correction", "fix_score"),
            ("corrections for the docs", "fix_score"),
            ("start the debugger", "diagnostic_score"),
            ("creation of a new module", "implementation_score"),
            ("creations", "implementation_score"),
            ("addition of logging", "implementation_score"),
            ("additional logging", "implementation_score"),
            ("builders for the config", "implementation_score"),
            ("investigation of the crash", "diagnostic_score"),
            ("exploration of the codebase", "exploration_score"),
            ("comparison of the two options", "exploration_score"),
            ("an alternative approach", "exploration_score"),
            ("simplification of the parser", "refactor_score"),
            ("reorganization of the package", "refactor_score"),
            ("researchers found it", "exploration_score"),
            ("problematic behaviour", "diagnostic_score"),
            ("buggy output", "fix_score"),
        ],
    )
    def test_derived_forms_match(self, prompt, key):
        assert _extract_prompt_signals(prompt)[key] > 0

    @pytest.mark.parametrize(
        ("prompt", "key"),
        [
            ("Please debug the padding", "fix_score"),  # "bug" in "debug"
            ("Please debug the padding", "implementation_score"),  # "add"
            ("address the issue", "implementation_score"),
            ("addressing the issue", "implementation_score"),
            ("prefix the output", "fix_score"),
            ("fixture setup", "fix_score"),
            ("newsletter", "implementation_score"),
            ("renew the certificate", "implementation_score"),
        ],
    )
    def test_unrelated_substrings_still_rejected(self, prompt, key):
        assert _extract_prompt_signals(prompt)[key] == 0.0

    def test_debugger_counts_for_debug_not_bug(self):
        signals = _extract_prompt_signals("start the debugger")
        assert signals["diagnostic_score"] > 0
        assert signals["fix_score"] == 0.0

    @pytest.mark.parametrize(
        ("prompt", "score"),
        [
            ("bugfix for the parser", 0.6),  # both "fix" and "bug", as before
            ("apply the hotfix to login.py", 0.3),
            ("quickfix the header", 0.3),
        ],
    )
    def test_fix_compounds_still_match(self, prompt, score):
        assert _extract_prompt_signals(prompt)["fix_score"] == pytest.approx(score)


class TestNoKeywordCapNeedsWeakEvidence:
    def test_file_evidence_keeps_the_reference_ratio(self):
        features = TaskFeatures(
            files_to_modify=5, new_files_count=5, has_reference_impl=True
        )
        classification = classify_task(features)
        assert classification.primary_type == "implementation"
        assert classification.confidence == pytest.approx(1.0)
        assert select_compression_ratio(classification, features) == pytest.approx(0.5)


class TestTildeFenceSearch:
    def test_only_a_line_starting_run_opens_a_block(self):
        fence = "~~~python\nx = 1\n~~~"
        cleaned, blocks = extract_code_blocks(f"a ~~~ b\n    ~~~\n{fence}\nafter")
        assert [block for _, block in blocks] == [fence]
        assert cleaned.startswith("a ~~~ b\n    ~~~\n")
