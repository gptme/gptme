"""Tests for the gptme anti-slop detector and quality gate."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from gptme.anti_slop import (
    DEFAULT_MODE,
    MIN_WORDS_FOR_GATE,
    MODES,
    detect_smells,
    evaluate_gate,
)
from gptme.cli.cmd_slop import slop as anti_slop

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Minimal clean text that clears the MIN_WORDS_FOR_GATE threshold (≥20 words).
_CLEAN_20W = (
    "The selector claims task work through a coordination claim and exits cleanly "
    "when the claim is denied by another active session holder."
)

# Dense-slop text that clears the threshold and scores high.
_SLOP_20W = (
    "Certainly! It's worth noting that we delve into a rich tapestry of ideas "
    "in order to navigate the complexities of the ever-evolving landscape here."
)

_SUPPRESSION_NOTICE = "(gate suppressed by --no-fail; exit 0)"

# ---------------------------------------------------------------------------
# detect_smells
# ---------------------------------------------------------------------------


def test_detect_clean_text_scores_zero():
    report = detect_smells(
        "The selector claims task work through coordination and exits when "
        "the claim is denied."
    )
    assert report["weighted_score"] == 0.0
    assert report["total_hits"] == 0


def test_detect_high_confidence_tells():
    report = detect_smells(
        "It's worth noting that we delve into a rich tapestry of ideas."
    )
    labels = {h["label"] for h in report["hits"]}
    assert "delve" in labels
    assert "it's worth noting" in labels
    assert report["weighted_score"] > 0


@pytest.mark.parametrize(
    "phrase",
    [
        "It's worth noting that the cache is cold.",
        "It's important to note that the cache is cold.",
        "It's not just fast, it's small.",
        "This isn't just fast but small.",
        "I'd be happy to look at the cache.",
        "Here's the thing about the cache.",
        "Let's explore the cache.",
    ],
)
def test_detect_typographic_apostrophe_like_straight(phrase):
    report = detect_smells(phrase)
    assert report["total_hits"] == 1
    assert detect_smells(phrase.replace("'", "’")) == report


def test_detect_em_dash_tolerance():
    # 100 words of clean text with 6 em-dashes
    text = ("word " * 100).strip() + " — " * 6
    # Tight tolerance (1/1k) → excess dashes flagged
    r_strict = detect_smells(text, em_dash_tolerance=1.0)
    # Loose tolerance (8/1k) → fewer excess
    r_relaxed = detect_smells(text, em_dash_tolerance=8.0)
    strict_em = r_strict.get("by_category", {}).get("em_dash", 0)
    relaxed_em = r_relaxed.get("by_category", {}).get("em_dash", 0)
    assert relaxed_em <= strict_em


def test_gate_relaxed_single_em_dash_short_paragraph():
    # Regression: round(tolerated) → 0 for short texts made even 1 em dash
    # count as excess in relaxed mode, WARNing when it should PASS.
    # 45-word paragraph with exactly one em dash — relaxed mode should pass.
    text = (
        "The compiler generates IR from the AST in a single forward pass. "
        "Each node is visited exactly once — the visitor accumulates register "
        "assignments and emits instructions as it goes. Jumps and branch targets "
        "are patched in a second fixup pass after all instructions are emitted."
    )
    r = evaluate_gate(text, mode="relaxed")
    assert r["status"] == "pass", (
        f"Expected pass for 1 em dash in ~45 words (relaxed), got {r['status']!r} "
        f"(score={r['smell_report']['weighted_score']})"
    )


def test_gate_strict_rounding_does_not_flip_gate():
    # Regression: rounding em_excess to 2 dp before scoring changed gate decisions.
    # 91 words, 1 em dash, strict mode (em_tol=3/1k, warn=8):
    #   exact excess = 1 - 0.273 = 0.727; score = 0.727 × (1000/91) ≈ 7.99 → PASS
    #   rounded excess = 0.73;            score = 0.73  × (1000/91) ≈ 8.02 → WARN (wrong)
    text = " ".join(["word"] * 90) + " — sentence"
    r = evaluate_gate(text, mode="strict")
    assert r["status"] == "pass", (
        f"Expected pass for 1 em dash in 91 words (strict), got {r['status']!r} "
        f"(score={r['smell_report']['weighted_score']})"
    )


@pytest.mark.parametrize(
    ("word_count", "tolerance", "expected_excess"),
    [(100, 8.0, 0.2), (333, 3.0, 0.001)],
)
def test_gate_fractional_excess_is_reported(
    word_count: int, tolerance: float, expected_excess: float
):
    # Every positive score contribution must remain positive in the report,
    # including values below two decimal places.
    text = " ".join(["word"] * (word_count - 1)) + " — sentence"
    r = detect_smells(text, em_dash_tolerance=tolerance)
    em_hits = [h for h in r["hits"] if h["category"] == "em_dash"]
    assert len(em_hits) == 1
    assert em_hits[0]["count"] == pytest.approx(expected_excess)
    assert r["by_category"]["em_dash"] == pytest.approx(expected_excess)
    assert r["total_hits"] == pytest.approx(expected_excess)


def test_detect_returns_word_count():
    report = detect_smells("one two three four five")
    assert report["word_count"] == 5


# ---------------------------------------------------------------------------
# evaluate_gate — short text / empty input
# ---------------------------------------------------------------------------


def test_gate_skips_short_text():
    """Texts below MIN_WORDS_FOR_GATE return status='skip'."""
    report = evaluate_gate("too short")
    assert report["status"] == "skip"
    assert str(MIN_WORDS_FOR_GATE) in report["reason"]


def test_gate_skips_empty_text():
    report = evaluate_gate("")
    assert report["status"] == "skip"
    assert report["smell_report"]["word_count"] == 0


def test_gate_skips_at_boundary():
    # Exactly MIN_WORDS_FOR_GATE - 1 words → skip
    text = " ".join(["word"] * (MIN_WORDS_FOR_GATE - 1))
    assert evaluate_gate(text)["status"] == "skip"

    # Exactly MIN_WORDS_FOR_GATE words → scored (pass for clean text)
    text = " ".join(["word"] * MIN_WORDS_FOR_GATE)
    assert evaluate_gate(text)["status"] == "pass"


def test_gate_fails_short_dense_slop():
    """A short text that already exceeds the fail threshold is a confident
    fail, not a skip — the word-count minimum must not suppress dense slop."""
    report = evaluate_gate(
        "It's worth noting we delve into the tapestry of innovation."
    )
    assert report["status"] == "fail"
    assert report["smell_report"]["word_count"] < MIN_WORDS_FOR_GATE


def test_gate_skips_short_single_soft_tell():
    """A single soft (weight-1) tell in short text must not fail: the per-1k
    extrapolation is unreliable below the word-count minimum, and one word
    like "robust" in ordinary prose is not slop."""
    report = evaluate_gate("We built a robust pipeline for handling retries.")
    assert report["status"] == "skip"
    assert report["smell_report"]["word_count"] < MIN_WORDS_FOR_GATE
    assert report["smell_report"]["total_hits"] >= 1


def test_gate_fails_short_combined_tells():
    """A short text whose combined tell weights sum to >= 3 (e.g. one
    weight-2 plus one weight-1 tell) exceeds the fail threshold and fails,
    even though no single tell is high-confidence (weight >= 3)."""
    report = evaluate_gate("This underscores our robust framework for shipping.")
    assert report["status"] == "fail"
    assert report["smell_report"]["word_count"] < MIN_WORDS_FOR_GATE
    hits = report["smell_report"]["hits"]
    assert all(h["weight"] < 3 for h in hits)
    assert sum(h["weight"] for h in hits) >= 3


def test_gate_fails_short_three_soft_tells():
    """Pin the deliberate weight-agnostic policy: three distinct weight-1
    tells in short text fail, same as weight-2 + weight-1. Short text dense
    enough to hit three curated slop tells is dense slop by definition —
    the evidence gate corroborates the extrapolated score regardless of the
    weight mix."""
    report = evaluate_gate("Our robust, seamless, comprehensive platform.")
    assert report["status"] == "fail"
    assert report["smell_report"]["word_count"] < MIN_WORDS_FOR_GATE
    hits = report["smell_report"]["hits"]
    assert len(hits) >= 3
    assert all(h["weight"] == 1 for h in hits)


def test_gate_skips_short_artifact_only_evidence():
    """Cadence/punctuation artifacts are not corroborating tells. Below the
    word-count minimum the em-dash tolerance rounds to zero, so a short text
    dense in em-dashes or staccato would otherwise reach an evidence weight of
    3+ without a single curated slop tell and be failed on extrapolation
    alone."""
    text = "Build it — ship it — merge it — learn fast. Ship more. Iterate."
    report = evaluate_gate(text)
    assert report["status"] == "skip"
    assert report["smell_report"]["word_count"] < MIN_WORDS_FOR_GATE
    # The artifacts are present and scored, but only artifact hits exist.
    hits = report["smell_report"]["hits"]
    assert hits
    assert all(h["category"] in ("em_dash", "staccato") for h in hits)


def test_staccato_no_false_positive_on_technical_doc_sentences():
    """Technical documentation sentences of up to 8 words must not trigger staccato.
    A run of three ≤8-word sentences used to fire because STACCATO_MAX_WORDS
    was 8; lowering it to 7 excludes normal doc sentences while still catching
    genuine punchy slop."""
    # Sentences with 8, 6, and 8 words — normal technical documentation style
    tech_doc = (
        "The function returns a sorted list of integers. "
        "Pass --verbose to enable debug output. "
        "Exit code 0 means success, 1 means failure."
    )
    report = evaluate_gate(tech_doc)
    assert report["status"] in ("pass", "skip"), (
        f"technical doc sentences (≤8 words) should not fail staccato: {report}"
    )
    staccato_hits = [
        h for h in report["smell_report"]["hits"] if h["category"] == "staccato"
    ]
    assert not staccato_hits, (
        f"staccato false positive on technical docs: {staccato_hits}"
    )

    # Real slop still triggers (5, 4, and 6 word short punchy sentences)
    slop = "It works well every time. It scales up fast. It delivers clean results every day."
    report_slop = detect_smells(slop)
    staccato_slop = [h for h in report_slop["hits"] if h["category"] == "staccato"]
    assert staccato_slop, (
        "staccato should still fire on genuinely short punchy sentences"
    )


@pytest.mark.parametrize(
    "text",
    [
        # One ordinary sentence: abbreviation periods are not sentence ends.
        (
            "Our team rewrote the scheduler so that every queued job gets retried "
            "with exponential backoff, e.g. after a transient network failure, i.e. "
            "a DNS flap or a reset socket from the upstream provider."
        ),
        # Version strings and file names contain periods too.
        (
            "Upgrade to gptme v0.35.2.dev20261019 and edit gptme.toml before "
            "restarting the server so the new provider settings are picked up "
            "by every running agent on the host."
        ),
    ],
)
def test_staccato_ignores_non_terminal_periods(text):
    """Periods inside abbreviations, versions and file names do not end sentences."""
    hits = detect_smells(text)["hits"]
    assert not [h for h in hits if h["category"] == "staccato"], hits
    assert evaluate_gate(text)["status"] == "pass"


@pytest.mark.parametrize("abbreviation", ["e.g.", "i.e.", "etc.", "vs.", "cf.", "E.G."])
def test_staccato_preserves_abbreviation_separated_clauses(abbreviation):
    text = (
        f"Use {abbreviation} after resets {abbreviation} network faults {abbreviation} "
        "while checking logs and recording detailed diagnostics for every retry "
        "attempt on the production server."
    )
    hits = detect_smells(text)["hits"]
    assert not [h for h in hits if h["category"] == "staccato"], hits
    assert evaluate_gate(text)["status"] == "pass"


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ('"', '"'),
        ("'", "'"),
        ("“", "”"),
        ("‘", "’"),
        ("(", ")"),
        ("**", "**"),
        ("_", "_"),
        ("`", "`"),
        ("~~", "~~"),
        ("**“", "”**"),
    ],
)
@pytest.mark.parametrize("terminator", [".", "!", "?"])
def test_staccato_detects_formatted_sentences(opening, closing, terminator):
    sentences = [
        "It works well every single time",
        "It scales up fast under heavy load",
        "It delivers clean results every single day",
    ]
    text = " ".join(f"{opening}{s}{terminator}{closing}" for s in sentences)
    hits = detect_smells(text)["hits"]
    assert [h for h in hits if h["category"] == "staccato"], hits
    assert evaluate_gate(text)["status"] == "fail"


@pytest.mark.parametrize("terminator", ["!", "?", ".!", ".?", "...?"])
def test_staccato_abbreviation_prefix_does_not_hide_other_terminators(terminator):
    text = terminator.join(
        [
            "It handles retries and resets etc",
            " It scales up fast under heavy load",
            " It delivers clean results every single day",
            "",
        ]
    )
    assert evaluate_gate(text)["status"] == "fail"


@pytest.mark.timeout(5)
def test_staccato_handles_long_non_terminal_punctuation_run():
    text = "a" + "." * 100_000 + "b"
    assert not [h for h in detect_smells(text)["hits"] if h["category"] == "staccato"]


# ---------------------------------------------------------------------------
# evaluate_gate — scoring and modes
# ---------------------------------------------------------------------------


def test_gate_passes_clean_text():
    report = evaluate_gate(_CLEAN_20W)
    assert report["status"] == "pass"


def test_gate_default_mode_is_balanced():
    report = evaluate_gate(_CLEAN_20W)
    assert report["mode"] == DEFAULT_MODE == "balanced"
    assert report["thresholds"]["warn"] == MODES["balanced"]["warn"]
    assert report["thresholds"]["fail"] == MODES["balanced"]["fail"]


def test_gate_fails_on_dense_tells():
    report = evaluate_gate(_SLOP_20W)
    assert report["status"] == "fail"


def test_gate_mode_strict_lower_thresholds():
    r = evaluate_gate(_CLEAN_20W, mode="strict")
    assert r["thresholds"]["warn"] == MODES["strict"]["warn"]
    assert r["thresholds"]["warn"] < MODES["balanced"]["warn"]


def test_gate_mode_relaxed_higher_thresholds():
    r = evaluate_gate(_CLEAN_20W, mode="relaxed")
    assert r["thresholds"]["warn"] == MODES["relaxed"]["warn"]
    assert r["thresholds"]["warn"] > MODES["balanced"]["warn"]


def test_gate_explicit_threshold_overrides_mode():
    r = evaluate_gate(
        _CLEAN_20W, mode="strict", warn_threshold=999.0, fail_threshold=1000.0
    )
    assert r["thresholds"]["warn"] == 999.0
    assert r["thresholds"]["fail"] == 1000.0


def test_gate_rejects_inverted_thresholds():
    with pytest.raises(ValueError, match="fail_threshold"):
        evaluate_gate(_CLEAN_20W, warn_threshold=5.0, fail_threshold=5.0)


def test_gate_rejects_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode"):
        evaluate_gate(_CLEAN_20W, mode="typo")


def test_gate_report_structure():
    r = evaluate_gate(_CLEAN_20W)
    assert set(r) >= {"status", "reason", "mode", "thresholds", "smell_report"}
    assert set(r["thresholds"]) >= {"warn", "fail", "em_dash_tolerance"}


# ---------------------------------------------------------------------------
# CLI (gptme slop check)
# ---------------------------------------------------------------------------


def test_cli_check_clean_text():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", _CLEAN_20W])
    assert result.exit_code == 0
    assert "PASS" in result.output


def test_cli_check_skips_short_text():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", "Too short."])
    assert result.exit_code == 0
    assert "SKIP" in result.output


@pytest.mark.parametrize(
    ("word_count", "mode", "expected_count"),
    [(100, "relaxed", "0.2"), (333, "strict", "0.001")],
)
def test_cli_check_formats_fractional_em_dash_count(
    word_count: int, mode: str, expected_count: str
):
    text = " ".join(["word"] * (word_count - 1)) + " — sentence"
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", text, "--mode", mode])
    assert result.exit_code == 0
    assert f"hits: {expected_count}" in result.output
    assert f"em-dash abuse                x{expected_count}" in result.output


def test_cli_check_fails_on_slop():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", _SLOP_20W])
    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_cli_check_fails_short_dense_slop():
    runner = CliRunner()
    result = runner.invoke(
        anti_slop,
        [
            "check",
            "--text",
            "It's worth noting we delve into the tapestry of innovation.",
        ],
    )
    assert result.exit_code == 1
    assert "FAIL" in result.output


def test_cli_check_no_fail_always_exits_zero():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", _SLOP_20W, "--no-fail"])
    assert result.exit_code == 0
    assert "FAIL" in result.stdout
    assert _SUPPRESSION_NOTICE in result.stderr
    assert _SUPPRESSION_NOTICE not in result.stdout


def test_cli_check_no_fail_json_preserves_fail_status():
    runner = CliRunner()
    result = runner.invoke(
        anti_slop, ["check", "--text", _SLOP_20W, "--no-fail", "--json"]
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["status"] == "fail"
    assert _SUPPRESSION_NOTICE in result.stderr
    assert _SUPPRESSION_NOTICE not in result.stdout


def test_cli_check_emits_no_suppression_notice_without_override():
    runner = CliRunner()
    failing = runner.invoke(anti_slop, ["check", "--text", _SLOP_20W])
    assert failing.exit_code == 1
    assert _SUPPRESSION_NOTICE not in failing.stderr
    assert _SUPPRESSION_NOTICE not in failing.stdout

    clean = runner.invoke(anti_slop, ["check", "--text", _CLEAN_20W, "--no-fail"])
    assert clean.exit_code == 0
    assert _SUPPRESSION_NOTICE not in clean.stderr
    assert _SUPPRESSION_NOTICE not in clean.stdout


def test_cli_check_json_output():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", _CLEAN_20W, "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert "status" in data
    assert "smell_report" in data


def test_cli_check_mode_strict():
    runner = CliRunner()
    result = runner.invoke(
        anti_slop, ["check", "--text", _CLEAN_20W, "--mode", "strict", "--json"]
    )
    data = json.loads(result.output)
    assert data["mode"] == "strict"
    assert data["thresholds"]["warn"] == MODES["strict"]["warn"]


def test_cli_check_invalid_thresholds_raises_usage_error():
    runner = CliRunner()
    result = runner.invoke(
        anti_slop,
        [
            "check",
            "--text",
            _CLEAN_20W,
            "--warn-threshold",
            "5",
            "--fail-threshold",
            "5",
        ],
    )
    assert result.exit_code != 0
    assert "Error" in result.output


def test_cli_check_negative_top_rejected():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "--text", _CLEAN_20W, "--top", "-1"])
    assert result.exit_code != 0


def test_cli_check_file(tmp_path):
    p = tmp_path / "draft.md"
    p.write_text(_CLEAN_20W + "\n")
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", str(p)])
    assert result.exit_code == 0
    assert "PASS" in result.output


def test_cli_check_stdin():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check"], input=_CLEAN_20W + "\n")
    assert result.exit_code == 0


def test_cli_check_stdin_dash():
    runner = CliRunner()
    result = runner.invoke(anti_slop, ["check", "-"], input=_CLEAN_20W + "\n")
    assert result.exit_code == 0
    assert "PASS" in result.output
