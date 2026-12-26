"""Tests for the eval leaderboard aggregation module."""

import csv
import json
from pathlib import Path

import pytest

from gptme.eval.leaderboard import (
    aggregate_per_test,
    aggregate_results,
    compute_rate_trends,
    format_csv_table,
    format_html_page,
    format_json,
    format_markdown_table,
    format_per_test_html,
    format_per_test_markdown,
    format_rst_table,
    format_trends_html,
    generate_leaderboard,
    load_results,
    main,
    normalize_model,
    parse_model_format,
    wilson_lower_bound,
)


def test_parse_model_format_with_at():
    """Model names with @format should be split."""
    model, fmt = parse_model_format("anthropic/claude-3-5-haiku@markdown", "")
    assert model == "anthropic/claude-3-5-haiku"
    assert fmt == "markdown"


def test_parse_model_format_without_at():
    """Model names without @format use the format column."""
    model, fmt = parse_model_format("anthropic/claude-3-5-haiku", "tool")
    assert model == "anthropic/claude-3-5-haiku"
    assert fmt == "tool"


def test_parse_model_format_empty():
    """Model with no format info."""
    model, fmt = parse_model_format("openai/gpt-4o", "")
    assert model == "openai/gpt-4o"
    assert fmt == ""


def test_normalize_model():
    """Known models get human-readable names."""
    assert normalize_model("openai/gpt-4o") == "GPT-4o"
    assert normalize_model("anthropic/claude-sonnet-4-20250514") == "Claude Sonnet 4"
    assert normalize_model("anthropic/claude-sonnet-4-5") == "Claude Sonnet 4.5"
    assert normalize_model("openrouter/openai/gpt-4o-mini") == "GPT-4o Mini (OR)"
    # Unknown models pass through unchanged
    assert normalize_model("some/unknown-model") == "some/unknown-model"


def test_normalize_model_keeps_provider_pin_readable():
    """A provider pin resolves its base name and keeps the pin as a tag."""
    # parse_model_format keeps a non-format '@suffix' in the name, so the
    # leaderboard must still resolve the human-readable base (gptme#5127).
    assert normalize_model("openrouter/z-ai/glm-5@z-ai") == "GLM-5 (@z-ai)"
    # A tool-format suffix is not a provider pin and never reaches display.
    assert normalize_model("openai/gpt-4o@tool") == "GPT-4o"
    # An unpinned row keeps the bare display name.
    assert normalize_model("openrouter/z-ai/glm-5") == "GLM-5"


def _create_eval_results(tmp_path: Path, runs: list[dict]) -> Path:
    """Helper to create eval results directory structure."""
    for run in runs:
        run_dir = tmp_path / run["dir"]
        run_dir.mkdir(parents=True, exist_ok=True)
        csv_path = run_dir / "eval_results.csv"
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Model",
                    "Tool Format",
                    "Test",
                    "Passed",
                    "Total Duration",
                    "Generation Time",
                    "Run Time",
                    "Eval Time",
                    "Commit Hash",
                    "Log Dir",
                    "Workspace Dir",
                ],
            )
            writer.writeheader()
            for row in run["rows"]:
                writer.writerow(
                    {
                        "Model": row[0],
                        "Tool Format": row[1],
                        "Test": row[2],
                        "Passed": row[3],
                        "Total Duration": "10.0",
                        "Generation Time": "10.0",
                        "Run Time": "0.0",
                        "Eval Time": "0.0",
                        "Commit Hash": "abc123",
                        "Log Dir": "/tmp/logs",
                        "Workspace Dir": "/tmp/ws",
                    }
                )
    return tmp_path


def test_load_results(tmp_path):
    """Loading results from CSV files."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "false"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    assert len(results) == 2
    assert results[0]["model"] == "openai/gpt-4o"
    assert results[0]["passed"] is True
    assert results[1]["passed"] is False


def test_load_results_model_at_format(tmp_path):
    """Loading results with @format in model name."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o@tool", "", "hello", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    assert len(results) == 1
    assert results[0]["model"] == "openai/gpt-4o"
    assert results[0]["format"] == "tool"


def test_aggregate_best_format(tmp_path):
    """Aggregation picks the best format per model."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    # markdown format: 4/5 pass
                    ("model-a", "markdown", "hello", "true"),
                    ("model-a", "markdown", "prime100", "true"),
                    ("model-a", "markdown", "hello-patch", "true"),
                    ("model-a", "markdown", "hello-ask", "true"),
                    ("model-a", "markdown", "fix-bug", "false"),
                    # tool format: 2/5 pass
                    ("model-a", "tool", "hello", "true"),
                    ("model-a", "tool", "prime100", "false"),
                    ("model-a", "tool", "hello-patch", "true"),
                    ("model-a", "tool", "hello-ask", "false"),
                    ("model-a", "tool", "fix-bug", "false"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    assert len(ranked) == 1
    assert ranked[0]["format"] == "markdown"
    assert ranked[0]["pass_rate"] == pytest.approx(0.8)


def test_aggregate_latest_result_wins(tmp_path):
    """Later runs override earlier runs for the same test."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1_early",
                "rows": [
                    ("model-a", "markdown", "hello", "false"),
                    ("model-a", "markdown", "prime100", "false"),
                    ("model-a", "markdown", "hello-patch", "false"),
                    ("model-a", "markdown", "hello-ask", "false"),
                    ("model-a", "markdown", "fix-bug", "false"),
                ],
            },
            {
                "dir": "run2_later",
                "rows": [
                    ("model-a", "markdown", "hello", "true"),
                    ("model-a", "markdown", "prime100", "true"),
                    ("model-a", "markdown", "hello-patch", "true"),
                    ("model-a", "markdown", "hello-ask", "true"),
                    ("model-a", "markdown", "fix-bug", "true"),
                ],
            },
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    assert ranked[0]["pass_rate"] == 1.0


def test_aggregate_min_tests_filter(tmp_path):
    """Models with too few tests are excluded."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("model-a", "markdown", "hello", "true"),
                    ("model-a", "markdown", "prime100", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=5)
    assert len(ranked) == 0
    ranked = aggregate_results(results, min_tests=2)
    assert len(ranked) == 1


def test_format_rst_table(tmp_path):
    """RST table output format."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "true"),
                    ("openai/gpt-4o", "markdown", "hello-patch", "false"),
                    ("openai/gpt-4o", "markdown", "hello-ask", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    table = format_rst_table(ranked)
    assert "GPT-4o" in table
    assert "markdown" in table
    assert "3/4" in table


def test_format_markdown_table(tmp_path):
    """Markdown table output format."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "true"),
                    ("openai/gpt-4o", "markdown", "hello-patch", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    table = format_markdown_table(ranked)
    assert "| GPT-4o |" in table
    assert "| Model |" in table


def test_empty_results_dir(tmp_path):
    """Empty results directory returns empty list."""
    results = load_results(tmp_path)
    assert results == []


def test_load_results_missing_dir(tmp_path):
    """Missing results directory returns empty list (no crash)."""
    missing = tmp_path / "does_not_exist"
    results = load_results(missing)
    assert results == []


def test_format_rst_table_wide_overall(tmp_path):
    """RST table Overall column must not overflow for models with ≥10 tests."""
    rows = [
        ("openai/gpt-4o", "markdown", f"test-{i}", "true" if i % 3 != 0 else "false")
        for i in range(15)
    ]
    _create_eval_results(tmp_path, [{"dir": "run1", "rows": rows}])
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=5)
    table = format_rst_table(ranked)

    # Verify every data row fits within the separator width
    lines = table.splitlines()
    sep_len = len(lines[0])
    for line in lines[3:-1]:  # skip header sep, header, second sep, footer sep
        assert len(line) <= sep_len, f"Row too wide: {line!r}"


def test_format_csv_table(tmp_path):
    """CSV output format produces valid CSV with expected columns."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "true"),
                    ("openai/gpt-4o", "markdown", "hello-patch", "false"),
                    ("openai/gpt-4o", "markdown", "hello-ask", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    output = format_csv_table(ranked)
    rows = list(csv.reader(output.splitlines()))
    assert rows[0] == [
        "Model",
        "Format",
        "Passed",
        "Total",
        "Pass Rate",
        "Basic",
        "Practical",
    ]
    assert rows[1][0] == "GPT-4o"
    assert rows[1][1] == "markdown"
    assert rows[1][2] == "3"  # passed
    assert rows[1][3] == "4"  # total


def test_format_rst_table_unknown_model_no_overflow(tmp_path):
    """RST table adapts column width for unknown models with long API paths."""
    long_model = "openrouter/provider/a-very-long-model-name-that-exceeds-35-chars"
    rows = [(long_model, "tool", f"test-{i}", "true") for i in range(5)]
    _create_eval_results(tmp_path, [{"dir": "run1", "rows": rows}])
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=5)
    table = format_rst_table(ranked)
    assert long_model in table  # full name not truncated
    # Verify every data row fits within the separator width
    lines = table.splitlines()
    sep_len = len(lines[0])
    for line in lines[3:-1]:
        assert len(line) <= sep_len, f"Row too wide: {line!r}"


def test_aggregate_tiebreak_by_total_tests(tmp_path):
    """On equal pass rates, prefer the format/model with more tests."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    # model-a: markdown 2/2, tool 4/4 — equal 100% but tool has more tests
                    ("model-a", "markdown", "hello", "true"),
                    ("model-a", "markdown", "prime100", "true"),
                    ("model-a", "tool", "hello", "true"),
                    ("model-a", "tool", "prime100", "true"),
                    ("model-a", "tool", "hello-patch", "true"),
                    ("model-a", "tool", "hello-ask", "true"),
                    # model-b: 3/4 (75%) — lower pass rate
                    ("model-b", "markdown", "hello", "true"),
                    ("model-b", "markdown", "prime100", "true"),
                    ("model-b", "markdown", "hello-patch", "true"),
                    ("model-b", "markdown", "hello-ask", "false"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=2)
    # model-a should be first (higher pass rate)
    assert ranked[0]["model"] == "model-a"
    # tool format selected for model-a because it has more tests (4 > 2) at equal pass rate
    assert ranked[0]["format"] == "tool"
    assert ranked[0]["total_tests"] == 4
    # model-b is second
    assert ranked[1]["model"] == "model-b"


def test_wilson_ranking_prefers_high_coverage(tmp_path):
    """Model with many tests and 95% rate should rank above one with few tests at 100%.

    This tests the Wilson score ranking: a model tested on 20 tests at 95%
    is more credibly strong than one tested on 4 tests at 100%.
    """
    rows = [("model-a", "tool", f"test-a-{i}", "true") for i in range(4)] + [
        ("model-b", "tool", f"test-b-{i}", "true" if i > 0 else "false")
        for i in range(20)
    ]

    _create_eval_results(tmp_path, [{"dir": "run1", "rows": rows}])
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=4)

    assert len(ranked) == 2
    # model-b (95%, 20 tests) should rank above model-a (100%, 4 tests)
    assert ranked[0]["model"] == "model-b"
    assert ranked[1]["model"] == "model-a"
    # Both should have ranking_score
    assert "ranking_score" in ranked[0]
    assert ranked[0]["ranking_score"] > ranked[1]["ranking_score"]


def test_wilson_ranking_same_coverage(tmp_path):
    """With similar test counts, raw pass rate still dominates ranking."""
    rows = [("model-a", "tool", f"test-a-{i}", "true") for i in range(10)] + [
        ("model-b", "tool", f"test-b-{i}", "true" if i < 8 else "false")
        for i in range(10)
    ]

    _create_eval_results(tmp_path, [{"dir": "run1", "rows": rows}])
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=4)

    assert len(ranked) == 2
    # model-a (100%, 10 tests) should still rank above model-b (80%, 10 tests)
    assert ranked[0]["model"] == "model-a"
    assert ranked[1]["model"] == "model-b"


def test_suite_classification(tmp_path):
    """Tests are correctly classified into basic and practical suites."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    # Basic tests
                    ("model-a", "markdown", "hello", "true"),
                    ("model-a", "markdown", "prime100", "true"),
                    ("model-a", "markdown", "fix-bug", "true"),
                    # Practical tests
                    ("model-a", "markdown", "build-api", "true"),
                    ("model-a", "markdown", "rename-function", "false"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    assert len(ranked) == 1
    assert ranked[0]["basic_passed"] == 3
    assert ranked[0]["basic_total"] == 3
    assert ranked[0]["practical_passed"] == 1
    assert ranked[0]["practical_total"] == 2


def test_format_json(tmp_path):
    """JSON output format produces valid JSON with expected structure."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "true"),
                    ("openai/gpt-4o", "markdown", "build-api", "false"),
                    ("openai/gpt-4o", "markdown", "hello-patch", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    output = format_json(ranked)
    data = json.loads(output)
    assert "models" in data
    assert len(data["models"]) == 1
    model = data["models"][0]
    assert model["model"] == "openai/gpt-4o"
    assert model["display_name"] == "GPT-4o"
    assert model["format"] == "markdown"
    assert model["pass_rate"] == 0.75
    assert model["total_passed"] == 3
    assert model["total_tests"] == 4
    assert model["basic"]["passed"] == 3
    assert model["basic"]["total"] == 3
    assert model["practical"]["passed"] == 0
    assert model["practical"]["total"] == 1


def test_generate_leaderboard_markdown(tmp_path):
    """generate_leaderboard() produces markdown output."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "true"),
                    ("openai/gpt-4o", "tool", "hello-patch", "false"),
                ],
            }
        ],
    )
    output = generate_leaderboard(
        results_dir=tmp_path,
        output_format="markdown",
        min_tests=3,
    )
    assert "| GPT-4o |" in output
    assert "3/4" in output


def test_generate_leaderboard_json(tmp_path):
    """generate_leaderboard() produces valid JSON output."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "false"),
                    ("openai/gpt-4o", "tool", "hello-patch", "true"),
                ],
            }
        ],
    )
    output = generate_leaderboard(
        results_dir=tmp_path,
        output_format="json",
        min_tests=3,
    )
    data = json.loads(output)
    assert data["models"][0]["pass_rate"] == 0.75


def test_generate_leaderboard_invalid_format(tmp_path):
    """generate_leaderboard() raises ValueError for unknown format strings."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "false"),
                    ("openai/gpt-4o", "tool", "hello-patch", "true"),
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="Unknown format"):
        generate_leaderboard(
            results_dir=tmp_path,
            output_format="xml",
            min_tests=3,
        )


def test_format_html_page(tmp_path):
    """HTML output produces a self-contained page with expected structure."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "markdown", "hello", "true"),
                    ("openai/gpt-4o", "markdown", "prime100", "true"),
                    ("openai/gpt-4o", "markdown", "hello-patch", "false"),
                    ("openai/gpt-4o", "markdown", "hello-ask", "true"),
                    ("anthropic/claude-sonnet-4-20250514", "tool", "hello", "true"),
                    ("anthropic/claude-sonnet-4-20250514", "tool", "prime100", "true"),
                    (
                        "anthropic/claude-sonnet-4-20250514",
                        "tool",
                        "hello-patch",
                        "true",
                    ),
                    ("anthropic/claude-sonnet-4-20250514", "tool", "hello-ask", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    html = format_html_page(ranked)
    # Valid HTML structure
    assert "<!DOCTYPE html>" in html
    assert "<title>gptme Eval Leaderboard</title>" in html
    assert "</html>" in html
    # Contains model names (normalized)
    assert "GPT-4o" in html
    assert "Claude Sonnet 4" in html
    # Contains pass rate badges
    assert "badge-green" in html
    # Contains ranking numbers
    assert "<td class='rank'>1</td>" in html
    assert "<td class='rank'>2</td>" in html
    # Claude should be #1 (100% > 75%)
    assert html.index("Claude Sonnet 4") < html.index("GPT-4o")


def test_format_html_escapes_model_names(tmp_path):
    """HTML output escapes special characters in model names."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("some/<script>evil</script>", "tool", f"test-{i}", "true")
                    for i in range(5)
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    output = format_html_page(ranked)
    # The model name must be escaped — no raw <script>evil</script> in data cells
    assert "<script>evil</script>" not in output
    assert "&lt;script&gt;" in output
    # data-model attribute must also be escaped (single-quote injection risk)
    assert "data-model='some/&lt;script&gt;evil&lt;/script&gt;'" in output


def test_format_html_escapes_single_quote_in_data_model(tmp_path):
    """data-model attribute value escapes single quotes to prevent attribute injection."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("vendor/model's-name", "tool", f"test-{i}", "true")
                    for i in range(5)
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    output = format_html_page(ranked)
    # Raw single quote must not appear in the data-model attribute value
    assert "data-model='vendor/model's-name'" not in output
    # Must be escaped as &#x27;
    assert "&#x27;" in output


def test_format_html_interactive_features(tmp_path):
    """HTML output includes interactive sort/filter features."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [("model-a", "tool", f"test-{i}", "true") for i in range(5)]
                + [("model-b", "tool", f"test-{i}", "false") for i in range(5)],
            }
        ],
    )
    results = load_results(tmp_path)
    ranked = aggregate_results(results, min_tests=3)
    output = format_html_page(ranked)
    # Search input
    assert 'id="search"' in output
    assert 'placeholder="Filter models..."' in output
    # Sortable headers with data-sort attributes
    assert 'data-sort="rate"' in output
    assert 'data-sort="model"' in output
    # Data attributes on rows for JS sorting
    assert "data-rate=" in output
    assert "data-model=" in output
    # JavaScript included
    assert "sortTable" in output
    assert "filterRows" in output


def test_main_graceful_on_missing_results(tmp_path, capsys, monkeypatch):
    """CLI main() prints placeholder instead of crashing when no results exist."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "leaderboard",
            "--results-dir",
            str(tmp_path / "nonexistent"),
            "--format",
            "rst",
        ],
    )
    # main() should not raise or sys.exit
    main()
    captured = capsys.readouterr()
    assert "No eval results available" in captured.out


def test_generate_leaderboard_html(tmp_path):
    """generate_leaderboard() with html format produces valid HTML."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "true"),
                    ("openai/gpt-4o", "tool", "hello-patch", "false"),
                ],
            }
        ],
    )
    output = generate_leaderboard(
        results_dir=tmp_path,
        output_format="html",
        min_tests=3,
    )
    assert "<!DOCTYPE html>" in output
    assert "GPT-4o" in output
    assert "gptme Eval Leaderboard" in output
    assert "gptme-eval --leaderboard --leaderboard-format html" in output


def test_format_trends_html_uses_gptme_eval_cli(tmp_path):
    """Trends HTML uses the real gptme-eval CLI in its footer."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "20260401-120000",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "false"),
                ],
            },
            {
                "dir": "20260402-120000",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "true"),
                ],
            },
        ],
    )
    trends = compute_rate_trends(load_results(tmp_path), min_tests=3, window_days=3650)
    output = format_trends_html(trends)
    assert "<!DOCTYPE html>" in output
    assert "gptme-eval --leaderboard --leaderboard-format html --trends" in output


def test_sparse_format_does_not_hide_qualifying_trend():
    """A format with many one-test days must not suppress a complete run (#5322)."""
    rows = [
        {
            "model": "test-model",
            "format": "tool",
            "test": str(i),
            "passed": True,
            "run_dir": "20261126_120000Z",
        }
        for i in range(4)
    ]
    rows += [
        {
            "model": "test-model",
            "format": "markdown",
            "test": str(day),
            "passed": True,
            "run_dir": f"202611{day:02d}_120000Z",
        }
        for day in range(21, 26)
    ]

    result = compute_rate_trends(rows, min_tests=4, window_days=36500)

    assert "test-model" in result["daily_rates"], result
    assert result["daily_rates"]["test-model"] == [("2026-11-26", 1.0, 4, 4)]


def test_normalize_model_openrouter_proxied():
    """OpenRouter-proxied models get display names with (OR) suffix."""
    assert (
        normalize_model("openrouter/anthropic/claude-sonnet-4-6")
        == "Claude Sonnet 4.6 (OR)"
    )
    assert normalize_model("openrouter/openai/gpt-4o") == "GPT-4o (OR)"


def test_aggregate_per_test(tmp_path):
    """Per-test aggregation builds a correct model x test matrix."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("model-a", "tool", "hello", "true"),
                    ("model-a", "tool", "prime100", "false"),
                    ("model-a", "tool", "build-api", "true"),
                    ("model-b", "tool", "hello", "true"),
                    ("model-b", "tool", "prime100", "true"),
                    ("model-b", "tool", "build-api", "false"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    model_names, test_names, matrix = aggregate_per_test(results, min_tests=2)

    # Both models should appear
    assert len(model_names) == 2
    # model-b has higher pass rate (2/3 vs 2/3 — tie, alphabetical)
    # Actually both are 2/3, order may vary

    # Test names should be ordered: basic first, then practical
    hello_idx = test_names.index("hello")
    prime_idx = test_names.index("prime100")
    api_idx = test_names.index("build-api")
    assert hello_idx < api_idx  # basic before practical
    assert prime_idx < api_idx

    # Matrix values
    assert matrix["model-a"]["hello"] is True
    assert matrix["model-a"]["prime100"] is False
    assert matrix["model-a"]["build-api"] is True
    assert matrix["model-b"]["hello"] is True


def test_aggregate_per_test_min_tests_filter(tmp_path):
    """Per-test aggregation respects min_tests threshold."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("model-a", "tool", "hello", "true"),
                    ("model-b", "tool", "hello", "true"),
                    ("model-b", "tool", "prime100", "true"),
                    ("model-b", "tool", "fix-bug", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    model_names, _, _ = aggregate_per_test(results, min_tests=3)
    # model-a has only 1 test, should be excluded
    assert "model-a" not in model_names
    assert "model-b" in model_names


def test_format_per_test_markdown(tmp_path):
    """Per-test markdown output has correct structure."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "false"),
                    ("openai/gpt-4o", "tool", "build-api", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    model_names, test_names, matrix = aggregate_per_test(results, min_tests=2)
    output = format_per_test_markdown(model_names, test_names, matrix)

    assert "GPT-4o" in output  # normalized name
    assert "| hello |" in output
    assert "| P |" in output  # passed
    assert "| F |" in output  # failed


def test_format_per_test_html(tmp_path):
    """Per-test HTML output has correct structure."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "false"),
                    ("openai/gpt-4o", "tool", "build-api", "true"),
                ],
            }
        ],
    )
    results = load_results(tmp_path)
    model_names, test_names, matrix = aggregate_per_test(results, min_tests=2)
    output = format_per_test_html(model_names, test_names, matrix)

    assert "<!DOCTYPE html>" in output
    assert "Per-Test Breakdown" in output
    assert "GPT-4o" in output
    assert "class='pass'" in output
    assert "class='fail'" in output
    # Suite headers present
    assert "Basic" in output
    assert "Practical" in output


def test_main_per_test_flag(tmp_path, capsys, monkeypatch):
    """CLI --per-test flag produces per-test output."""
    _create_eval_results(
        tmp_path,
        [
            {
                "dir": "run1",
                "rows": [
                    ("openai/gpt-4o", "tool", "hello", "true"),
                    ("openai/gpt-4o", "tool", "prime100", "true"),
                    ("openai/gpt-4o", "tool", "fix-bug", "false"),
                    ("openai/gpt-4o", "tool", "hello-patch", "true"),
                ],
            }
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "leaderboard",
            "--results-dir",
            str(tmp_path),
            "--per-test",
            "--min-tests",
            "3",
        ],
    )
    main()
    captured = capsys.readouterr()
    assert "hello" in captured.out
    assert "GPT-4o" in captured.out
    assert "| P |" in captured.out


def test_practical_tests_sync():
    """PRACTICAL_TESTS set stays in sync with actual practical suite definitions.

    If this test fails, a new practical suite was added but its test names
    weren't added to PRACTICAL_TESTS in leaderboard.py.
    """
    from gptme.eval.leaderboard import BASIC_TESTS, PRACTICAL_TESTS
    from gptme.eval.suites import suites

    # Collect test names from all practical suites
    actual_practical = set()
    for suite_name, suite_tests in suites.items():
        if suite_name.startswith("practical"):
            for test in suite_tests:
                actual_practical.add(test["name"])

    # Collect test names from basic suite
    actual_basic = set()
    for test in suites.get("basic", []):
        actual_basic.add(test["name"])

    missing_practical = actual_practical - PRACTICAL_TESTS
    extra_practical = PRACTICAL_TESTS - actual_practical
    missing_basic = actual_basic - BASIC_TESTS
    extra_basic = BASIC_TESTS - actual_basic

    errors = []
    if missing_practical:
        errors.append(
            f"Tests in practical suites but not in PRACTICAL_TESTS: {sorted(missing_practical)}"
        )
    if extra_practical:
        errors.append(
            f"Tests in PRACTICAL_TESTS but not in any practical suite: {sorted(extra_practical)}"
        )
    if missing_basic:
        errors.append(
            f"Tests in basic suite but not in BASIC_TESTS: {sorted(missing_basic)}"
        )
    if extra_basic:
        errors.append(
            f"Tests in BASIC_TESTS but not in any basic suite: {sorted(extra_basic)}"
        )

    assert not errors, "\n".join(errors)


def test_wilson_lower_bound_basic():
    """Wilson score helper produces expected ordering."""
    # Perfect but low-N should rank below high-N with slightly lower rate
    perfect_4 = wilson_lower_bound(4, 4)  # 100% on 4 tests
    strong_59 = wilson_lower_bound(56, 59)  # ~95% on 59 tests
    assert strong_59 > perfect_4, (
        f"56/59 ({strong_59:.4f}) should rank above 4/4 ({perfect_4:.4f})"
    )

    # Zero tests should return 0
    assert wilson_lower_bound(0, 0) == 0.0

    # All-pass should be higher than all-fail
    assert wilson_lower_bound(10, 10) > wilson_lower_bound(0, 10)


def test_per_test_and_summary_pick_same_format(tmp_path):
    """aggregate_per_test and aggregate_results should pick the same format for each model.

    Both functions select the "best" format per model. After the Wilson score
    fix, they should agree (previously aggregate_per_test used raw pass rate).
    """
    results_dir = tmp_path / "eval_results"
    run_dir = results_dir / "2025-01-01_00-00-00"
    run_dir.mkdir(parents=True)
    csv_path = run_dir / "eval_results.csv"

    # Model A: two formats
    #   - markdown: 4/4 (100%) but only 4 tests → lower Wilson score
    #   - xml: 18/20 (90%) but 20 tests → higher Wilson score
    rows = [
        {
            "Model": "test/model-a",
            "Test": f"test-{i}",
            "Passed": "True",
            "Tool Format": "markdown",
        }
        for i in range(4)
    ] + [
        {
            "Model": "test/model-a",
            "Test": f"test-{i}",
            "Passed": "True" if i < 18 else "False",
            "Tool Format": "xml",
        }
        for i in range(20)
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Model", "Test", "Passed", "Tool Format"]
        )
        writer.writeheader()
        writer.writerows(rows)

    results = load_results(results_dir)
    ranked = aggregate_results(results, min_tests=4)
    model_names, _test_names, _matrix = aggregate_per_test(results, min_tests=4)

    # Both should pick xml (higher Wilson score despite lower raw rate)
    assert len(ranked) == 1
    assert ranked[0]["format"] == "xml"

    # per-test should also include the model AND pick xml (20 tests, not 4)
    assert len(model_names) == 1
    assert len(_test_names) == 20, (
        f"Expected 20 test columns (xml format); got {len(_test_names)} "
        "(likely markdown was incorrectly selected)"
    )


def test_json_output_includes_ranking_score(tmp_path):
    """JSON output should include the Wilson ranking_score field."""
    results_dir = tmp_path / "eval_results"
    run_dir = results_dir / "2025-01-01_00-00-00"
    run_dir.mkdir(parents=True)
    csv_path = run_dir / "eval_results.csv"

    rows = [
        {
            "Model": "test/model",
            "Test": f"test-{i}",
            "Passed": "True",
            "Tool Format": "xml",
        }
        for i in range(5)
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Model", "Test", "Passed", "Tool Format"]
        )
        writer.writeheader()
        writer.writerows(rows)

    output = generate_leaderboard(results_dir, output_format="json", min_tests=4)
    data = json.loads(output)
    assert "ranking_score" in data["models"][0]
    assert data["models"][0]["ranking_score"] > 0


def test_test_sets_auto_derived():
    """BASIC_TESTS and PRACTICAL_TESTS should be auto-derived from suites."""
    from gptme.eval.leaderboard import BASIC_TESTS, PRACTICAL_TESTS
    from gptme.eval.suites import suites

    assert len(BASIC_TESTS) > 0, "BASIC_TESTS should not be empty"
    assert len(PRACTICAL_TESTS) > 0, "PRACTICAL_TESTS should not be empty"

    # Every test in the basic suite should be in BASIC_TESTS
    for test in suites.get("basic", []):
        assert test["name"] in BASIC_TESTS, f"basic test {test['name']} missing"

    # Every test in practical* suites should be in PRACTICAL_TESTS
    for suite_name, suite_tests in suites.items():
        if suite_name.startswith("practical"):
            for test in suite_tests:
                assert test["name"] in PRACTICAL_TESTS, (
                    f"practical test {test['name']} from {suite_name} missing"
                )

    # Sets should be disjoint
    overlap = BASIC_TESTS & PRACTICAL_TESTS
    assert not overlap, f"Overlap between basic and practical: {overlap}"


def test_derive_test_sets_import_failure(monkeypatch):
    """When suites import fails, _derive_test_sets returns empty sets and logs a warning."""
    import sys
    from unittest.mock import patch

    from gptme.eval import leaderboard as lb

    # Remove cached module so the import inside _derive_test_sets is retried
    sys.modules.pop("gptme.eval.suites", None)

    with (
        patch.dict(sys.modules, {"gptme.eval.suites": None}),
        patch.object(lb.logger, "warning") as mock_warn,
    ):
        basic, practical = lb._derive_test_sets()

    assert basic == frozenset()
    assert practical == frozenset()
    assert mock_warn.called


def test_parse_model_format_keeps_provider_pin():
    """A non-format `@` suffix (OpenRouter provider pin) stays in the model name."""
    model, fmt = parse_model_format("openrouter/z-ai/glm-5@z-ai", "tool")
    assert model == "openrouter/z-ai/glm-5@z-ai"
    assert fmt == "tool"


def test_tool_formats_match_tool_format_literal():
    from typing import get_args

    from gptme.eval.leaderboard import TOOL_FORMATS
    from gptme.tools.base import ToolFormat

    assert set(TOOL_FORMATS) == set(get_args(ToolFormat))


def test_aggregate_results_honors_patched_test_set_constants(monkeypatch):
    """Assigning leaderboard.BASIC_TESTS must still drive aggregation."""
    from gptme.eval import leaderboard as lb

    monkeypatch.setattr(lb, "BASIC_TESTS", frozenset({"zz-only-basic"}))
    monkeypatch.setattr(lb, "PRACTICAL_TESTS", frozenset())
    rows = [
        {
            "model": "m",
            "format": "markdown",
            "test": "zz-only-basic",
            "passed": True,
            "run_dir": "r1",
        }
    ]
    out = lb.aggregate_results(rows, min_tests=1)
    assert out[0]["basic_total"] == 1
