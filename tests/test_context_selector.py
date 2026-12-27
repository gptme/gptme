"""Unit tests for context selector module."""

from unittest.mock import Mock, patch

import pytest

from gptme.context.selector import (
    ContextItem,
    ContextSelectorConfig,
    HybridSelector,
    LLMSelector,
    RuleBasedSelector,
)


class SimpleItem(ContextItem):
    """Simple concrete implementation for testing."""

    def __init__(self, identifier: str, content: str, metadata: dict):
        self._identifier = identifier
        self._content = content
        self._metadata = metadata

    @property
    def content(self) -> str:
        return self._content

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def identifier(self) -> str:
        return self._identifier


@pytest.fixture
def sample_items():
    """Create sample items for testing."""
    return [
        SimpleItem(
            identifier="item1",
            content="This is about git workflow and commits",
            metadata={"keywords": ["git", "commit", "workflow"], "priority": "high"},
        ),
        SimpleItem(
            identifier="item2",
            content="Information about shell commands",
            metadata={"keywords": ["shell", "command"], "priority": "medium"},
        ),
        SimpleItem(
            identifier="item3",
            content="Details about patch tool usage",
            metadata={"keywords": ["patch", "tool"], "priority": "low"},
        ),
        SimpleItem(
            identifier="item4",
            content="More about git branches",
            metadata={"keywords": ["git", "branch"], "priority": "high"},
        ),
    ]


@pytest.fixture
def config():
    """Create test configuration."""
    return ContextSelectorConfig(
        strategy="hybrid",
        max_candidates=20,
        max_selected=5,
    )


class TestRuleBasedSelector:
    """Tests for RuleBasedSelector."""

    def test_keyword_matching(self, sample_items, config):
        """Test basic keyword matching."""
        selector = RuleBasedSelector(config)

        results = selector.select(
            query="How do I use git commit?",
            candidates=sample_items,
            max_results=2,
        )

        assert len(results) <= 2
        assert results[0].identifier in ("item1", "item4")

    def test_case_insensitive(self, sample_items, config):
        """Test case-insensitive matching."""
        selector = RuleBasedSelector(config)

        results = selector.select(
            query="GIT COMMANDS",
            candidates=sample_items,
            max_results=5,
        )

        assert len(results) >= 2
        git_items = [r for r in results if "git" in r.metadata["keywords"]]
        assert len(git_items) >= 2

    def test_priority_boost(self, sample_items, config):
        """Test priority boosting."""
        selector = RuleBasedSelector(config)

        results = selector.select(
            query="git",
            candidates=sample_items,
            max_results=5,
        )

        if len(results) >= 2:
            high_priority_items = [
                r for r in results if r.metadata.get("priority") == "high"
            ]
            assert len(high_priority_items) >= 1

    def test_no_matches(self, sample_items, config):
        """Test behavior when no keywords match."""
        selector = RuleBasedSelector(config)

        results = selector.select(
            query="python programming",
            candidates=sample_items,
            max_results=5,
        )

        assert len(results) == 0

    @pytest.mark.parametrize("tools", ["shell", ["shell"]])
    def test_tools_may_be_a_single_string(self, config, tools):
        """A string names one tool; its letters are not tools of their own."""
        item = SimpleItem("item", "content", {"keywords": [], "tools": tools})
        selector = RuleBasedSelector(config)

        assert selector.select("use tool:shell", [item]) == [item]
        assert selector.select("use tool:browser", [item]) == []

    @pytest.mark.parametrize("tools", ["Shell", ["Shell"]])
    def test_tool_names_match_regardless_of_case(self, config, tools):
        item = SimpleItem("item", "content", {"keywords": [], "tools": tools})
        selector = RuleBasedSelector(config)

        assert selector.select("use tool:shell", [item]) == [item]

    def test_malformed_tools_and_priority_are_ignored(self, config):
        item = SimpleItem(
            "item",
            "content",
            {"keywords": ["git"], "tools": [None, ""], "priority": ["high"]},
        )
        selector = RuleBasedSelector(config)

        assert selector.select("git with tool:shell", [item]) == [item]
        assert selector.select("tool:shell", [item]) == []


class TestContextSelectorConfig:
    """Tests for ContextSelectorConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ContextSelectorConfig()

        assert config.enabled is True
        assert config.strategy == "hybrid"
        assert config.llm_model == "openai/gpt-6-luna"
        assert config.max_candidates == 20
        assert config.max_selected == 5

    def test_from_dict(self):
        """Test configuration from dictionary."""
        config_dict = {
            "strategy": "rule",
            "max_selected": 10,
        }

        config = ContextSelectorConfig.from_dict(config_dict)

        assert config.strategy == "rule"
        assert config.max_selected == 10
        assert config.enabled is True

    def test_priority_boost(self):
        """Test priority boost configuration."""
        config = ContextSelectorConfig()

        assert "high" in config.lesson_priority_boost
        assert "critical" in config.lesson_priority_boost
        assert config.lesson_priority_boost["high"] == 2.0
        assert config.lesson_priority_boost["critical"] == 3.0


class TestSimpleItem:
    """Tests for SimpleItem implementation."""

    def test_properties(self):
        """Test that properties work correctly."""
        item = SimpleItem(
            identifier="test1",
            content="Test content",
            metadata={"key": "value"},
        )

        assert item.identifier == "test1"
        assert item.content == "Test content"
        assert item.metadata == {"key": "value"}


class TestLLMSelector:
    """Tests for LLM-based context selector."""

    @pytest.fixture
    def mock_llm_response(self):
        """Create a mock LLM response."""

        def _mock_response(selected_ids):
            content = "<selected>\n" + "\n".join(selected_ids) + "\n</selected>"
            response = Mock()
            response.content = content
            return response

        return _mock_response

    def test_basic_selection(self, sample_items, mock_llm_response):
        """Test basic LLM selection."""
        config = ContextSelectorConfig(strategy="llm")
        selector = LLMSelector(config)

        # Mock the reply function
        with patch("gptme.llm.reply") as mock_reply:
            mock_reply.return_value = mock_llm_response(["item1", "item3"])

            results = selector.select(
                query="git workflow", candidates=sample_items, max_results=2
            )

        assert len(results) == 2
        assert results[0].identifier == "item1"
        assert results[1].identifier == "item3"

    def test_selection_does_not_spend_enclosing_retry_budget(
        self, sample_items, mock_llm_response, monkeypatch
    ):
        """The selector runs inside the main request's GENERATION_PRE hooks.

        Its own send must not count against that request's recovery budget,
        or GPTME_LLM_MAX_RETRIES=1 leaves the main request unsendable
        (#5192 item 13).
        """
        from gptme.llm import recovery

        monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "1")
        monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
        selector = LLMSelector(ContextSelectorConfig(strategy="llm"))

        def fake_reply(**_kwargs):
            # The real reply() routes its send through recover_generation.
            return recovery.recover_generation(lambda: mock_llm_response(["item1"]))

        with recovery.recovery_scope() as budget:
            assert budget.max_attempts == 1
            with patch("gptme.llm.reply", side_effect=fake_reply):
                results = selector.select(query="git", candidates=sample_items)
            assert [r.identifier for r in results] == ["item1"]
            assert budget.attempts == 0
            # The main request still has its one attempt.
            assert recovery.recover_generation(lambda: "main") == "main"

    @pytest.mark.parametrize(
        ("config_kwargs", "expected_max_tokens"),
        [({}, 2048), ({"max_tokens": 64}, 64), ({"max_tokens": None}, None)],
        ids=["default", "custom", "uncapped"],
    )
    def test_forwards_max_tokens(
        self, sample_items, mock_llm_response, config_kwargs, expected_max_tokens
    ):
        """The selection call respects the default cap and explicit overrides."""
        config = ContextSelectorConfig(strategy="llm", **config_kwargs)
        selector = LLMSelector(config)

        with patch("gptme.llm.reply") as mock_reply:
            mock_reply.return_value = mock_llm_response(["item1"])
            results = selector.select(query="git workflow", candidates=sample_items)

        mock_reply.assert_called_once()
        assert mock_reply.call_args.kwargs["max_tokens"] == expected_max_tokens
        assert results == [sample_items[0]]

    def test_empty_response(self, sample_items, mock_llm_response):
        """Test handling of empty LLM response."""
        config = ContextSelectorConfig(strategy="llm")
        selector = LLMSelector(config)

        with patch("gptme.llm.reply") as mock_reply:
            mock_reply.return_value = mock_llm_response([])

            results = selector.select(
                query="nonexistent topic", candidates=sample_items, max_results=2
            )

        assert len(results) == 0

    def test_multiple_selected_tags(self, sample_items):
        """Test parsing bug fix: multiple <selected> tags should be handled correctly."""
        config = ContextSelectorConfig(strategy="llm")
        selector = LLMSelector(config)

        # Create response with multiple <selected> tags (edge case)
        response = Mock()
        response.content = """
        Here's my analysis: <selected>
        item1
        item2
        </selected>

        Note: <selected> tags indicate selection.
        """

        with patch("gptme.llm.reply") as mock_reply:
            mock_reply.return_value = response

            results = selector.select(
                query="test", candidates=sample_items, max_results=5
            )

        # Should correctly parse the first <selected> block
        assert len(results) == 2
        assert results[0].identifier == "item1"
        assert results[1].identifier == "item2"

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "item1",
            "<selected>item1",
            "item1</selected>",
            "</selected><selected>item1",
            "<selected><selected>item1</selected>",
        ],
    )
    def test_malformed_response_raises(
        self, sample_items: list[SimpleItem], content: str
    ) -> None:
        selector = LLMSelector(ContextSelectorConfig(strategy="llm"))

        with (
            patch("gptme.llm.reply", return_value=Mock(content=content)),
            pytest.raises(ValueError, match="selected"),
        ):
            selector.select("git workflow", sample_items, max_results=2)

    def test_duplicate_identifiers_do_not_consume_result_limit(
        self, sample_items: list[SimpleItem]
    ) -> None:
        selector = LLMSelector(ContextSelectorConfig(strategy="llm"))
        response = Mock(
            content="<selected>\nitem3\nitem3\nunknown\nitem1\nitem4\n</selected>"
        )

        with patch("gptme.llm.reply", return_value=response):
            results = selector.select("git workflow", sample_items, max_results=2)

        assert [item.identifier for item in results] == ["item3", "item1"]

    def test_invalid_identifiers_filtered(self, sample_items, mock_llm_response):
        """Test that invalid identifiers are filtered out."""
        config = ContextSelectorConfig(strategy="llm")
        selector = LLMSelector(config)

        with patch("gptme.llm.reply") as mock_reply:
            # LLM returns mix of valid and invalid IDs
            mock_reply.return_value = mock_llm_response(
                ["item1", "invalid_id", "item3"]
            )

            results = selector.select(
                query="test", candidates=sample_items, max_results=5
            )

        # Should only return valid identifiers
        assert len(results) == 2
        assert all(r.identifier in ["item1", "item3"] for r in results)


class TestHybridSelector:
    """Tests for hybrid context selector."""

    @pytest.fixture
    def mock_llm_response(self):
        """Create a mock LLM response."""

        def _mock_response(selected_ids):
            content = "<selected>\n" + "\n".join(selected_ids) + "\n</selected>"
            response = Mock()
            response.content = content
            return response

        return _mock_response

    def test_short_circuit_path(self, sample_items):
        """Test that hybrid selector short-circuits when pre-filtered <= max_results."""
        config = ContextSelectorConfig(strategy="hybrid")
        selector = HybridSelector(config)

        # With only 3 items and max_results=5, should skip LLM
        with patch("gptme.llm.reply") as mock_reply:
            results = selector.select(
                query="git workflow", candidates=sample_items, max_results=5
            )

            # LLM should not be called (short-circuit)
            mock_reply.assert_not_called()

        assert len(results) <= 5

    def test_llm_refinement_path(self, mock_llm_response):
        """Test that hybrid selector uses LLM when pre-filtered > max_results."""
        # Create more items to trigger LLM refinement
        many_items = [
            SimpleItem(
                identifier=f"item{i}",
                content=f"Content about git workflow {i}",
                metadata={"keywords": ["git", "workflow"], "priority": "medium"},
            )
            for i in range(25)  # 25 items with git keywords
        ]

        config = ContextSelectorConfig(
            strategy="hybrid",
            max_candidates=20,  # Pre-filter to 20 items
            max_selected=5,  # Then refine to 5
        )
        selector = HybridSelector(config)

        with patch("gptme.llm.reply") as mock_reply:
            # Mock LLM to select specific items
            mock_reply.return_value = mock_llm_response([f"item{i}" for i in range(5)])

            results = selector.select(
                query="git workflow best practices",
                candidates=many_items,
                max_results=5,
            )

            # LLM should be called for refinement
            mock_reply.assert_called_once()

        assert len(results) == 5
        assert all(r.identifier.startswith("item") for r in results)

    @pytest.mark.parametrize(
        "response",
        ["no selected block here", "<selected>\nitem1\n"],
        ids=["malformed", "truncated"],
    )
    def test_malformed_llm_reply_falls_back_to_pre_filter(self, response):
        """A malformed LLM reply degrades to the rule-based pre-filter, not an error."""
        many_items = [
            SimpleItem(
                identifier=f"item{i}",
                content=f"Content about git workflow {i}",
                metadata={"keywords": ["git", "workflow"], "priority": "medium"},
            )
            for i in range(25)
        ]
        config = ContextSelectorConfig(
            strategy="hybrid", max_candidates=20, max_selected=5
        )
        selector = HybridSelector(config)

        with patch(
            "gptme.llm.reply", return_value=Mock(content=response)
        ) as mock_reply:
            results = selector.select(
                query="git workflow best practices",
                candidates=many_items,
                max_results=5,
            )
            mock_reply.assert_called_once()

        # The fallback must be exactly the rule-based ranking, capped at max_results
        expected = RuleBasedSelector(config).select(
            query="git workflow best practices",
            candidates=many_items,
            max_results=config.max_candidates,
        )[:5]
        assert [r.identifier for r in results] == [e.identifier for e in expected]
        assert len(results) == 5

    def test_preserves_llm_selection_order(self, mock_llm_response):
        """Test that hybrid selector preserves LLM's selection order."""
        many_items = [
            SimpleItem(
                identifier=f"item{i}",
                content=f"Content about git workflow {i}",
                metadata={"keywords": ["git", "workflow"], "priority": "medium"},
            )
            for i in range(25)
        ]

        # Increase max_candidates to ensure all items pass pre-filter
        config = ContextSelectorConfig(
            strategy="hybrid",
            max_candidates=30,  # More than 25, so all items included
        )
        selector = HybridSelector(config)

        with patch("gptme.llm.reply") as mock_reply:
            # LLM returns specific order
            mock_reply.return_value = mock_llm_response(
                ["item10", "item5", "item20", "item1", "item15"]
            )

            results = selector.select(
                query="git workflow",  # Match the keywords
                candidates=many_items,
                max_results=5,
            )

        # Order should match LLM's selection
        assert [r.identifier for r in results] == [
            "item10",
            "item5",
            "item20",
            "item1",
            "item15",
        ]
