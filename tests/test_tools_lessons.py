"""Tests for the lessons tool (gptme/tools/lessons.py).

Tests cover:
- Lesson path extraction from conversation log
- Tool extraction from assistant messages
- Message content extraction
- Session statistics management
- Auto-include lessons hook
- Session end hook
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.codeblock import Codeblock
from gptme.lessons.matcher import MatchResult
from gptme.lessons.parser import Lesson, LessonMetadata
from gptme.message import Message
from gptme.tools.lessons import (
    LessonSessionStats,
    _extract_message_content,
    _extract_recent_tools,
    _get_included_lessons_from_log,
    _get_session_stats,
    _reset_session_stats,
    _session_stats_var,
    auto_include_lessons_hook,
    session_end_lessons_hook,
)

# --- Fixtures ---


def _msg(role: str, content: str) -> Message:
    """Helper to create a Message with minimal fields."""
    return Message(role=role, content=content)  # type: ignore


def _lesson(
    path: str = "/lessons/test.md",
    title: str = "Test Lesson",
    keywords: list[str] | None = None,
    body: str = "Test body content",
) -> Lesson:
    """Helper to create a Lesson."""
    return Lesson(
        path=Path(path),
        metadata=LessonMetadata(keywords=keywords or []),
        title=title,
        description="test",
        category="test",
        body=body,
    )


def _match_result(lesson: Lesson | None = None, matched_by: list[str] | None = None):
    """Helper to create a MatchResult."""
    return MatchResult(
        lesson=lesson or _lesson(),
        score=1.0,
        matched_by=matched_by or ["keyword:test"],
    )


@pytest.fixture(autouse=True)
def _reset_stats():
    """Reset session stats between tests."""
    _session_stats_var.set(None)
    yield
    _session_stats_var.set(None)


# --- Tests for _get_included_lessons_from_log ---


class TestGetIncludedLessonsFromLog:
    def test_empty_log(self):
        assert _get_included_lessons_from_log([]) == set()

    def test_no_lesson_messages(self):
        log = [
            _msg("user", "hello"),
            _msg("assistant", "hi there"),
        ]
        assert _get_included_lessons_from_log(log) == set()

    def test_extracts_single_lesson(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n"
                "## My Lesson\n\n"
                "*Path: /lessons/tools/my-lesson.md*\n\n"
                "Content here",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/tools/my-lesson.md"}

    def test_extracts_multiple_lessons(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n"
                "## Lesson A\n\n"
                "*Path: /lessons/a.md*\n\n"
                "Body A\n\n"
                "## Lesson B\n\n"
                "*Path: /lessons/b.md*\n\n"
                "Body B",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/a.md", "/lessons/b.md"}

    def test_multiple_system_messages(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n*Path: /lessons/first.md*\nBody",
            ),
            _msg("user", "do something"),
            _msg(
                "system",
                "# Relevant Lessons\n\n*Path: /lessons/second.md*\nBody",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/first.md", "/lessons/second.md"}

    def test_ignores_non_lesson_system_messages(self):
        log = [
            _msg("system", "You are a helpful assistant"),
            _msg("system", "# Relevant Lessons\n\n*Path: /lessons/real.md*\nBody"),
            _msg("system", "Some other system message with *Path: fake*"),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/real.md"}

    def test_ignores_malformed_path_lines(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n"
                "*Path: /lessons/good.md*\n"
                "*Paths: /not/a/real/path*\n"
                "Path: /no/asterisks.md\n"
                "*Path: missing-end-asterisk\n",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/good.md"}

    def test_handles_paths_with_spaces(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n*Path: /lessons/my lesson file.md*\n",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/my lesson file.md"}

    def test_handles_extra_whitespace_around_path(self):
        log = [
            _msg(
                "system",
                "# Relevant Lessons\n\n*Path:  /lessons/extra-space.md*\n",
            ),
        ]
        result = _get_included_lessons_from_log(log)
        assert result == {"/lessons/extra-space.md"}


# --- Tests for _extract_recent_tools ---


class TestExtractRecentTools:
    def test_empty_log(self):
        assert _extract_recent_tools([]) == []

    def test_no_assistant_messages(self):
        log = [_msg("user", "hello"), _msg("system", "system msg")]
        assert _extract_recent_tools(log) == []

    def test_extracts_tool_from_codeblock(self):
        msg = _msg("assistant", "Let me patch the file\n```patch file.py\n+line\n```")
        result = _extract_recent_tools([msg])
        assert "patch" in result

    def test_ignores_text_and_markdown_blocks(self):
        msg = _msg(
            "assistant",
            "Here's some code:\n```text\nplain text\n```\n"
            "And markdown:\n```markdown\n# Title\n```",
        )
        result = _extract_recent_tools([msg])
        assert result == []

    def test_deduplicates_tools(self):
        # Use MagicMock to allow codeblock override
        msg = MagicMock(spec=Message)
        msg.role = "assistant"
        msg.get_codeblocks.return_value = [
            Codeblock(lang="shell", content="ls"),
            Codeblock(lang="shell", content="pwd"),
        ]
        result = _extract_recent_tools([msg])
        assert result.count("shell") == 1

    def test_preserves_order(self):
        msg = MagicMock(spec=Message)
        msg.role = "assistant"
        msg.get_codeblocks.return_value = [
            Codeblock(lang="python", content="print('hi')"),
            Codeblock(lang="shell", content="ls"),
            Codeblock(lang="python", content="x=1"),
        ]
        result = _extract_recent_tools([msg])
        assert result == ["python", "shell"]

    def test_respects_limit(self):
        old_msgs = []
        for i in range(20):
            m = MagicMock(spec=Message)
            m.role = "assistant"
            m.get_codeblocks.return_value = [Codeblock(lang=f"tool{i}", content="c")]
            old_msgs.append(m)
        recent = MagicMock(spec=Message)
        recent.role = "assistant"
        recent.get_codeblocks.return_value = [
            Codeblock(lang="recent_tool", content="c")
        ]
        log: list = old_msgs + [recent]
        result = _extract_recent_tools(log, limit=1)
        assert "recent_tool" in result

    def test_extracts_tool_name_only(self):
        """Tool name should be first word only (e.g., 'save /path/to/file.py' -> 'save')."""
        msg = MagicMock(spec=Message)
        msg.role = "assistant"
        msg.get_codeblocks.return_value = [
            Codeblock(lang="save /path/to/file.py", content="print('hello')"),
        ]
        result = _extract_recent_tools([msg])
        assert result == ["save"]


# --- Tests for _extract_message_content ---


class TestExtractMessageContent:
    def test_empty_log(self):
        assert _extract_message_content([]) == ""

    def test_extracts_user_messages(self):
        log = [_msg("user", "how do I fix this bug")]
        result = _extract_message_content(log)
        assert "fix this bug" in result

    def test_extracts_assistant_messages(self):
        log = [_msg("assistant", "let me help with that")]
        result = _extract_message_content(log)
        assert "let me help" in result

    def test_ignores_system_messages(self):
        log = [
            _msg("system", "secret system content"),
            _msg("user", "visible content"),
        ]
        result = _extract_message_content(log)
        assert "secret" not in result
        assert "visible" in result

    def test_respects_limit(self):
        old = [_msg("user", f"old message {i}") for i in range(20)]
        recent = [_msg("user", "recent message")]
        result = _extract_message_content(old + recent, limit=2)
        assert "recent message" in result

    def test_chronological_order(self):
        log = [
            _msg("user", "first"),
            _msg("assistant", "second"),
        ]
        result = _extract_message_content(log)
        first_pos = result.find("first")
        second_pos = result.find("second")
        assert first_pos < second_pos

    def test_includes_first_user_message_in_long_conversation(self):
        """First user message (initial prompt) should always be included."""
        initial = _msg("user", "fix the patch tool")
        # Create enough messages to push the initial one out of the window
        filler = [_msg("assistant", f"response {i}") for i in range(15)]
        recent = [_msg("user", "what about the test?")]
        log = [initial, *filler, *recent]
        result = _extract_message_content(log, limit=5)
        # Initial prompt keywords should still be present
        assert "patch tool" in result
        # Recent message should also be present
        assert "what about the test" in result

    def test_first_user_message_not_duplicated_when_in_window(self):
        """Don't duplicate first message if it's already within the window."""
        log = [
            _msg("user", "fix the patch tool"),
            _msg("assistant", "sure"),
        ]
        result = _extract_message_content(log, limit=10)
        # Should appear exactly once
        assert result.count("fix the patch tool") == 1


# --- Tests for session stats ---


class TestSessionStats:
    def test_get_creates_new(self):
        stats = _get_session_stats()
        assert isinstance(stats, LessonSessionStats)
        assert stats.total_matched == 0
        assert len(stats.unique_lessons) == 0

    def test_get_returns_same_instance(self):
        stats1 = _get_session_stats()
        stats2 = _get_session_stats()
        assert stats1 is stats2

    def test_reset_clears_stats(self):
        stats = _get_session_stats()
        stats.total_matched = 5
        stats.unique_lessons.add("/some/lesson.md")

        _reset_session_stats()

        fresh = _get_session_stats()
        assert fresh.total_matched == 0
        assert len(fresh.unique_lessons) == 0

    def test_stats_track_lessons(self):
        stats = _get_session_stats()
        stats.unique_lessons.add("/lessons/a.md")
        stats.unique_lessons.add("/lessons/b.md")
        stats.lesson_titles["/lessons/a.md"] = "Lesson A"
        stats.total_matched = 2

        assert len(stats.unique_lessons) == 2
        assert stats.lesson_titles["/lessons/a.md"] == "Lesson A"


# --- Tests for auto_include_lessons_hook ---


class TestAutoIncludeLessonsHook:
    def _make_manager(
        self, messages: list[Message] | None = None, chat_id: str = "test-chat"
    ):
        """Create a mock LogManager."""
        manager = MagicMock()
        manager.log.messages = messages or []
        manager.chat_id = chat_id
        return manager

    @patch("gptme.tools.lessons.get_config")
    def test_disabled_by_config(self, mock_config):
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: (
            False if key == "GPTME_LESSONS_AUTO_INCLUDE" else default
        )
        mock_config.return_value = config

        manager = self._make_manager([_msg("user", "test")])
        results = list(auto_include_lessons_hook(manager))
        assert results == []

    @patch("gptme.tools.lessons.get_config")
    def test_no_content_skips(self, mock_config):
        """When there are no user/assistant messages, hook returns nothing."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        # Only system messages - no user/assistant content
        manager = self._make_manager([_msg("system", "system prompt")])
        results = list(auto_include_lessons_hook(manager))
        assert results == []

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_includes_matching_lessons(self, mock_config, mock_index):
        """When lessons match, they're included as a system message."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        lesson = _lesson(
            path="/lessons/test/example.md",
            title="Example Lesson",
            keywords=["fix bug"],
        )
        mock_idx = MagicMock()
        mock_idx.lessons = [lesson]
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "I need to fix a bug in the code")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [_match_result(lesson)]
            MockMatcher.return_value = mock_matcher

            results = list(auto_include_lessons_hook(manager))

        assert len(results) == 1
        msg = results[0]
        assert isinstance(msg, Message)
        assert msg.role == "system"
        assert "Relevant Lessons" in msg.content
        assert "Example Lesson" in msg.content
        assert msg.hide is True

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_skips_already_included(self, mock_config, mock_index):
        """Lessons already in the log are not re-included."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        lesson = _lesson(path="/lessons/already.md", title="Already Included")
        mock_idx = MagicMock()
        mock_idx.lessons = [lesson]
        mock_index.return_value = mock_idx

        # Already included in conversation
        manager = self._make_manager(
            [
                _msg(
                    "system",
                    "# Relevant Lessons\n\n*Path: /lessons/already.md*\nBody",
                ),
                _msg("user", "test query"),
            ]
        )

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [_match_result(lesson)]
            MockMatcher.return_value = mock_matcher

            results = list(auto_include_lessons_hook(manager))

        assert results == []

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_skips_holdout_lessons(self, mock_config, mock_index):
        """Lessons named in GPTME_LESSONS_HOLDOUT are not auto-included."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = lambda key: (
            "strict-time-boxing"
            if key == "GPTME_LESSONS_HOLDOUT"
            else "20"
            if key == "GPTME_LESSONS_MAX_SESSION"
            else None
        )
        mock_config.return_value = config

        holdout = Lesson(
            path=Path("/lessons/workflow/strict-time-boxing.md"),
            metadata=LessonMetadata(keywords=["time boxing"]),
            title="Strict Time Boxing",
            description="Holdout lesson",
            category="workflow",
            body="Stop after 10 minutes.",
        )
        control = Lesson(
            path=Path("/lessons/workflow/progress-despite-blockers.md"),
            metadata=LessonMetadata(keywords=["blocked"]),
            title="Progress Despite Blockers",
            description="Control lesson",
            category="workflow",
            body="Keep moving.",
        )
        mock_idx = MagicMock()
        mock_idx.lessons = [holdout, control]
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "I am blocked and need to move on")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [
                _match_result(holdout, matched_by=["keyword:time boxing"]),
                _match_result(control, matched_by=["keyword:blocked"]),
            ]
            MockMatcher.return_value = mock_matcher

            results = list(auto_include_lessons_hook(manager))

        assert len(results) == 1
        assert isinstance(results[0], Message)
        assert "Progress Despite Blockers" in results[0].content
        assert "Strict Time Boxing" not in results[0].content

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_respects_session_limit(self, mock_config, mock_index):
        """Session lesson limit prevents including too many."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {
            "GPTME_LESSONS_MAX_SESSION": "2"
        }.get  # Max 2 lessons per session
        mock_config.return_value = config

        # Pre-populate stats with 2 lessons already included
        stats = _get_session_stats()
        stats.unique_lessons = {"/a.md", "/b.md"}
        stats.total_matched = 2

        manager = self._make_manager([_msg("user", "test")])

        results = list(auto_include_lessons_hook(manager))
        assert results == []

    @pytest.mark.parametrize("resume", [False, True])
    @pytest.mark.parametrize("first_match_count", [1, 3])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_respects_per_turn_limit(
        self, mock_config, mock_index, first_match_count, resume
    ):
        """Per-turn limit leaves session budget for lessons matched later."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = lambda key: {
            "GPTME_LESSONS_MAX_SESSION": "20",
            "GPTME_LESSONS_MAX_PER_TURN": "2",
        }.get(key)
        mock_config.return_value = config

        lessons = [
            _lesson(path=f"/lessons/l{i}.md", title=f"Lesson {i}") for i in range(3)
        ]
        mock_idx = MagicMock()
        mock_idx.lessons = lessons
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "trigger content")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [
                _match_result(lesson) for lesson in lessons
            ]
            MockMatcher.return_value = mock_matcher

            all_matches = mock_matcher.match.return_value
            mock_matcher.match.return_value = all_matches[:first_match_count]
            first = list(auto_include_lessons_hook(manager))
            manager.log.messages.extend(first)
            manager.log.messages.append(_msg("assistant", "```shell\npwd\n```"))
            manager.log.messages.append(_msg("system", "Tool output"))
            if resume:
                _reset_session_stats()
            mock_matcher.match.return_value = all_matches
            # A second tool step can use only the remainder of the same budget.
            continuation = list(auto_include_lessons_hook(manager))
            if first_match_count == 1:
                assert isinstance(continuation[0], Message)
                assert "Lesson 1" in continuation[0].content
                assert "Lesson 2" not in continuation[0].content
                manager.log.messages.extend(continuation)
            else:
                assert continuation == []
            assert list(auto_include_lessons_hook(manager)) == []

            # Identical prompt text still starts a new turn.
            manager.log.messages.append(_msg("user", "trigger content"))
            second = list(auto_include_lessons_hook(manager))

        assert isinstance(first[0], Message)
        assert isinstance(second[0], Message)
        assert "Lesson 0" in first[0].content
        assert ("Lesson 1" in first[0].content) == (first_match_count > 1)
        assert "Lesson 2" not in first[0].content
        assert "Lesson 2" in second[0].content
        assert _get_session_stats().unique_lessons == {
            "/lessons/l0.md",
            "/lessons/l1.md",
            "/lessons/l2.md",
        }

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_harness_nudge_does_not_reset_per_turn_limit(self, mock_config, mock_index):
        """A user-role harness nudge stays inside the turn (#5247)."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = lambda key: {
            "GPTME_LESSONS_MAX_SESSION": "20",
            "GPTME_LESSONS_MAX_PER_TURN": "2",
        }.get(key)
        mock_config.return_value = config
        lessons = [_lesson(path=f"/lessons/l{i}.md") for i in range(4)]
        mock_index.return_value.lessons = lessons
        manager = self._make_manager([_msg("user", "trigger content")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            matcher = MockMatcher.return_value
            matcher.match.return_value = [_match_result(x) for x in lessons[:2]]
            first = list(auto_include_lessons_hook(manager))
            assert len(first) == 1
            manager.log.messages.extend(first)
            manager.log.messages.append(_msg("assistant", "no tool call"))
            manager.log.messages.append(
                Message(
                    "user",
                    "<system>No tool call detected in last message.</system>",
                    metadata={"harness_nudge": True},
                )
            )
            matcher.match.return_value = [_match_result(x) for x in lessons]
            assert list(auto_include_lessons_hook(manager)) == []
            # Identical pasted text without provenance starts a genuine turn.
            manager.log.messages.append(
                _msg("user", "<system>No tool call detected in last message.</system>")
            )
            assert len(list(auto_include_lessons_hook(manager))) == 1

    def _added(self, log: list[Message]) -> list[Message]:
        """Messages one run of the hook adds to ``log``."""
        added = auto_include_lessons_hook(self._make_manager(log))
        return [m for m in added if isinstance(m, Message)]

    def _run_with_settings(self, mock_config, mock_index, lessons, settings, log):
        """Run the hook once; every lesson in ``lessons`` matches, in order."""
        config = mock_config.return_value
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = settings.get
        mock_index.return_value.lessons = lessons
        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            MockMatcher.return_value.match.return_value = [
                _match_result(lesson) for lesson in lessons
            ]
            return self._added(log)

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_step_byte_limit_skips_whole_lessons(self, mock_config, mock_index):
        """A lesson that does not fit is left out; a smaller one still fits."""
        lessons = [
            _lesson(path="/lessons/big.md", title="Big", body="å" * 1000),
            _lesson(path="/lessons/small.md", title="Small", body="short"),
        ]
        settings = {"GPTME_LESSONS_MAX_STEP_BYTES": "1500"}
        log = [_msg("user", "trigger content")]
        (msg,) = self._run_with_settings(
            mock_config, mock_index, lessons, settings, log
        )
        assert "## Small" in msg.content
        assert "## Big" not in msg.content
        assert len(msg.content.encode()) <= 1500

    @pytest.mark.parametrize("resume", [False, True])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_session_byte_limit(self, mock_config, mock_index, resume):
        """The session limit counts earlier steps, also after a resume."""
        lessons = [
            _lesson(path=f"/lessons/l{i}.md", title=f"Lesson {i}", body="x" * 600)
            for i in range(3)
        ]
        settings = {
            "GPTME_LESSONS_MAX_STEP_BYTES": "1000",
            "GPTME_LESSONS_MAX_SESSION_BYTES": "1600",
        }
        log = [_msg("user", "trigger content")]
        sizes = []
        for _ in range(3):
            added = self._run_with_settings(
                mock_config, mock_index, lessons, settings, log
            )
            log.extend(added)
            sizes.append(len(added))
            if resume:
                _reset_session_stats()
        assert sizes == [1, 1, 0]
        total = sum(len(m.content.encode()) for m in log if m.role == "system")
        assert total <= 1600

    @patch("gptme.tools.lessons.refine_matches")
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_spent_session_bytes_skip_matching(
        self, mock_config, mock_index, mock_refine
    ):
        """No selector call when no lesson could be included anyway."""
        mock_refine.side_effect = lambda matches, *_: matches
        lessons = [_lesson(path=f"/lessons/l{i}.md", body="x" * 600) for i in range(2)]
        log = [_msg("user", "trigger content")]
        added = self._run_with_settings(mock_config, mock_index, lessons[:1], {}, log)
        log.extend(added)
        used = len(added[0].content.encode())
        assert mock_refine.call_count == 1
        settings = {"GPTME_LESSONS_MAX_SESSION_BYTES": str(used)}
        assert not self._run_with_settings(
            mock_config, mock_index, lessons, settings, log
        )
        assert mock_refine.call_count == 1

    @pytest.mark.parametrize("value", [None, "0", "-1", "invalid"])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_no_byte_limit(self, mock_config, mock_index, value):
        lessons = [_lesson(path="/lessons/big.md", body="x" * 50_000)]
        settings = {
            "GPTME_LESSONS_MAX_STEP_BYTES": value,
            "GPTME_LESSONS_MAX_SESSION_BYTES": value,
        }
        log = [_msg("user", "trigger content")]
        assert self._run_with_settings(mock_config, mock_index, lessons, settings, log)

    @pytest.mark.parametrize("user_only", [False, True])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_match_user_only(self, mock_config, mock_index, user_only):
        """With the setting on, only what the person wrote triggers lessons."""
        config = mock_config.return_value
        config.get_env_bool.side_effect = lambda key, default: (
            user_only if key == "GPTME_LESSONS_MATCH_USER_ONLY" else default
        )
        config.get_env.return_value = None
        mock_index.return_value.lessons = [
            _lesson(path="/lessons/user.md", title="User", keywords=["deploy"]),
            _lesson(path="/lessons/agent.md", title="Agent", keywords=["kubectl"]),
            _lesson(path="/lessons/nudge.md", title="Nudge", keywords=["tool call"]),
        ]
        log = [
            _msg("assistant", "```shell\nkubectl get pods\n```"),
            _msg("user", "deploy it"),
            Message(
                "user",
                "<system>No tool call detected in last message.</system>",
                metadata={"harness_nudge": True},
            ),
        ]
        (msg,) = self._added(log)
        assert "## User" in msg.content
        assert ("## Agent" in msg.content) is not user_only
        assert ("## Nudge" in msg.content) is not user_only

    @pytest.mark.parametrize("resume", [False, True])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_match_user_only_once_per_message(self, mock_config, mock_index, resume):
        """Tool steps must not add what the step limit left out for a message."""
        config = mock_config.return_value
        config.get_env_bool.side_effect = lambda key, default: (
            key == "GPTME_LESSONS_MATCH_USER_ONLY" or default
        )
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_STEP_BYTES": "1000"}.get
        mock_index.return_value.lessons = [
            _lesson(path=f"/lessons/l{i}.md", keywords=["deploy"], body="x" * 600)
            for i in range(3)
        ]
        log = [_msg("user", "deploy it")]
        log += self._added(log)
        assert len(log) == 2
        log += [_msg("assistant", "```shell\nls\n```"), _msg("system", "output")]
        if resume:
            _reset_session_stats()
        assert not self._added(log)
        log.append(_msg("user", "deploy again"))
        assert len(self._added(log)) == 1

    @pytest.mark.parametrize("limit", [None, "0", "-1", "invalid"])
    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_disabled_per_turn_limit(self, mock_config, mock_index, limit):
        """Unset, non-positive, and invalid values keep uncapped turn behavior."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = lambda key: {
            "GPTME_LESSONS_MAX_SESSION": "20",
            "GPTME_LESSONS_MAX_PER_TURN": limit,
        }.get(key)
        mock_config.return_value = config
        lessons = [_lesson(path=f"/lessons/l{i}.md") for i in range(3)]
        mock_index.return_value.lessons = lessons
        manager = self._make_manager([_msg("user", "trigger content")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            MockMatcher.return_value.match.return_value = [
                _match_result(lesson) for lesson in lessons
            ]
            results = list(auto_include_lessons_hook(manager))

        assert len(results) == 1
        assert isinstance(results[0], Message)
        assert _get_session_stats().unique_lessons == {
            str(lesson.path) for lesson in lessons
        }
        for lesson in lessons:
            assert f"*Path: {lesson.path}*" in results[0].content

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_updates_session_stats(self, mock_config, mock_index):
        """Session stats are updated after including lessons."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        lesson = _lesson(path="/lessons/new.md", title="New Lesson")
        mock_idx = MagicMock()
        mock_idx.lessons = [lesson]
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "trigger content")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [_match_result(lesson)]
            MockMatcher.return_value = mock_matcher

            list(auto_include_lessons_hook(manager))

        stats = _get_session_stats()
        assert "/lessons/new.md" in stats.unique_lessons
        assert stats.total_matched == 1
        assert stats.lesson_titles["/lessons/new.md"] == "New Lesson"

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_limits_to_remaining_budget(self, mock_config, mock_index):
        """When near session limit, only includes remaining budget worth."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {
            "GPTME_LESSONS_MAX_SESSION": "3"
        }.get  # Max 3 lessons
        mock_config.return_value = config

        # Already have 2, so only 1 more allowed
        stats = _get_session_stats()
        stats.unique_lessons = {"/existing1.md", "/existing2.md"}
        stats.total_matched = 2

        lessons = [
            _lesson(path=f"/lessons/new{i}.md", title=f"New {i}") for i in range(3)
        ]
        mock_idx = MagicMock()
        mock_idx.lessons = lessons
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "trigger")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [_match_result(les) for les in lessons]
            MockMatcher.return_value = mock_matcher

            results = list(auto_include_lessons_hook(manager))

        # Should include only 1 (budget = 3 - 2 = 1)
        assert len(results) == 1
        stats = _get_session_stats()
        assert len(stats.unique_lessons) == 3  # 2 existing + 1 new

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_initializes_stats_from_log(self, mock_config, mock_index):
        """Stats are initialized from existing log on first call."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        mock_idx = MagicMock()
        mock_idx.lessons = []
        mock_index.return_value = mock_idx

        # Log already has a lesson from previous turn
        manager = self._make_manager(
            [
                _msg(
                    "system",
                    "# Relevant Lessons\n\n*Path: /old.md*\nBody",
                ),
                _msg("user", "new question"),
            ]
        )

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            MockMatcher.return_value.match.return_value = []
            list(auto_include_lessons_hook(manager))

        stats = _get_session_stats()
        assert "/old.md" in stats.unique_lessons

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_handles_exception_gracefully(self, mock_config, mock_index):
        """Errors in lesson matching don't crash the hook."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        mock_index.side_effect = RuntimeError("broken index")

        manager = self._make_manager([_msg("user", "trigger")])
        # Should not raise
        results = list(auto_include_lessons_hook(manager))
        assert results == []

    @patch("gptme.tools.lessons._get_lesson_index")
    @patch("gptme.tools.lessons.get_config")
    def test_lesson_message_format(self, mock_config, mock_index):
        """Verify the format of included lesson messages."""
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.side_effect = {"GPTME_LESSONS_MAX_SESSION": "20"}.get
        mock_config.return_value = config

        lesson = _lesson(
            path="/lessons/tools/shell.md",
            title="Shell Best Practices",
        )
        lesson = Lesson(
            path=Path("/lessons/tools/shell.md"),
            metadata=LessonMetadata(keywords=["shell"]),
            title="Shell Best Practices",
            description="How to use shell safely",
            category="tools",
            body="Always quote variables.",
        )
        mock_idx = MagicMock()
        mock_idx.lessons = [lesson]
        mock_index.return_value = mock_idx

        manager = self._make_manager([_msg("user", "shell command")])

        with patch("gptme.tools.lessons.LessonMatcher") as MockMatcher:
            mock_matcher = MagicMock()
            mock_matcher.match.return_value = [
                MatchResult(
                    lesson=lesson,
                    score=1.0,
                    matched_by=["keyword:shell"],
                )
            ]
            MockMatcher.return_value = mock_matcher

            results = list(auto_include_lessons_hook(manager))

        assert len(results) == 1
        assert isinstance(results[0], Message)
        content = results[0].content
        assert "# Relevant Lessons" in content
        assert "## Shell Best Practices" in content
        assert "*Path: /lessons/tools/shell.md*" in content
        assert "*Category: tools*" in content
        assert "*Matched by: 1 keyword(s)*" in content
        assert "Always quote variables." in content


# --- Tests for session_end_lessons_hook ---


class TestSessionEndLessonsHook:
    def _make_manager(self):
        manager = MagicMock()
        manager.log.messages = []
        return manager

    def test_no_stats_yields_nothing(self):
        manager = self._make_manager()
        results = list(session_end_lessons_hook(manager))
        assert results == []

    def test_empty_stats_yields_nothing(self):
        _get_session_stats()  # Initialize but don't add anything
        manager = self._make_manager()
        results = list(session_end_lessons_hook(manager))
        assert results == []

    @patch("gptme.util.console")
    def test_prints_summary_with_stats(self, mock_console):
        stats = _get_session_stats()
        stats.total_matched = 5
        stats.unique_lessons = {"/a.md", "/b.md", "/c.md"}

        manager = self._make_manager()
        list(session_end_lessons_hook(manager))

        mock_console.print.assert_called_once()
        call_args = mock_console.print.call_args[0][0]
        assert "3 unique lessons" in call_args
        assert "5 total matches" in call_args

    @patch("gptme.util.console")
    def test_resets_stats_after_summary(self, mock_console):
        stats = _get_session_stats()
        stats.total_matched = 3
        stats.unique_lessons = {"/a.md"}

        manager = self._make_manager()
        list(session_end_lessons_hook(manager))

        # Stats should be reset
        new_stats = _get_session_stats()
        assert new_stats.total_matched == 0
        assert len(new_stats.unique_lessons) == 0


# --- Tests for tool specification ---


class TestToolSpec:
    def test_tool_spec_exists(self):
        from gptme.tools.lessons import tool

        assert tool.name == "lessons"
        assert "lesson" in tool.commands

    def test_hooks_registered(self):
        from gptme.tools.lessons import tool

        assert "auto_include_lessons" in tool.hooks
        assert "session_end_lessons" in tool.hooks

    def test_hook_types(self):
        from gptme.tools.lessons import tool

        auto_hook = tool.hooks["auto_include_lessons"]
        end_hook = tool.hooks["session_end_lessons"]
        # Hooks are tuples of (hook_type, function, priority)
        assert auto_hook[0] == "step.pre"
        assert end_hook[0] == "session.end"


# --- Keyworded memories as lesson candidates ---


class TestMemoryLessonsAutoInclude:
    @pytest.fixture
    def env(self, tmp_path, monkeypatch):
        from gptme.memory import MemoryEntry
        from gptme.tools.lessons import _memory_lessons_var

        mem = tmp_path / "mem"
        mem.mkdir()
        (mem / "release-rule.md").write_text(
            MemoryEntry(
                name="release-rule",
                type="feedback",
                keywords=["stable release"],
                body="Verify the tag before announcing.",
            ).to_markdown()
        )
        (mem / "ambient.md").write_text(
            MemoryEntry(name="ambient", body="stable release facts").to_markdown()
        )
        monkeypatch.setenv("GPTME_MEMORY_DIRS", str(mem))
        monkeypatch.setenv("GPTME_LESSONS_INCLUDE_MEMORIES", "true")
        _memory_lessons_var.set(None)
        index = MagicMock()
        index.lessons = [
            _lesson(path="/lessons/deploy.md", title="Deploy", keywords=["deploy"])
        ]
        with patch("gptme.tools.lessons._get_lesson_index", return_value=index):
            yield tmp_path
        _memory_lessons_var.set(None)

    def _manager(self, workspace, messages):
        manager = MagicMock()
        manager.log.messages = messages
        manager.workspace = workspace
        return manager

    def test_keyworded_memory_is_included_with_lessons(self, env):
        manager = self._manager(env, [_msg("user", "deploy the stable release")])
        (msg,) = list(auto_include_lessons_hook(manager))
        assert isinstance(msg, Message)
        assert "## Deploy" in msg.content
        assert "*Category: memory*" in msg.content
        assert "Verify the tag before announcing." in msg.content
        assert "release-rule.md" in msg.content
        # Entries without keywords never trigger, even if their body matches.
        assert "ambient" not in msg.content

    def test_memory_not_repeated_once_in_log(self, env):
        first = list(
            auto_include_lessons_hook(
                self._manager(env, [_msg("user", "cut the stable release")])
            )
        )
        assert len(first) == 1
        log = [_msg("user", "cut the stable release"), first[0]]
        log.append(_msg("user", "stable release again"))
        assert list(auto_include_lessons_hook(self._manager(env, log))) == []

    def test_opt_out(self, env, monkeypatch):
        monkeypatch.setenv("GPTME_LESSONS_INCLUDE_MEMORIES", "false")
        manager = self._manager(env, [_msg("user", "cut the stable release")])
        assert list(auto_include_lessons_hook(manager)) == []

    def test_memory_store_failure_keeps_lessons(self, env):
        manager = self._manager(env, [_msg("user", "deploy the stable release")])
        with patch("gptme.memory.MemoryStore.from_workspace", side_effect=OSError):
            (msg,) = list(auto_include_lessons_hook(manager))
            assert isinstance(msg, Message)
        assert "## Deploy" in msg.content
        assert "release-rule" not in msg.content

    def test_memory_changes_mid_conversation_refresh_candidates(self, env):
        from gptme.memory import MemoryEntry
        from gptme.tools.lessons import _get_memory_lessons

        mem = env / "mem"
        assert [lesson.path.name for lesson in _get_memory_lessons(env)] == [
            "release-rule.md"
        ]
        # A memory saved during the conversation becomes a candidate...
        (mem / "hotfix-rule.md").write_text(
            MemoryEntry(
                name="hotfix-rule",
                type="feedback",
                keywords=["hotfix"],
                body="Backport hotfixes to the stable branch.",
            ).to_markdown()
        )
        manager = self._manager(env, [_msg("user", "ship the hotfix")])
        (msg,) = list(auto_include_lessons_hook(manager))
        assert isinstance(msg, Message)
        assert "Backport hotfixes to the stable branch." in msg.content
        # ...and one retired mid-conversation stops being one.
        (mem / "release-rule.md").write_text(
            MemoryEntry(
                name="release-rule",
                type="feedback",
                status="historical",
                keywords=["stable release"],
                body="Verify the tag before announcing.",
            ).to_markdown()
        )
        assert [lesson.path.name for lesson in _get_memory_lessons(env)] == [
            "hotfix-rule.md"
        ]

    def test_failed_memory_load_is_retried(self, env):
        from gptme.tools.lessons import _get_memory_lessons

        with patch("gptme.memory.MemoryStore.from_workspace", side_effect=OSError):
            assert _get_memory_lessons(env) == []
        assert [lesson.path.name for lesson in _get_memory_lessons(env)] == [
            "release-rule.md"
        ]

    def test_description_only_memory_delivers_description(self, env):
        from gptme.memory import MemoryEntry

        (env / "mem" / "rollback-rule.md").write_text(
            MemoryEntry(
                name="rollback-rule",
                type="feedback",
                keywords=["rollback"],
                description="Snapshot the database before any rollback.",
            ).to_markdown()
        )
        manager = self._manager(env, [_msg("user", "do the rollback")])
        (msg,) = list(auto_include_lessons_hook(manager))
        assert isinstance(msg, Message)
        body = msg.content.split("## rollback-rule", 1)[-1]
        assert "Snapshot the database before any rollback." in body


def test_autouse_fixture_isolates_memory_roots_from_mocked_config():
    """Mocking get_config defeats the env opt-out; roots must still be empty."""
    from gptme.memory.roots import resolve_roots
    from gptme.tools.lessons import _get_memory_lessons

    roots = resolve_roots()
    assert [r.scope for r in roots] == ["explicit"]
    assert not any(roots[0].path.iterdir())
    with patch("gptme.tools.lessons.get_config", return_value=MagicMock()):
        assert _get_memory_lessons(None) == []


# --- Slash-invoked skills must not re-match themselves (gptme/gptme#6001) ---


def _skill(name: str, body: str) -> Lesson:
    return Lesson(
        path=Path(f"/skills/{name}/SKILL.md"),
        metadata=LessonMetadata(name=name),
        title=name,
        description="test skill",
        category="skills",
        body=body,
    )


def _skill_prompt(skill: Lesson, args: str = "") -> Message:
    from gptme.lessons.skill_commands import build_skill_prompt

    content = build_skill_prompt(skill, MagicMock(), args, args.split())
    return Message("user", content, metadata={"skill_invocation_id": "inv-1"})


class TestSlashInvokedSkillIsNotAmbientMatched:
    def _run_hook(self, messages: list[Message], lessons: list[Lesson]):
        manager = MagicMock()
        manager.log.messages = messages
        manager.chat_id = "test-chat"
        config = MagicMock()
        config.get_env_bool.side_effect = lambda key, default: default
        config.get_env.return_value = None
        idx = MagicMock()
        idx.lessons = lessons
        with (
            patch("gptme.tools.lessons.get_config", return_value=config),
            patch("gptme.tools.lessons._get_lesson_index", return_value=idx),
            patch("gptme.tools.lessons.active_matches", side_effect=lambda _i, m: m),
        ):
            return list(auto_include_lessons_hook(manager))

    @pytest.mark.parametrize(
        ("name", "body"),
        [
            # Long name: also mentioned in its own body.
            ("python-repl", "Use the python-repl to evaluate snippets."),
            # Short name: matched only through the /skill:plan header.
            ("plan", "Write a step-by-step plan before editing."),
        ],
    )
    def test_invoked_skill_is_not_reincluded(self, name: str, body: str):
        skill = _skill(name, body)
        assert self._run_hook([_skill_prompt(skill)], [skill]) == []

    def test_invoked_skill_stays_deduped_on_later_turns(self):
        skill = _skill("plan", "Write a step-by-step plan before editing.")
        messages = [
            _skill_prompt(skill),
            _msg("assistant", "Here is the plan."),
            _msg("user", "now run /skill:plan again mentally"),
        ]
        assert self._run_hook(messages, [skill]) == []

    def test_invoked_skill_does_not_hide_a_case_distinct_skill(self):
        """Skill commands are case-sensitive: /skill:deploy is not /skill:Deploy."""
        invoked = _skill("deploy", "deploy other things.")
        distinct = _skill("Deploy", "Deploy things with deploy-tool.")
        messages = [
            _skill_prompt(invoked),
            _msg("assistant", "ok"),
            _msg("user", "please run /skill:Deploy deploy-tool"),
        ]
        results = self._run_hook(messages, [distinct, invoked])
        assert len(results) == 1
        assert "/skills/Deploy/SKILL.md" in results[0].content
        assert "/skills/deploy/SKILL.md" not in results[0].content

    def test_other_lessons_still_match_skill_body_and_args(self):
        skill = _skill("plan", "Write a plan. Consider the database migration.")
        by_body = _lesson("/lessons/db.md", "DB", keywords=["database migration"])
        by_args = _lesson("/lessons/auth.md", "Auth", keywords=["oauth refresh"])
        results = self._run_hook(
            [_skill_prompt(skill, "fix oauth refresh")], [skill, by_body, by_args]
        )
        assert len(results) == 1
        content = results[0].content
        assert "/lessons/db.md" in content
        assert "/lessons/auth.md" in content
        assert "/skills/plan/SKILL.md" not in content

    def test_typed_header_without_invocation_metadata_still_matches(self):
        skill = _skill("plan", "Write a plan.")
        results = self._run_hook([_msg("user", "Skill invoked: /skill:plan")], [skill])
        assert len(results) == 1
        assert "/skills/plan/SKILL.md" in results[0].content

    def test_extract_message_content_drops_skill_header(self):
        skill = _skill("plan", "Write a plan.")
        content = _extract_message_content([_skill_prompt(skill, "now")])
        assert "skill:plan" not in content
        assert content == "now\n\nWrite a plan."
