"""Test auto-naming functionality for conversations."""

import os

import pytest
import requests

from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)


@pytest.mark.timeout(30)
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    "glm" in os.getenv("MODEL", "").lower(),
    reason="GLM models are too slow for 30s auto-naming timeout",
)
def test_auto_naming_generates_display_name(
    event_listener, wait_for_event, auth_headers
):
    """Test that auto-naming generates a display name after the first assistant response."""
    port = event_listener["port"]
    conversation_id = event_listener["conversation_id"]
    session_id = event_listener["session_id"]

    # Add a user message that should trigger meaningful auto-naming
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": "Help me debug a Python script that's not working. Short answer.",
        },
        headers=auth_headers,
    )

    # Wait for message_added event
    assert wait_for_event(event_listener, "message_added")

    # Trigger generation with a real model
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id},
        headers=auth_headers,
    )

    # Wait for generation events
    assert wait_for_event(event_listener, "generation_started")

    # Wait for config_changed event (from auto-naming) - this comes before generation_complete
    assert wait_for_event(event_listener, "config_changed")

    print("✅ Successfully received config_changed event!")

    # Verify the display name was saved to config
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.from_logdir(logdir)

    assert chat_config.name is not None
    assert chat_config.name != ""
    assert len(chat_config.name) > 0
    print(f"Auto-generated display name: '{chat_config.name}'")

    # Verify it's a reasonable length (should be concise)
    assert len(chat_config.name) <= 50


@pytest.mark.timeout(45)
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    "claude-haiku" in os.getenv("MODEL", "").lower()
    or "glm" in os.getenv("MODEL", "").lower(),
    reason="Claude Haiku can exceed the SSE completion timeout here; GLM is too slow for auto-naming timeout",
)
def test_auto_naming_only_runs_once(event_listener, wait_for_event, auth_headers):
    """Test that auto-naming doesn't overwrite existing names."""
    port = event_listener["port"]
    conversation_id = event_listener["conversation_id"]
    session_id = event_listener["session_id"]

    # Set a predefined name via config update
    requests.patch(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/config",
        json={"chat": {"name": "Predefined Name"}},
        headers=auth_headers,
    )

    # Add user message and trigger generation
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Hello there. We are testing, just say 'hi'"},
        headers=auth_headers,
    )

    assert wait_for_event(event_listener, "message_added")

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id},
        headers=auth_headers,
    )

    # Wait for generation to complete
    assert wait_for_event(event_listener, "generation_started")

    # Should NOT get a config_changed event from auto-naming since name already exists
    # We'll wait a bit to make sure it doesn't happen
    assert not wait_for_event(event_listener, "config_changed", timeout=3)

    assert wait_for_event(event_listener, "generation_complete", timeout=30)

    # Verify that the config didn't change after generation
    assert not wait_for_event(event_listener, "config_changed", timeout=1)

    # Check that the predefined name wasn't changed
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.from_logdir(logdir)

    assert chat_config.name == "Predefined Name"
    print(f"Display name preserved: '{chat_config.name}'")


@pytest.mark.timeout(30)
@pytest.mark.slow
@pytest.mark.requires_api
@pytest.mark.skipif(
    "claude-haiku" in os.getenv("MODEL", "").lower()
    or "glm" in os.getenv("MODEL", "").lower(),
    reason="Claude Haiku outputs thinking tags; GLM is too slow for auto-naming timeout",
)
def test_auto_naming_meaningful_content(event_listener, wait_for_event, auth_headers):
    """Test that auto-naming generates contextually relevant names."""
    port = event_listener["port"]
    conversation_id = event_listener["conversation_id"]
    session_id = event_listener["session_id"]

    # Use a simple but specific user message to test contextual naming
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": "How do I center a div in CSS? Short answer please.",
        },
        headers=auth_headers,
    )

    assert wait_for_event(event_listener, "message_added")

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
        json={"session_id": session_id},
        headers=auth_headers,
    )

    assert wait_for_event(event_listener, "generation_started")

    # Wait for config_changed event
    assert wait_for_event(event_listener, "config_changed", timeout=20)

    # Check that the generated name is contextually relevant
    logdir = get_logs_dir() / conversation_id
    chat_config = ChatConfig.from_logdir(logdir)

    assert chat_config.name is not None, "Expected auto-generated name but got None"
    name = chat_config.name.lower()
    print(f"Auto-generated display name: '{chat_config.name}'")

    # Should contain relevant keywords (being flexible since LLM might use different terms)
    relevant_keywords = [
        "css",
        "div",
        "center",
        "centering",
        "layout",
        "styling",
        "web",
    ]
    has_relevant_content = any(keyword in name for keyword in relevant_keywords)
    assert has_relevant_content, (
        f"Generated name '{chat_config.name}' doesn't seem contextually relevant. Expected keywords: {relevant_keywords}"
    )


# Unit tests for try_auto_name
def test_try_auto_name_skips_when_name_set(tmp_path):
    """Test that try_auto_name returns None when config already has a name."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util.auto_naming import try_auto_name

    config = ChatConfig(_logdir=tmp_path)
    config.name = "Existing Name"

    messages = [
        Message("user", "Help me debug a Python script"),
        Message("assistant", "Sure, I can help with that. What's the error?"),
    ]

    result = try_auto_name(config, messages, "test/model")
    assert result is None
    assert config.name == "Existing Name"


def test_try_auto_name_skips_when_no_assistant_msgs(tmp_path):
    """Test that try_auto_name returns None when no assistant messages exist."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util.auto_naming import try_auto_name

    config = ChatConfig(_logdir=tmp_path)

    messages = [Message("user", "Hello")]

    result = try_auto_name(config, messages, "test/model")
    assert result is None
    assert config.name is None


def test_try_auto_name_skips_when_too_many_assistant_msgs(tmp_path):
    """Test that try_auto_name returns None after max_assistant_msgs is exceeded."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util.auto_naming import try_auto_name

    config = ChatConfig(_logdir=tmp_path)

    messages = [
        Message("user", "msg1"),
        Message("assistant", "reply1"),
        Message("user", "msg2"),
        Message("assistant", "reply2"),
        Message("user", "msg3"),
        Message("assistant", "reply3"),
        Message("user", "msg4"),
        Message("assistant", "reply4"),  # 4 assistant msgs > default max of 3
    ]

    result = try_auto_name(config, messages, "test/model")
    assert result is None


# Unit tests for validation function
def test_minimum_context_threshold():
    """Test that LLM naming returns None when context is too short."""
    from gptme.message import Message
    from gptme.util.auto_naming import _generate_llm_name

    # Very short conversation - should skip LLM naming due to minimum threshold
    short_messages = [
        Message("system", "You are a helpful assistant."),
        Message("user", "hi"),
        Message("assistant", "Hello!"),
    ]

    # This should return None because context is too short (< 50 chars)
    # without even attempting an LLM call
    result = _generate_llm_name(short_messages, "test/model")
    assert result is None, "Expected None for short context"

    # Slightly longer but still under threshold
    borderline_messages = [
        Message("user", "Hello there"),
        Message("assistant", "Hi! How can I help?"),
    ]
    result = _generate_llm_name(borderline_messages, "test/model")
    assert result is None, "Expected None for borderline short context"


def test_invalid_title_detection():
    """Test that error-like title responses are correctly identified."""
    from gptme.util.auto_naming import _is_invalid_title

    # These should be detected as invalid
    invalid_titles = [
        # Edge cases
        "",  # Empty string
        "   ",  # Whitespace only
        "\t\n",  # Tab and newline only
        # Error patterns
        "Conversation content missing",
        "Missing Conversation Details",
        "content missing",
        "Unable to generate title",
        "I cannot determine the topic",
        "I don't have enough information",
        "I'm sorry, but I can't",
        "Sorry, cannot generate",
        "Unfortunately there's not enough context",
        "Not enough information",
        "Insufficient context",
        "No information available",
        "No context provided",
        "Empty conversation",
        "Missing details here",
        "Details missing from context",
        "N/A",
        "Not applicable",
        "Not available",
        "Title: Python Help",  # Model repeating prompt
        "Name: Debug Session",  # Model repeating prompt
        "I think this is about debugging Python code and it seems to be related to web development",  # Too long
        "The conversation appears to be about Python",  # Starts with explanation
        "Based on the context provided",  # Explanation prefix
        "Here is a title for this conversation",  # Explanation prefix
    ]

    for title in invalid_titles:
        assert _is_invalid_title(title), f"Expected '{title}' to be invalid"

    # These should be valid titles
    valid_titles = [
        "Python debugging help",
        "CSS layout issue",
        "API integration guide",
        "Website creation task",
        "Debug script error",
        "Install dependencies",
        "Fix login bug",
        "Update database schema",
        "Exactly eight words to test the boundary here",  # 8 words (boundary case)
    ]

    for title in valid_titles:
        assert not _is_invalid_title(title), f"Expected '{title}' to be valid"


def test_generate_conversation_name_returns_none_on_llm_failure():
    """Test that generate_conversation_name returns None (not random) when LLM strategy fails.

    This allows callers to retry on subsequent turns when more context is available,
    rather than immediately falling back to a random name.
    """
    from gptme.message import Message
    from gptme.util.auto_naming import generate_conversation_name

    # Short conversation that will cause LLM naming to fail
    short_messages = [
        Message("user", "hi"),
        Message("assistant", "Hello!"),
    ]

    # With LLM strategy, should return None (not a random name) when context is insufficient
    result = generate_conversation_name(
        strategy="llm",
        messages=short_messages,
        model="test/model",
    )

    # Should be None to allow retry, not a random name
    assert result is None, (
        f"Expected None when LLM naming fails, got '{result}'. "
        "generate_conversation_name should not fall back to random names when "
        "LLM strategy is explicitly requested."
    )


def test_try_auto_name_keeps_name_saved_concurrently(tmp_path, monkeypatch):
    """A name saved on disk while the LLM call was in flight wins."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util import auto_naming

    config = ChatConfig(_logdir=tmp_path)
    messages = [
        Message("user", "Help me debug a Python script"),
        Message("assistant", "Sure, what's the error?"),
    ]

    def _slow_name(_messages, _model):
        # Simulate a sibling thread finishing first
        other = ChatConfig(_logdir=tmp_path)
        other.name = "First Name"
        other.save()
        return "Second Name"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", _slow_name)

    result = auto_naming.try_auto_name(config, messages, "test/model")
    assert result is None
    assert config.name == "First Name"
    assert config.title == ChatConfig.from_logdir(tmp_path).title


def test_try_auto_name_leaves_a_deleted_conversation_deleted(tmp_path, monkeypatch):
    """The name can arrive after the user deleted the conversation."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util import auto_naming

    logdir = tmp_path / "conv"
    logdir.mkdir()

    def delete_meanwhile(*args, **kwargs):
        logdir.rmdir()
        return "Too late"

    monkeypatch.setattr(auto_naming, "auto_generate_display_name", delete_meanwhile)
    config = ChatConfig(_logdir=logdir)
    messages = [Message("user", "hi"), Message("assistant", "hello")]

    assert auto_naming.try_auto_name(config, messages, "test/model") is None
    assert not logdir.exists()


def test_try_auto_name_keeps_settings_saved_concurrently(tmp_path, monkeypatch):
    """Settings saved while the LLM call was in flight are not reverted."""
    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.util import auto_naming

    ChatConfig(_logdir=tmp_path, model="test/original", tools=["shell"]).save()
    config = ChatConfig.from_logdir(tmp_path)
    messages = [
        Message("user", "Help me debug a Python script"),
        Message("assistant", "Sure, what's the error?"),
    ]

    def _name_during_settings_change(_messages, _model):
        other = ChatConfig.from_logdir(tmp_path)
        other.model = "test/changed"
        other.tools = ["shell", "read"]
        other.save()
        return "Debug Python"

    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", _name_during_settings_change
    )

    result = auto_naming.try_auto_name(config, messages, "test/model")

    assert result == "Debug Python"
    assert config.name == "Debug Python"
    saved = ChatConfig.from_logdir(tmp_path)
    assert saved.name == "Debug Python"
    assert saved.model == "test/changed"
    assert saved.tools == ["shell", "read"]


def test_auto_name_event_carries_saved_settings(tmp_path, monkeypatch):
    """The config_changed event must not show clients the step's older config."""
    pytest.importorskip("flask", reason="flask not installed, install server extras")

    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.server import session_step
    from gptme.util import auto_naming

    ChatConfig(_logdir=tmp_path, model="test/original").save()
    config = ChatConfig.from_logdir(tmp_path)

    def _name_during_settings_change(_messages, _model):
        other = ChatConfig.from_logdir(tmp_path)
        other.model = "test/changed"
        other.save()
        return "Debug Python"

    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", _name_during_settings_change
    )
    events: list[dict] = []
    monkeypatch.setattr(
        session_step.SessionManager,
        "add_event",
        lambda _conversation_id, event: events.append(event),
    )

    session_step._auto_name_and_notify(
        config,
        [Message("user", "Help me debug"), Message("assistant", "Sure")],
        "test/model",
        "test-auto-name-event",
    )

    assert len(events) == 1
    chat = events[0]["config"]["chat"]
    assert chat["name"] == "Debug Python"
    assert chat["model"] == "test/changed"
