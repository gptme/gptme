"""Guard against docs/tool-formats.rst drifting from the model registry.

The "How well populated is this?" section says which providers carry no
``default_tool_format``. It names no counts on purpose: they changed with every
model and made pull requests conflict that had nothing to do with each other.
"""

from typing import TYPE_CHECKING

from gptme.llm.models.data import MODELS

if TYPE_CHECKING:
    from gptme.llm.models.types import Provider


def test_excluded_providers_really_are_excluded():
    """anthropic/mock are documented as deliberately not stamped."""
    excluded: list[Provider] = ["anthropic", "mock"]
    for provider in excluded:
        stamped = [
            name
            for name, props in MODELS[provider].items()
            if props.get("default_tool_format")
        ]
        assert not stamped, (
            f"{provider} models now carry default_tool_format ({stamped}), but "
            "docs/tool-formats.rst documents them as excluded"
        )


def test_empty_registry_providers_have_no_static_entries():
    """azure/local/nvidia/gptme are documented as having no static registry entries.

    These are OpenAI-compat providers that inherit default_tool_format at
    resolution time rather than from a per-model entry in the static registry.
    If a static entry is added for any of them, the docs must be updated to
    reflect it (the count and the explanation both change).
    """
    empty_registry: list[Provider] = ["azure", "local", "nvidia", "gptme"]
    for provider in empty_registry:
        if provider in MODELS:
            entries = MODELS[provider]
            assert not entries, (
                f"'{provider}' is documented as having no static registry entries "
                "(docs/tool-formats.rst), but now has "
                f"{len(entries)} ({list(entries)}) — update the docs to reflect "
                "the new entries, or keep the provider registry-free"
            )
