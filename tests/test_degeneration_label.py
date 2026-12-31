def test_degeneration_provider_label():
    from gptme.llm.llm_openai import _degeneration_provider_label

    assert (
        _degeneration_provider_label(
            "openrouter",
            "openrouter/deepseek/deepseek-v4@modal",
            "openrouter/deepseek/deepseek-v4@modal",
        )
        == "openrouter@modal"
    )
    assert (
        _degeneration_provider_label("openrouter", "openrouter/x@together", None)
        == "openrouter@together"
    )
    assert (
        _degeneration_provider_label("venice", "venice/deepseek-v4-1-flash", None)
        == "venice"
    )
