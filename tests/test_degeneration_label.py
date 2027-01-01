def test_degeneration_provider_label():
    from gptme.llm.llm_openai import _degeneration_provider_label

    assert (
        _degeneration_provider_label(
            "openrouter",
            "openrouter/deepseek/deepseek-v4@modal",
            "openrouter/deepseek/deepseek-v4@modal",
            uses_openrouter_backend=True,
        )
        == "openrouter@modal"
    )
    assert (
        _degeneration_provider_label(
            "openrouter",
            "openrouter/x@Together",
            None,
            uses_openrouter_backend=True,
        )
        == "openrouter@together"
    )
    assert (
        _degeneration_provider_label(
            "openrouter",
            "openrouter/x@together,fireworks",
            None,
            uses_openrouter_backend=True,
        )
        == "openrouter"
    )
    assert (
        _degeneration_provider_label(
            "venice", "venice/deepseek-v4-1-flash", None, uses_openrouter_backend=False
        )
        == "venice"
    )
    assert (
        _degeneration_provider_label(
            "local", "local/qwen@q4_k_m", None, uses_openrouter_backend=False
        )
        == "local"
    )
