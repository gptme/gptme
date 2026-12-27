import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_default_models.py"
_SPEC = importlib.util.spec_from_file_location("check_default_models", _SCRIPT)
assert _SPEC and _SPEC.loader
check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(check)


def _catalog(**models):
    return {provider: {"models": listed} for provider, listed in models.items()}


def test_reports_deprecated_and_unlisted_defaults(tmp_path):
    (tmp_path / "llm/models").mkdir(parents=True)
    (tmp_path / "llm/__init__.py").write_text(
        "PROVIDER_DEFAULT_MODELS: dict[str, str] = {\n"
        '    "openai": "openai/old",\n'
        '    "moonshot": "moonshot/gone",\n'
        '    "requesty": "requesty/anthropic/haiku",\n'
        "}\n"
    )
    (tmp_path / "llm/models/recommended.py").write_text(
        "RECOMMENDED_MODELS: dict[str, str] = {\n"
        '    "openrouter": "vendor/model@host",\n'
        '    "gptme": "openrouter/vendor/model",\n'
        "}\n"
        'SUMMARY_MODELS: dict[str, str] = {"gemini": "flash"}\n'
    )
    catalog = _catalog(
        openai={"old": {"status": "deprecated"}},
        moonshotai={"new": {}},
        requesty={"haiku": {}},
        openrouter={"vendor/model": {}},
        google={"flash": {"status": "beta"}},
    )

    assert check.find_problems(tmp_path, catalog) == [
        'deprecated: PROVIDER_DEFAULT_MODELS["openai"] = "openai/old" (llm/__init__.py)',
        'not listed: PROVIDER_DEFAULT_MODELS["moonshot"] = "moonshot/gone" (llm/__init__.py)',
    ]


def test_finds_every_list_in_the_source():
    """Renaming or moving a list must not make the weekly check pass silently."""
    for file, name in check.DEFAULTS:
        assert check.read_defaults(check.GPTME_SRC, file, name)
