"""Tests for the model selection attestation module (Phase 0)."""

import json
from contextvars import Context, copy_context
from unittest.mock import MagicMock

import pytest

from gptme.model_attestation import (
    ModelSelectionTrace,
    create_selection_trace,
    get_selection_trace,
    set_selection_trace,
)


def make_trace(
    requested="anthropic/claude-sonnet-4-6",
    resolved="anthropic/claude-sonnet-4-6",
    source_kind="cli",
    transport="anthropic",
    backend="anthropic",
) -> ModelSelectionTrace:
    return create_selection_trace(
        requested_model=requested,
        resolved_model=resolved,
        source_kind=source_kind,
        source_value=requested,
        transport_provider=transport,
        backend_provider=backend,
    )


def test_create_selection_trace_basic():
    trace = make_trace()
    assert trace.selection is not None
    assert trace.selection.requested_model == "anthropic/claude-sonnet-4-6"
    assert trace.selection.resolved_model == "anthropic/claude-sonnet-4-6"
    assert trace.selection.transport_provider == "anthropic"
    assert trace.selection.backend_provider == "anthropic"
    assert trace.identity is not None
    assert trace.identity.attestation_level == "selection_only"


def test_create_selection_trace_alias_resolution():
    trace = create_selection_trace(
        requested_model="gptme/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="gptme/claude-sonnet-4-6",
        transport_provider="gptme",
        backend_provider="anthropic",
        alias_target="anthropic/claude-sonnet-4-6",
        resolution_notes=["gptme suffix match", "anthropic-first tie-break"],
    )
    assert trace.selection is not None
    assert trace.selection.transport_provider == "gptme"
    assert trace.selection.backend_provider == "anthropic"
    assert trace.selection.alias_target == "anthropic/claude-sonnet-4-6"
    assert len(trace.selection.resolution_notes) == 2


def test_schema_field():
    trace = make_trace()
    assert trace.schema == "gptme.model-attestation/v0"


def test_to_dict_roundtrip():
    trace = make_trace(
        requested="openrouter/anthropic/claude-sonnet-4-6",
        resolved="anthropic/claude-sonnet-4-6",
        source_kind="api_request",
        transport="openrouter",
        backend="anthropic",
    )
    d = trace.to_dict()
    assert d["schema"] == "gptme.model-attestation/v0"
    assert d["selection"]["requested_model"] == "openrouter/anthropic/claude-sonnet-4-6"
    assert d["selection"]["transport_provider"] == "openrouter"
    assert d["selection"]["backend_provider"] == "anthropic"
    assert d["identity"]["attestation_level"] == "selection_only"

    # Round-trip through from_dict
    trace2 = ModelSelectionTrace.from_dict(d)
    assert trace2.selection is not None
    assert trace2.identity is not None
    assert trace2.selection.requested_model == trace.selection.requested_model  # type: ignore[union-attr]
    assert trace2.selection.resolved_model == trace.selection.resolved_model  # type: ignore[union-attr]
    assert trace2.selection.transport_provider == trace.selection.transport_provider  # type: ignore[union-attr]
    assert trace2.selection.backend_provider == trace.selection.backend_provider  # type: ignore[union-attr]
    assert trace2.identity.attestation_level == trace.identity.attestation_level  # type: ignore[union-attr]


def test_to_json_roundtrip():
    trace = make_trace()
    json_str = trace.to_json()
    d = json.loads(json_str)
    assert d["schema"] == "gptme.model-attestation/v0"
    trace2 = ModelSelectionTrace.from_dict(d)
    assert trace2.selection is not None
    assert trace2.selection.requested_model == trace.selection.requested_model  # type: ignore[union-attr]


def test_from_dict_wrong_schema():
    d = {"schema": "wrong/v0", "selected_at": "2026-08-01T00:00:00Z"}
    with pytest.raises(ValueError, match="Unsupported schema"):
        ModelSelectionTrace.from_dict(d)


def test_session_trace_storage():
    trace = make_trace()
    set_selection_trace(trace)
    retrieved = get_selection_trace()
    assert retrieved is trace

    # Reset
    set_selection_trace(None)
    assert get_selection_trace() is None


def test_session_trace_storage_is_context_local():
    parent_trace = make_trace(requested="anthropic/parent")
    child_trace = make_trace(requested="anthropic/child")
    set_selection_trace(parent_trace)

    child_context = copy_context()
    child_context.run(set_selection_trace, child_trace)
    empty_context = Context()

    assert get_selection_trace() is parent_trace
    assert child_context.run(get_selection_trace) is child_trace
    assert empty_context.run(get_selection_trace) is None


def test_session_trace_distinguishes_providers():
    """Phase 0 acceptance: trace distinguishes transport vs backend provider."""
    trace = create_selection_trace(
        requested_model="gptme/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="gptme/claude-sonnet-4-6",
        transport_provider="gptme",
        backend_provider="anthropic",
    )
    assert trace.selection is not None
    assert trace.identity is not None
    assert trace.selection.transport_provider != trace.selection.backend_provider
    assert trace.selection.requested_model != trace.selection.resolved_model
    assert trace.identity.attestation_level == "selection_only"


def test_source_kinds():
    for kind in (
        "cli",
        "api_request",
        "chat_config",
        "models.default",
        "MODEL",
        "acp_runtime",
    ):
        trace = make_trace(source_kind=kind)
        assert trace.selection is not None
        assert trace.selection.source.kind == kind


def test_record_selection_trace_uses_tracked_config_source():
    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta

    model = "anthropic/claude-sonnet-4-6"
    config = _config()
    config.chat.model = model
    config._model_source = ("models.default", model)

    _record_selection_trace(
        config,
        model,
        model,
        model,
        "anthropic",
        ModelMeta(provider="anthropic", model="claude-sonnet-4-6", context=200_000),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.source.kind == "models.default"
    assert trace.selection.source.value == model


def test_record_selection_trace_ignores_stale_tracked_source():
    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta

    requested = "openai/gpt-5"
    config = _config()
    config.chat.model = requested
    config._model_source = (
        "models.default",
        "anthropic/claude-sonnet-4-6",
    )

    _record_selection_trace(
        config,
        requested,
        requested,
        requested,
        "openai",
        ModelMeta(provider="openai", model="gpt-5", context=400_000),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.source.kind == "cli"
    assert trace.selection.source.value == requested


def _config() -> MagicMock:
    config = MagicMock()
    config.chat = MagicMock(model=None)
    config.user.models.default = None
    config.get_env.return_value = None
    return config


def test_record_selection_trace_resolves_gptme_backend():
    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta

    _record_selection_trace(
        _config(),
        "gptme/claude-sonnet-4-6",
        "gptme/claude-sonnet-4-6",
        "gptme/anthropic/claude-sonnet-4-6",
        "gptme",
        ModelMeta(
            provider="gptme",
            model="anthropic/claude-sonnet-4-6",
            context=200_000,
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.requested_model == "gptme/claude-sonnet-4-6"
    assert trace.selection.resolved_model == "gptme/anthropic/claude-sonnet-4-6"
    assert trace.selection.transport_provider == "gptme"
    assert trace.selection.backend_provider == "anthropic"
    assert trace.selection.resolution_notes == [
        "resolved backend model from provider catalog"
    ]


def test_record_selection_trace_resolves_openrouter_backend():
    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta

    model = "openrouter/anthropic/claude-sonnet-4-6"
    _record_selection_trace(
        _config(),
        model,
        model,
        model,
        "openrouter",
        ModelMeta(
            provider="openrouter",
            model="anthropic/claude-sonnet-4-6",
            context=200_000,
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.resolved_model == model
    assert trace.selection.transport_provider == "openrouter"
    assert trace.selection.backend_provider == "anthropic"


def test_record_selection_trace_resolves_openrouter_backed_gptme_backend():
    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta

    requested = "gptme/gpt-5.4"
    resolved = "gptme/openrouter/openai/gpt-5.4"
    _record_selection_trace(
        _config(),
        requested,
        requested,
        resolved,
        "gptme",
        ModelMeta(
            provider="gptme",
            model="openrouter/openai/gpt-5.4",
            context=400_000,
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.resolved_model == resolved
    assert trace.selection.transport_provider == "gptme"
    assert trace.selection.backend_provider == "openai"


def test_record_runtime_selection_resolves_server_model(monkeypatch):
    from gptme.llm.models import ModelMeta
    from gptme.model_attestation import record_runtime_selection

    monkeypatch.setattr(
        "gptme.llm.models.get_model",
        lambda _model: ModelMeta(
            provider="gptme",
            model="anthropic/claude-sonnet-4-6",
            context=200_000,
        ),
    )

    trace = record_runtime_selection("gptme/claude-sonnet-4-6", "api_request")
    assert trace.selection is not None
    assert trace.selection.source.kind == "api_request"
    assert trace.selection.resolved_model == "gptme/anthropic/claude-sonnet-4-6"
    assert trace.selection.backend_provider == "anthropic"
    assert get_selection_trace() is trace


def test_record_runtime_selection_preserves_alias_resolution(monkeypatch):
    from gptme.llm.models import MODEL_ALIASES, ModelMeta
    from gptme.model_attestation import record_runtime_selection

    monkeypatch.setitem(
        MODEL_ALIASES,
        "openai-subscription",
        {"gpt-5.6": "gpt-5.6-sol"},
    )
    monkeypatch.setattr(
        "gptme.llm.models.get_model",
        lambda _model: ModelMeta(
            provider="openai-subscription",
            model="gpt-5.6:high",
            context=400_000,
        ),
    )

    model = "openai-subscription/gpt-5.6:high"
    trace = record_runtime_selection(model, "api_request")

    assert trace.selection is not None
    assert trace.selection.requested_model == model
    assert trace.selection.alias_target == "openai-subscription/gpt-5.6-sol"
    assert trace.selection.resolved_model == "openai-subscription/gpt-5.6-sol"
    assert trace.selection.backend_provider == "openai-subscription"
    assert trace.selection.resolution_notes == [
        "resolved model alias for metadata lookup"
    ]


def test_record_selection_trace_preserves_alias_resolution(monkeypatch):
    from gptme.init import MODEL_ALIASES, _record_selection_trace
    from gptme.llm.models import ModelMeta

    monkeypatch.setitem(
        MODEL_ALIASES,
        "anthropic",
        {"claude-haiku-4-5": "claude-haiku-4-5-20251001"},
    )
    _record_selection_trace(
        _config(),
        "anthropic/claude-haiku-4-5",
        "anthropic/claude-haiku-4-5",
        "anthropic/claude-haiku-4-5",
        "anthropic",
        ModelMeta(provider="anthropic", model="claude-haiku-4-5", context=200_000),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.alias_target == "anthropic/claude-haiku-4-5-20251001"
    assert trace.selection.resolved_model == "anthropic/claude-haiku-4-5-20251001"
    assert trace.selection.resolution_notes == [
        "resolved model alias for metadata lookup"
    ]


def test_record_selection_trace_preserves_reasoning_suffixed_alias(monkeypatch):
    from gptme.init import MODEL_ALIASES, _record_selection_trace
    from gptme.llm.models import ModelMeta

    monkeypatch.setitem(
        MODEL_ALIASES,
        "openai-subscription",
        {"gpt-5.6": "gpt-5.6-sol"},
    )
    model = "openai-subscription/gpt-5.6:high"
    _record_selection_trace(
        _config(),
        model,
        model,
        model,
        "openai-subscription",
        ModelMeta(
            provider="openai-subscription",
            model="gpt-5.6:high",
            context=400_000,
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.selection is not None
    assert trace.selection.requested_model == model
    assert trace.selection.alias_target == "openai-subscription/gpt-5.6-sol"
    assert trace.selection.resolved_model == "openai-subscription/gpt-5.6-sol"
    assert trace.selection.resolution_notes == [
        "resolved model alias for metadata lookup"
    ]


# Phase 1 registry bridge tests
def test_registry_record_set_when_available():
    """Test that registry_record is populated when a known model is in the registry."""
    trace = create_selection_trace(
        requested_model="anthropic/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="anthropic/claude-sonnet-4-6",
        transport_provider="anthropic",
        backend_provider="anthropic",
        registry_record="anthropic-claude-sonnet-4-6-001",
    )
    assert trace.identity is not None
    assert trace.identity.registry_record == "anthropic-claude-sonnet-4-6-001"


def test_registry_record_none_when_unknown():
    """Test that registry_record stays None for unknown models."""
    trace = create_selection_trace(
        requested_model="unknown/model",
        resolved_model="unknown/model",
        source_kind="cli",
        source_value="unknown/model",
        transport_provider="unknown",
        backend_provider="unknown",
        registry_record=None,
    )
    assert trace.identity is not None
    assert trace.identity.registry_record is None


def test_attestation_level_provider_claim():
    """Test that attestation_level can be set to provider_claim."""
    trace = create_selection_trace(
        requested_model="anthropic/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="anthropic/claude-sonnet-4-6",
        transport_provider="anthropic",
        backend_provider="anthropic",
        registry_record="anthropic-claude-sonnet-4-6-001",
    )
    assert trace.identity is not None
    # Manually set attestation level (as would be done in _record_selection_trace)
    trace.identity.attestation_level = "provider_claim"
    assert trace.identity.attestation_level == "provider_claim"


def test_catalog_observed_at_set():
    """Test that catalog_observed_at can be set from registry."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    trace = create_selection_trace(
        requested_model="anthropic/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="anthropic/claude-sonnet-4-6",
        transport_provider="anthropic",
        backend_provider="anthropic",
        registry_record="anthropic-claude-sonnet-4-6-001",
    )
    assert trace.identity is not None
    # Manually set catalog_observed_at (as would be done in _record_selection_trace)
    trace.identity.catalog_observed_at = now
    assert trace.identity.catalog_observed_at == now


def test_registry_record_roundtrip_to_dict():
    """Test that registry_record survives serialization."""
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    trace = create_selection_trace(
        requested_model="anthropic/claude-sonnet-4-6",
        resolved_model="anthropic/claude-sonnet-4-6",
        source_kind="cli",
        source_value="anthropic/claude-sonnet-4-6",
        transport_provider="anthropic",
        backend_provider="anthropic",
        registry_record="anthropic-claude-sonnet-4-6-001",
    )
    assert trace.identity is not None
    trace.identity.attestation_level = "provider_claim"
    trace.identity.catalog_observed_at = now

    # Serialize and deserialize
    d = trace.to_dict()
    assert d["identity"]["registry_record"] == "anthropic-claude-sonnet-4-6-001"
    assert d["identity"]["attestation_level"] == "provider_claim"

    # Round-trip
    trace2 = ModelSelectionTrace.from_dict(d)
    assert trace2.identity is not None
    assert trace2.identity.registry_record == "anthropic-claude-sonnet-4-6-001"
    assert trace2.identity.attestation_level == "provider_claim"
    assert trace2.identity.catalog_observed_at is not None


# Tests that exercise the actual registry lookup path (not just field assignment)
def test_record_runtime_selection_with_registry_available(monkeypatch):
    """Test that record_runtime_selection enriches the trace when registry is available.

    Patches lookup_model on the real module (if installed) or injects a fake module;
    both paths verify the function correctly reads registry records into the trace.
    """
    import sys
    import types
    from datetime import datetime, timezone
    from types import SimpleNamespace

    import gptme.model_attestation as ma

    now = datetime.now(timezone.utc)
    fake_ref = SimpleNamespace(
        record_id="test-registry-record-001",
        observed_at=now,
        verification_status="verified",
    )

    if (
        "model_capability_registry" in sys.modules
        and sys.modules["model_capability_registry"] is not None
    ):
        # Real module is installed — patch lookup_model in place so the from-import picks it up
        monkeypatch.setattr(
            sys.modules["model_capability_registry"],
            "lookup_model",
            lambda model: fake_ref,
        )
    else:
        # Not installed — inject a fake module
        fake_mod = types.ModuleType("model_capability_registry")
        fake_mod.lookup_model = lambda model: fake_ref  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "model_capability_registry", fake_mod)

    trace = ma.record_runtime_selection(
        "anthropic/claude-sonnet-4-6", source_kind="api_request"
    )

    assert trace.identity is not None
    assert trace.identity.registry_record == "test-registry-record-001"
    assert trace.identity.attestation_level == "provider_claim"
    assert trace.identity.catalog_observed_at == now


def test_record_runtime_selection_with_unverified_registry_record(monkeypatch):
    """Test that a non-verified registry record sets registry_record but not provider_claim."""
    import sys
    import types
    from datetime import datetime, timezone
    from types import SimpleNamespace

    import gptme.model_attestation as ma

    now = datetime.now(timezone.utc)
    fake_ref = SimpleNamespace(
        record_id="test-registry-record-unverified",
        observed_at=now,
        verification_status="unverified",
    )

    if (
        "model_capability_registry" in sys.modules
        and sys.modules["model_capability_registry"] is not None
    ):
        monkeypatch.setattr(
            sys.modules["model_capability_registry"],
            "lookup_model",
            lambda model: fake_ref,
        )
    else:
        fake_mod = types.ModuleType("model_capability_registry")
        fake_mod.lookup_model = lambda model: fake_ref  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "model_capability_registry", fake_mod)

    trace = ma.record_runtime_selection(
        "anthropic/claude-sonnet-4-6", source_kind="api_request"
    )

    assert trace.identity is not None
    assert trace.identity.registry_record == "test-registry-record-unverified"
    assert trace.identity.attestation_level == "selection_only"  # not upgraded
    assert trace.identity.catalog_observed_at == now


def test_record_runtime_selection_without_registry(monkeypatch):
    """Test that record_runtime_selection degrades gracefully when registry is absent."""
    import sys

    import gptme.model_attestation as ma

    # Remove the real module (if present) and prevent any re-import
    monkeypatch.setitem(sys.modules, "model_capability_registry", None)

    trace = ma.record_runtime_selection(
        "anthropic/claude-sonnet-4-6", source_kind="api_request"
    )

    assert trace.identity is not None
    assert trace.identity.registry_record is None
    assert trace.identity.attestation_level == "selection_only"


def test_record_runtime_selection_absent_registry_does_not_warn(monkeypatch, caplog):
    """The registry is optional, so its absence must not log a WARNING per step."""
    import logging
    import sys

    import gptme.model_attestation as ma

    monkeypatch.setitem(sys.modules, "model_capability_registry", None)

    with caplog.at_level(logging.DEBUG, logger="gptme.model_attestation"):
        ma.record_runtime_selection(
            "anthropic/claude-sonnet-4-6", source_kind="api_request"
        )

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_record_runtime_selection_broken_registry_install_warns(monkeypatch, caplog):
    """An installed registry missing its own dependency stays visible."""
    import builtins
    import logging
    import sys

    import gptme.model_attestation as ma

    monkeypatch.delitem(sys.modules, "model_capability_registry", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "model_capability_registry":
            raise ModuleNotFoundError("No module named 'yaml'", name="yaml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with caplog.at_level(logging.DEBUG, logger="gptme.model_attestation"):
        trace = ma.record_runtime_selection(
            "anthropic/claude-sonnet-4-6", source_kind="api_request"
        )

    assert trace.identity is not None
    assert trace.identity.attestation_level == "selection_only"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "yaml" in warnings[0].getMessage()


def _raise_on_registry_import(monkeypatch, exc: Exception) -> None:
    """Make importing model_capability_registry raise ``exc``."""
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "model_capability_registry", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "model_capability_registry":
            raise exc
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_record_runtime_selection_registry_import_raising_warns(monkeypatch, caplog):
    """An installed registry whose import raises must not end the turn (#6875)."""
    import logging

    import gptme.model_attestation as ma

    _raise_on_registry_import(monkeypatch, RuntimeError("bad registry config"))

    with caplog.at_level(logging.DEBUG, logger="gptme.model_attestation"):
        trace = ma.record_runtime_selection(
            "anthropic/claude-sonnet-4-6", source_kind="api_request"
        )

    assert trace.identity is not None
    assert trace.identity.attestation_level == "selection_only"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "bad registry config" in warnings[0].getMessage()


def test_record_selection_trace_init_path_registry_import_raising_warns(monkeypatch):
    """The init.py path degrades the same way when the registry import raises."""
    import gptme.init as init_mod
    from gptme.llm.models import ModelMeta
    from gptme.model_attestation import get_selection_trace

    warned: list[str] = []
    monkeypatch.setattr(init_mod, "log_warn_once", warned.append)
    _raise_on_registry_import(monkeypatch, RuntimeError("bad registry config"))

    init_mod._record_selection_trace(
        _config(),
        "gptme/claude-sonnet-4-6",
        "gptme/claude-sonnet-4-6",
        "gptme/anthropic/claude-sonnet-4-6",
        "gptme",
        ModelMeta(
            provider="gptme", model="anthropic/claude-sonnet-4-6", context=200_000
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.identity is not None
    assert trace.identity.attestation_level == "selection_only"
    assert len(warned) == 1 and "bad registry config" in warned[0]


def test_record_selection_trace_init_path_with_registry(monkeypatch):
    """Test that _record_selection_trace (init.py) enriches the trace when registry is available.

    Exercises the init.py path specifically — alias resolution and resolution_notes
    are distinct from the model_attestation.py path and could diverge independently.
    """
    import sys
    import types
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from gptme.init import _record_selection_trace
    from gptme.llm.models import ModelMeta
    from gptme.model_attestation import get_selection_trace

    now = datetime.now(timezone.utc)
    fake_ref = SimpleNamespace(
        record_id="anthropic-claude-sonnet-4-6-001",
        observed_at=now,
        verification_status="verified",
    )

    lookup_keys: list[str] = []

    def capturing_lookup(model: str):
        lookup_keys.append(model)
        return fake_ref

    if (
        "model_capability_registry" in sys.modules
        and sys.modules["model_capability_registry"] is not None
    ):
        monkeypatch.setattr(
            sys.modules["model_capability_registry"],
            "lookup_model",
            capturing_lookup,
        )
    else:
        fake_mod = types.ModuleType("model_capability_registry")
        fake_mod.lookup_model = capturing_lookup  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "model_capability_registry", fake_mod)

    _record_selection_trace(
        _config(),
        "gptme/claude-sonnet-4-6",
        "gptme/claude-sonnet-4-6",
        "gptme/anthropic/claude-sonnet-4-6",
        "gptme",
        ModelMeta(
            provider="gptme", model="anthropic/claude-sonnet-4-6", context=200_000
        ),
    )

    trace = get_selection_trace()
    assert trace is not None and trace.identity is not None
    assert trace.identity.registry_record == "anthropic-claude-sonnet-4-6-001"
    assert trace.identity.attestation_level == "provider_claim"
    assert trace.identity.catalog_observed_at == now
    # The lookup key must be the canonical backend name, not the gptme-prefixed resolved_model.
    # "gptme/anthropic/claude-sonnet-4-6" would cause lookup_model to return None in practice.
    assert lookup_keys == ["anthropic/claude-sonnet-4-6"], (
        f"lookup_model was called with {lookup_keys!r}; expected canonical backend model"
    )


@pytest.mark.parametrize("source_kind", ["api_request", "acp_runtime"])
def test_runtime_selection_of_a_model_without_its_provider(source_kind):
    """A chat saves `-m NAME` as typed; recording it must not end the turn."""
    from gptme.model_attestation import record_runtime_selection

    bare = record_runtime_selection("claude-sonnet-5-5", source_kind)
    full = record_runtime_selection("anthropic/claude-sonnet-5-5", source_kind)
    assert bare.selection and full.selection
    assert bare.selection.resolved_model == full.selection.resolved_model
    assert bare.selection.backend_provider == "anthropic"
    # The record keeps what was typed, and says what it became.
    assert bare.selection.requested_model == "claude-sonnet-5-5"
    assert bare.selection.source.value == "claude-sonnet-5-5"
    assert bare.selection.resolution_notes == [
        "resolved 'claude-sonnet-5-5' to 'anthropic/claude-sonnet-5-5'"
    ]
    assert full.selection.resolution_notes == []
