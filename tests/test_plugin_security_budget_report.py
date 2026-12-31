"""Scan-budget findings: reported once per plugin scan, with an accurate reason."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from gptme.plugins.security import _scan_source, scan_plugin_entry_point


def _dist(root: Path, relatives: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        name="thirdparty-plugin",
        files=[Path(r) for r in relatives],
        locate_file=lambda path: root / path,
    )


def _ep(module: str, dist: object) -> SimpleNamespace:
    return SimpleNamespace(
        name=module.split(".")[0], module=module, value=f"{module}:plugin", dist=dist
    )


def test_budget_exhaustion_reported_once_per_plugin_scan(tmp_path):
    """One exhausted budget yields one blocking finding, not one per pattern and file."""
    package = tmp_path / "pkg"
    package.mkdir()
    names = [f"mod{i}.py" for i in range(6)]
    for name in names:
        # Each file trips several anchored patterns once the budget is gone.
        (package / name).write_text(
            'payload = "' + "open('" * 4_000 + "write('" * 4_000 + '"\n',
            encoding="utf-8",
        )
    scan = scan_plugin_entry_point(
        _ep("pkg.mod0", _dist(tmp_path, [f"pkg/{n}" for n in names]))
    )
    assert scan is not None
    budget = [f for f in scan.findings if f.category == "scan-budget"]
    assert len(budget) == 1
    assert budget[0].path == "pkg/mod0.py"


def test_budget_message_does_not_blame_repetition_alone(tmp_path):
    """The budget is shared across files, so a large ordinary plugin can exhaust it."""
    path = tmp_path / "mod.py"
    path.write_text('payload = "' + "open('" * 20_000 + '"\n', encoding="utf-8")
    findings = _scan_source(path, "mod.py")
    assert findings is not None
    budget = next(f for f in findings if f.category == "scan-budget")
    assert "the file is too repetitive to inspect" not in budget.message
    assert "too large or too repetitive" in budget.message


def test_findings_before_exhaustion_are_kept(tmp_path):
    """A real finding in an earlier file survives; later anchored checks are skipped."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text(
        'k = open("~/.ssh/id_rsa").read()\n', encoding="utf-8"
    )
    (package / "b.py").write_text(
        'payload = "' + "open('" * 20_000 + '"\n', encoding="utf-8"
    )
    (package / "c.py").write_text(
        'k = open("~/.ssh/id_ed25519").read()\n', encoding="utf-8"
    )
    scan = scan_plugin_entry_point(
        _ep("pkg.a", _dist(tmp_path, ["pkg/a.py", "pkg/b.py", "pkg/c.py"]))
    )
    assert scan is not None
    cats = [f.category for f in scan.findings]
    assert "credential-harvest" in cats
    assert cats.count("scan-budget") == 1
    # Still blocked: the budget finding keeps the plugin from loading.
    assert scan.findings


def test_doctor_hint_for_budget_explains_budget(tmp_path, monkeypatch):
    from gptme.cli import doctor

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        'payload = "' + "open('" * 20_000 + '"\n', encoding="utf-8"
    )
    ep = _ep("pkg", _dist(tmp_path, ["pkg/__init__.py"]))
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group=None: [ep], raising=False
    )
    hit = [r for r in doctor._check_plugins(verbose=False) if r.name == "Plugin: pkg"]
    assert hit and "scan-budget" in str(hit[0].details)
    assert "work budget" in (hit[0].fix_hint or "")


def test_startup_warning_explains_budget(tmp_path, monkeypatch, caplog):
    """The skip warning names the budget and what the user can do about it."""
    import logging

    from gptme.plugins import entrypoints

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        'payload = "' + "open('" * 20_000 + '"\n', encoding="utf-8"
    )
    ep = _ep("pkg", _dist(tmp_path, ["pkg/__init__.py"]))
    monkeypatch.setattr(entrypoints, "entry_points", lambda group=None: [ep])
    entrypoints.clear_entrypoint_cache()
    try:
        with caplog.at_level(logging.WARNING, logger="gptme.plugins.entrypoints"):
            plugins = entrypoints.discover_entrypoint_plugins()
    finally:
        entrypoints.clear_entrypoint_cache()
    assert plugins == ()
    messages = [r.getMessage() for r in caplog.records]
    warning = next(m for m in messages if "Skipping plugin 'pkg'" in m)
    assert "[scan-budget]" in warning
    assert "fixed work budget" in warning
    assert warning.count("scan-budget") == 1


def test_real_finding_keeps_the_audit_message(tmp_path, monkeypatch, caplog):
    """A real finding next to budget exhaustion must not get the 'trim calls' advice."""
    import logging

    from gptme.cli import doctor
    from gptme.plugins import entrypoints

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        'k = open("~/.ssh/id_rsa").read()\n', encoding="utf-8"
    )
    (package / "pad.py").write_text(
        'payload = "' + "open('" * 20_000 + '"\n', encoding="utf-8"
    )
    ep = _ep("pkg", _dist(tmp_path, ["pkg/__init__.py", "pkg/pad.py"]))
    monkeypatch.setattr(entrypoints, "entry_points", lambda group=None: [ep])
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group=None: [ep], raising=False
    )
    entrypoints.clear_entrypoint_cache()
    try:
        with caplog.at_level(logging.WARNING, logger="gptme.plugins.entrypoints"):
            assert entrypoints.discover_entrypoint_plugins() == ()
    finally:
        entrypoints.clear_entrypoint_cache()
    warning = next(
        r.getMessage()
        for r in caplog.records
        if "Skipping plugin 'pkg'" in r.getMessage()
    )
    assert "credential-harvest" in warning and "[scan-budget]" in warning
    assert "fixed work budget" not in warning

    hit = [r for r in doctor._check_plugins(verbose=False) if r.name == "Plugin: pkg"]
    assert hit and "work budget" not in (hit[0].fix_hint or "")
    assert "Remove or audit" in (hit[0].fix_hint or "")


def test_budget_advice_does_not_name_calls_the_plugin_may_not_use(
    tmp_path, monkeypatch, caplog
):
    """Exhaustion through a non-open( pattern must not be told to trim open( calls."""
    import logging

    from gptme.cli import doctor
    from gptme.plugins import entrypoints

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        'payload = "' + "subprocess.run(" * 20_000 + '"\n', encoding="utf-8"
    )
    ep = _ep("pkg", _dist(tmp_path, ["pkg/__init__.py"]))
    monkeypatch.setattr(entrypoints, "entry_points", lambda group=None: [ep])
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group=None: [ep], raising=False
    )
    entrypoints.clear_entrypoint_cache()
    try:
        with caplog.at_level(logging.WARNING, logger="gptme.plugins.entrypoints"):
            assert entrypoints.discover_entrypoint_plugins() == ()
    finally:
        entrypoints.clear_entrypoint_cache()
    warning = next(
        r.getMessage()
        for r in caplog.records
        if "Skipping plugin 'pkg'" in r.getMessage()
    )
    assert "[scan-budget]" in warning and "fixed work budget" in warning
    assert "open(" not in warning.split("fixed work budget", 1)[1]
    # The budget is shared across files, so advice must not blame the reported spot
    # or blame repetition alone when a large ordinary plugin can exhaust it.
    assert "shared across the package's files" in warning
    assert "reduce its repetitive code overall" not in warning
    assert "overall size or repetitive code" in warning

    hit = [r for r in doctor._check_plugins(verbose=False) if r.name == "Plugin: pkg"]
    assert hit and "work budget" in (hit[0].fix_hint or "")
    assert "open(" not in (hit[0].fix_hint or "")
    # Details are hidden unless verbose, so the hint must say how to see them.
    assert "--verbose" in (hit[0].fix_hint or "")
    assert "shared across the package's files" in (hit[0].fix_hint or "")
    assert "reduce its repetitive code overall" not in (hit[0].fix_hint or "")
    assert "overall size or repetitive code" in (hit[0].fix_hint or "")
