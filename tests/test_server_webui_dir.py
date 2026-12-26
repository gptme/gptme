"""Tests for serving a custom web UI directory from gptme-server.

Coverage for gptme/gptme#2612 Part 1: a self-hoster can point gptme-server at the
modern React webui build via ``--webui-dir`` / ``GPTME_WEBUI_DIR`` instead of
the bundled legacy static UI.

Coverage for gptme/gptme#2612 Part 2: when the package ships a bundled
``gptme/server/webui-dist/`` (populated by ``make bundle-webui`` or the release
CI), the server auto-detects and prefers it over the legacy static bundle.
"""

import pytest

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)
pytest.importorskip(
    "flask_cors", reason="flask-cors not installed, install server extras (-E server)"
)


def test_no_webui_serves_instructions_not_a_stand_in_ui(tmp_path, monkeypatch):
    """Without a bundled UI the server explains how to get one, and the API still works."""
    import gptme.server.app as app_mod
    from gptme.server.app import create_app

    monkeypatch.delenv("GPTME_WEBUI_DIR", raising=False)
    # Ensure no bundled webui-dist interferes (e.g. after `make bundle-webui`)
    monkeypatch.setattr(app_mod, "_bundled_webui_path", tmp_path / "webui-dist")
    app = create_app()
    assert app.static_folder is None

    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 503
        assert b"not bundled" in resp.data
        assert b"make bundle-webui" in resp.data
        assert b"gptme.org/docs/webui.html" in resp.data

        # the API is unaffected by a missing web UI
        assert client.get("/api/v2/server/health").status_code == 200


def test_webui_dir_arg_overrides_static_folder(tmp_path):
    from gptme.server.app import create_app

    (tmp_path / "index.html").write_text("<html>modern</html>")
    app = create_app(webui_dir=tmp_path)

    assert app.static_folder == str(tmp_path)
    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"modern" in resp.data


def test_webui_dir_env_var_overrides_static_folder(tmp_path, monkeypatch):
    from gptme.server.app import create_app

    (tmp_path / "index.html").write_text("<html>env-modern</html>")
    monkeypatch.setenv("GPTME_WEBUI_DIR", str(tmp_path))
    app = create_app()

    assert app.static_folder == str(tmp_path)


def test_webui_dir_arg_takes_precedence_over_env(tmp_path, monkeypatch):
    from gptme.server.app import create_app

    arg_dir = tmp_path / "arg"
    env_dir = tmp_path / "env"
    arg_dir.mkdir()
    env_dir.mkdir()
    monkeypatch.setenv("GPTME_WEBUI_DIR", str(env_dir))
    app = create_app(webui_dir=arg_dir)

    assert app.static_folder == str(arg_dir)


def test_missing_webui_dir_raises(tmp_path):
    from gptme.server.app import create_app

    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        create_app(webui_dir=missing)


def test_computer_route_falls_back_to_index_for_custom_webui(tmp_path):
    """Custom webui builds (React/Vite) don't ship computer.html; /computer must
    serve index.html so client-side routing handles it instead of 404-ing."""
    from gptme.server.app import create_app

    (tmp_path / "index.html").write_text("<html>spa</html>")
    # Intentionally no computer.html in tmp_path
    app = create_app(webui_dir=tmp_path)

    with app.test_client() as client:
        resp = client.get("/computer")
        assert resp.status_code == 200
        assert b"spa" in resp.data


def test_spa_catch_all_serves_index_for_unknown_paths(tmp_path):
    """Unknown deep-link paths (e.g. /settings, /conversations/xyz) should
    return index.html when a custom webui dir is configured."""
    from gptme.server.app import create_app

    (tmp_path / "index.html").write_text("<html>spa</html>")
    app = create_app(webui_dir=tmp_path)

    with app.test_client() as client:
        resp = client.get("/settings")
        assert resp.status_code == 200
        assert b"spa" in resp.data

        resp = client.get("/conversations/some-id")
        assert resp.status_code == 200
        assert b"spa" in resp.data


def test_spa_catch_all_serves_actual_asset_files(tmp_path):
    """Existing static assets (JS/CSS/images) must be served as-is, not
    replaced with index.html, when the custom webui dir is active."""
    from gptme.server.app import create_app

    (tmp_path / "index.html").write_text("<html>spa</html>")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "main.js").write_text("console.log('hi')")
    app = create_app(webui_dir=tmp_path)

    with app.test_client() as client:
        resp = client.get("/assets/main.js")
        assert resp.status_code == 200
        assert b"console.log" in resp.data


# ── Part 2: bundled webui-dist ────────────────────────────────────────────────


def test_bundled_webui_dist_used_when_populated(tmp_path, monkeypatch):
    """When gptme/server/webui-dist/ is non-empty, the server auto-prefers it."""
    import gptme.server.app as app_mod
    from gptme.server.app import create_app

    monkeypatch.delenv("GPTME_WEBUI_DIR", raising=False)
    bundled = tmp_path / "webui-dist"
    bundled.mkdir()
    (bundled / "index.html").write_text("<html>bundled-modern</html>")

    monkeypatch.setattr(app_mod, "_bundled_webui_path", bundled)
    app = create_app()

    assert app.static_folder == str(bundled)
    with app.test_client() as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"bundled-modern" in resp.data


def test_bundled_webui_dist_empty_is_treated_as_missing(tmp_path, monkeypatch):
    """An empty (or missing) webui-dist dir counts as having no web UI."""
    import gptme.server.app as app_mod
    from gptme.server.app import create_app

    monkeypatch.delenv("GPTME_WEBUI_DIR", raising=False)
    empty = tmp_path / "webui-dist"
    empty.mkdir()  # exists but no files

    monkeypatch.setattr(app_mod, "_bundled_webui_path", empty)
    app = create_app()

    assert app.static_folder is None


def test_explicit_webui_dir_beats_bundled(tmp_path, monkeypatch):
    """An explicit --webui-dir arg takes priority over the bundled webui-dist."""
    import gptme.server.app as app_mod
    from gptme.server.app import create_app

    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "index.html").write_text("<html>bundled</html>")

    explicit = tmp_path / "explicit"
    explicit.mkdir()
    (explicit / "index.html").write_text("<html>explicit</html>")

    monkeypatch.setattr(app_mod, "_bundled_webui_path", bundled)
    app = create_app(webui_dir=explicit)

    assert app.static_folder == str(explicit)


def test_env_var_beats_bundled(tmp_path, monkeypatch):
    """GPTME_WEBUI_DIR env var takes priority over the bundled webui-dist."""
    import gptme.server.app as app_mod
    from gptme.server.app import create_app

    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "index.html").write_text("<html>bundled</html>")

    env_dir = tmp_path / "env"
    env_dir.mkdir()
    (env_dir / "index.html").write_text("<html>env</html>")

    monkeypatch.setattr(app_mod, "_bundled_webui_path", bundled)
    monkeypatch.setenv("GPTME_WEBUI_DIR", str(env_dir))
    app = create_app()

    assert app.static_folder == str(env_dir)


def test_spa_fallback_does_not_reveal_files_outside_webui_dir(tmp_path):
    """Encoded ``..`` segments must not turn the status code into a file oracle."""
    from gptme.server.app import create_app

    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<html>spa</html>")
    (ui / "app.js").write_text("console.log(1)")
    (tmp_path / "outside.txt").write_text("secret")

    app = create_app(webui_dir=ui)
    with app.test_client() as client:
        existing = client.get("/..%2foutside.txt")
        missing = client.get("/..%2fnope.txt")
        assert (existing.status_code, existing.data) == (
            missing.status_code,
            missing.data,
        )
        assert existing.status_code == 200
        assert b"secret" not in existing.data
        # Real assets and deep links keep working.
        assert client.get("/app.js").data == b"console.log(1)"
        assert client.get("/settings/deep").data == b"<html>spa</html>"
