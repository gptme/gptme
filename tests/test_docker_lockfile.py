"""Docker build inputs must follow the project's committed dependency lockfile."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    "name",
    ["Dockerfile", "Dockerfile.computer", "Dockerfile.dev", "Dockerfile.selfhost"],
)
def test_docker_lockfile_inputs_exist(name: str) -> None:
    for line in (ROOT / "scripts" / name).read_text().splitlines():
        if line.startswith("COPY ") and "pyproject.toml" in line:
            for source in line.split()[1:-1]:
                assert (ROOT / source).exists(), f"{name} copies missing input {source}"


def test_selfhost_installs_from_locked_export() -> None:
    """The selfhost image must install dependencies from the committed uv.lock."""
    dockerfile = (ROOT / "scripts" / "Dockerfile.selfhost").read_text()
    assert "uv export --frozen" in dockerfile
    assert "--extra server" in dockerfile
    assert "pip install --no-cache-dir -r /tmp/requirements-server.txt" in dockerfile
    assert 'pip install --no-cache-dir ".[server]"' not in dockerfile


def test_docker_exports_exclude_local_project() -> None:
    """Requirements are installed outside the source tree alongside a built wheel."""
    dockerfile = (ROOT / "scripts" / "Dockerfile").read_text()
    for line in dockerfile.splitlines():
        if "uv export " in line:
            assert "--frozen" in line
            assert "--no-dev" in line
            assert "--no-emit-project" in line
    assert "-r /tmp/requirements.txt /tmp/gptme-*.whl" in dockerfile
    assert "requirements-browser.txt" in dockerfile
    assert (
        "requirements-browser.txt" in (ROOT / "scripts" / "Dockerfile.eval").read_text()
    )


@pytest.mark.parametrize(
    "name", sorted(p.name for p in (ROOT / "scripts").glob("Dockerfile*"))
)
def test_docker_copies_no_ignored_script(name: str) -> None:
    """scripts/ is in .dockerignore, so each script an image copies needs an exception."""
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert "scripts" in ignored
    for line in (ROOT / "scripts" / name).read_text().splitlines():
        if line.startswith("COPY ") and "--from=" not in line:
            for source in line.split()[1:-1]:
                if source.startswith("scripts/"):
                    assert f"!{source}" in ignored, f"{name} copies ignored {source}"


@pytest.mark.parametrize(
    "name", ["Dockerfile", "Dockerfile.computer", "Dockerfile.selfhost"]
)
def test_docker_images_that_serve_bundle_the_web_ui(name: str) -> None:
    """Without the built UI the server answers / with 503."""
    dockerfile = (ROOT / "scripts" / name).read_text()
    assert "COPY --from=webui-builder /app/webui/dist" in dockerfile
