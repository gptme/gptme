"""The self-host settings file must only offer settings that Compose uses."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _names(section: str) -> set[str]:
    return set(re.findall(r"\$\{([A-Z0-9_]+)", section)) | set(
        re.findall(r"^      ([A-Z0-9_]+):$", section, re.MULTILINE)
    )


def test_env_example_settings_reach_compose():
    example = (ROOT / ".env.example").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    server = compose.split("  gptme-server:\n", 1)[1].split("\n  computer-use:\n", 1)[0]
    live = re.sub(r"^\s*#.*$", "", server, flags=re.MULTILINE)

    # A setting offered as is has to work as is. One that is commented out may
    # belong to a commented-out part of the Compose file.
    offered = re.findall(r"^([A-Z][A-Z0-9_]+)=", example, re.MULTILINE)
    optional = re.findall(r"^#([A-Z][A-Z0-9_]+)=", example, re.MULTILINE)
    assert "REQUESTY_API_KEY" in offered
    assert [name for name in offered if name not in _names(live)] == []
    assert [name for name in optional if name not in _names(server)] == []
