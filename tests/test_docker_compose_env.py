"""The self-host settings file must only offer settings that Compose uses."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_env_example_settings_reach_compose():
    offered = re.findall(
        r"^#?([A-Z][A-Z0-9_]+)=", (ROOT / ".env.example").read_text(), re.MULTILINE
    )
    compose = (ROOT / "docker-compose.yml").read_text()
    server = compose.split("  gptme-server:\n", 1)[1].split("\n  computer-use:\n", 1)[0]
    used = set(re.findall(r"\$\{([A-Z0-9_]+)", server))
    used |= set(re.findall(r"^      ([A-Z0-9_]+):$", server, re.MULTILINE))

    assert "REQUESTY_API_KEY" in offered
    assert [name for name in offered if name not in used] == []
