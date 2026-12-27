#!/usr/bin/env python3
"""Check the models gptme picks by itself against models.dev.

A default that its provider retires breaks gptme for everybody who never chose
a model, and nothing in our own code changes when it happens. models.dev lists
the models of each provider and marks the ones announced for retirement.

Usage:
    python3 scripts/check_default_models.py

Exit codes:
    0  Every default is listed and not deprecated
    1  A default is deprecated or no longer listed
    2  models.dev could not be read, nothing was checked
"""

from __future__ import annotations

import ast
import json
import sys
import urllib.request
from pathlib import Path

GPTME_SRC = Path(__file__).resolve().parent.parent / "gptme"
CATALOG_URL = "https://models.dev/api.json"

# Read from the source, so that the check runs without installing gptme.
DEFAULTS = [
    ("llm/__init__.py", "PROVIDER_DEFAULT_MODELS"),
    ("llm/models/recommended.py", "RECOMMENDED_MODELS"),
    ("llm/models/recommended.py", "SUMMARY_MODELS"),
]

# Providers that have another name on models.dev.
CATALOG_NAMES = {
    "gemini": "google",
    "moonshot": "moonshotai",
    "openai-subscription": "openai",
    "grok-subscription": "xai",
}


def read_defaults(gptme_src: Path, file: str, name: str) -> dict[str, str]:
    """Return a dict of provider to model that is written out in a source file."""
    for node in ast.parse((gptme_src / file).read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
            and node.value is not None
        ):
            return ast.literal_eval(node.value)
    raise LookupError(f"{name} not found in {file}")


def find_problems(gptme_src: Path, catalog: dict) -> list[str]:
    """Return one line for each default that is deprecated or not listed."""
    problems = []
    for file, name in DEFAULTS:
        for key, value in read_defaults(gptme_src, file, name).items():
            provider, model = key, value.removeprefix(f"{key}/")
            if provider == "gptme":  # passes through to the provider in the name
                provider, model = model.split("/", 1)
            model = model.split("@", 1)[0]
            where = f'{name}["{key}"] = "{value}" ({file})'
            listed = catalog.get(CATALOG_NAMES.get(provider, provider), {}).get(
                "models", {}
            )
            if provider == "requesty":  # listed there without the vendor
                model = model.split("/", 1)[-1]
            if model not in listed:
                problems.append(f"not listed: {where}")
            elif listed[model].get("status") == "deprecated":
                problems.append(f"deprecated: {where}")
    return problems


def main() -> int:
    request = urllib.request.Request(
        CATALOG_URL, headers={"User-Agent": "gptme-check-default-models/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            catalog = json.load(response)
    except (OSError, ValueError) as exc:
        print(f"Error: could not read {CATALOG_URL}: {exc}", file=sys.stderr)
        return 2

    problems = find_problems(GPTME_SRC, catalog)
    for problem in problems:
        print(problem)
    if problems:
        print("\nLook at the provider's own page before replacing one.")
        return 1
    print("Every default model is listed and not deprecated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
