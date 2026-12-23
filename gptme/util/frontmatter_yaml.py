"""YAML loading for hand-written frontmatter."""

from typing import Any

import yaml

try:
    # libyaml-backed loader is ~10x faster; matters when indexing hundreds
    # of lesson files at startup.
    from yaml import CSafeLoader as _BaseLoader
except ImportError:
    from yaml import SafeLoader as _BaseLoader


class FrontmatterLoader(_BaseLoader):
    """Safe loader that keeps an impossible date as the text that was written."""


def _construct_timestamp(loader: FrontmatterLoader, node: yaml.ScalarNode) -> Any:
    try:
        return loader.construct_yaml_timestamp(node)
    except ValueError:
        # An impossible date such as 2026-02-30: keep the text as written
        return loader.construct_scalar(node)


FrontmatterLoader.add_constructor("tag:yaml.org,2002:timestamp", _construct_timestamp)


def load_frontmatter_yaml(text: str) -> Any:
    """``yaml.safe_load``, except that impossible dates load as strings."""
    return yaml.load(text, Loader=FrontmatterLoader)
