"""Regression tests for MCP registry packages with null transport fields."""

from gptme.mcp.connectors import plan_from_registry
from gptme.mcp.registry import MCPServerInfo, select_package


def test_select_package_handles_null_transport():
    """select_package should not crash when a package has transport: None."""
    null_transport_pkg = {
        "registryType": "oci",
        "identifier": "ghcr.io/example/server:1.0.0",
        "transport": None,
    }
    stdio_npm_pkg = {
        "registryType": "npm",
        "identifier": "@example/server",
        "version": "1.0.0",
        "transport": {"type": "stdio"},
    }

    assert select_package([null_transport_pkg, stdio_npm_pkg]) is stdio_npm_pkg
    assert select_package([null_transport_pkg]) is null_transport_pkg


def test_why_not_runnable_handles_null_transport():
    """MCPServerInfo.why_not_runnable should not crash when transport is None."""
    info = MCPServerInfo(
        name="example/server",
        description="Example server",
        raw={
            "packages": [
                {
                    "registryType": "oci",
                    "identifier": "ghcr.io/example/server:1.0.0",
                    "transport": None,
                }
            ]
        },
    )

    reason = info.why_not_runnable()
    assert "no npm/pypi package" in reason


def test_plan_from_registry_handles_null_transport():
    """plan_from_registry should default to stdio when package transport is None."""
    pkg = {
        "registryType": "npm",
        "identifier": "@example/server",
        "version": "1.0.0",
        "transport": None,
    }
    info = MCPServerInfo(
        name="example/server",
        description="Example server",
        command="npx",
        args=["-y", "@example/server@1.0.0"],
        raw={"packages": [pkg]},
    )

    plan = plan_from_registry(info, "example", ask=lambda _prompt: "")
    assert plan.name == "example"
    assert plan.command == "npx"
    assert "@example/server@1.0.0" in plan.args
