"""Agent-specific names share the verification parser, proof and rewrite."""

from __future__ import annotations

import re
import subprocess
import textwrap
from pathlib import Path

import pytest

from gptme.guards import verify_pipe as guard


def policy() -> guard.Policy:
    return guard.Policy(
        publication=lambda stage: stage[0].value == "publish-result",
        claim=lambda stage: stage[0].value == "claim-work",
        relevant=lambda command: "publish-result" in command or "claim-work" in command,
    )


@pytest.mark.parametrize(
    "command",
    [
        "pytest | tail; publish-result",
        "claim-work | tail; echo RAN",
        "claim-work | tail && echo RAN",
        "set -o pipefail; claim-work | tail; echo RAN",
        "claim-work | tail && true; echo RAN",
        "claim-work | tail && echo RAN || true",
        "pytest | publish-result",
    ],
)
def test_policy_protects_publications_and_claims(command: str) -> None:
    assert guard.evaluate(command, policy=policy()) == guard.MASKED_REASON


@pytest.mark.parametrize(
    "command",
    [
        "claim-work | tail",
        "claim-work; echo RAN",
        "echo claim-work | tail; echo RAN",
        "set -o pipefail; claim-work | tail && echo RAN",
        "set -o pipefail; claim-work | tail && true && echo RAN",
        "echo publish-result | tail; echo RAN",
        "echo x | claim-work && echo RAN",
        "cat <<'EOF'\nclaim-work | tail; echo RAN\nEOF",
    ],
)
def test_policy_preserves_supported_safe_commands(command: str) -> None:
    assert guard.evaluate(command, policy=policy()) is None


@pytest.mark.parametrize("command", ["pytest | tail; git push", "pytest | git push"])
def test_policy_cannot_weaken_builtin_publications(command: str) -> None:
    assert guard.evaluate(command, policy=policy()) == guard.MASKED_REASON


def test_without_policy_custom_names_are_outside_scope() -> None:
    assert guard.evaluate("claim-work | tail; echo RAN") is None
    assert guard.evaluate("pytest | tail; publish-result") is None


def test_text_screen_cannot_suppress_a_parsed_policy_match() -> None:
    p = policy()
    p = guard.Policy(
        publication=p.publication, claim=p.claim, relevant=lambda text: False
    )
    assert (
        guard.evaluate("claim-work | tail; echo RAN", policy=p) == guard.MASKED_REASON
    )


@pytest.mark.parametrize(
    "command",
    [
        "if claim-work | tail; then echo RAN; fi",
        "(claim-work | tail); echo RAN",
        "bash -c 'claim-work | tail; echo RAN'",
    ],
)
def test_policy_declares_unread_syntax_relevant(command: str) -> None:
    assert guard.evaluate(command, policy=policy()) == guard.UNSUPPORTED_REASON
    assert guard.rewrite(command, policy=policy()) is None


@pytest.mark.parametrize("separator", ["; ", " && ", "\n"])
@pytest.mark.parametrize("status", [0, 7])
def test_shared_rewrite_runs_policy_gate_and_stops_on_failure(
    separator: str, status: int
) -> None:
    command = f"claim-work | tail{separator}echo RAN; false | true; echo rc=$?"
    rewritten = guard.rewrite(command, policy=policy())
    assert rewritten is not None
    proc = subprocess.run(
        ["bash", "-c", f"claim-work() {{ echo CLAIM; return {status}; }}; {rewritten}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ("RAN" in proc.stdout) is (status == 0)
    assert proc.returncode == status
    if status == 0:
        assert "rc=0" in proc.stdout


def test_policy_never_rewrites_publication_concurrent_with_check() -> None:
    assert guard.rewrite("pytest | publish-result", policy=policy()) is None


@pytest.mark.timeout(3)
def test_policy_analysis_stays_linear() -> None:
    # A claim in each pipeline must not re-scan all later pipelines.
    command = "claim-work | tail; " * 2000 + "echo done"
    assert guard.evaluate(command, policy=policy()) == guard.MASKED_REASON


@pytest.mark.parametrize(
    "command",
    [
        "claim-work | tail; echo RAN",
        "FOO=1 claim-work | tail; echo RAN",
        "env claim-work | tail; echo RAN",
        "timeout 60 claim-work | tail; echo RAN",
        "./bin/claim-work | tail; echo RAN",
        "pytest | tail; timeout 60 ./bin/publish-result",
    ],
)
def test_documented_policy_sees_wrapped_commands(command: str) -> None:
    docs = Path(__file__).parent.parent / "docs" / "guards.rst"
    section = docs.read_text(encoding="utf-8").split("Verification policy plugins", 1)[
        1
    ]
    example = section.split(".. code-block:: python\n", 1)[1]
    code = re.match(r"(?:   .*\n|\n)+", example)
    assert code is not None
    namespace: dict = {}
    exec(textwrap.dedent(code[0]), namespace)

    decision = namespace["verification_policy"](command, None, {})
    assert decision is not None
    assert decision.reason == guard.MASKED_REASON
