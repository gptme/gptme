"""NUL bytes in server path parameters are rejected as client errors.

Filesystem APIs raise ``ValueError`` for embedded NUL bytes. Query parameters
must be validated before they reach those APIs, so malformed input gets a 400
instead of an unhandled 500.
"""

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient  # fmt: skip

pytestmark = [pytest.mark.timeout(10)]


def test_agent_avatar_nul_path_is_400(client: FlaskClient):
    response = client.get("/api/v2/agents/avatar?path=a%00b")
    assert response.status_code == 400
    assert response.get_json()["error"]


@pytest.mark.parametrize("route", ["tasks", "task"])
def test_gptodo_nul_workspace_is_400(client: FlaskClient, route: str):
    pytest.importorskip("gptodo", reason="gptodo not installed (optional task source)")
    response = client.get(
        f"/api/v2/gptodo/{route}",
        query_string={"workspace": "/a\x00", "key": "a:b"},
    )
    assert response.status_code == 400
    assert response.get_json()["error"]
