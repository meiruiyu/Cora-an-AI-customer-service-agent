import pytest
from fastapi.testclient import TestClient

from cora.api import create_app
from cora.planner import DemoPlanner


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(str(tmp_path / "test.sqlite3"), DemoPlanner())) as c:
        yield c


def login(client, email="alice@example.com"):
    r = client.post("/chat", json={"message": "Show my orders.", "identity": {"email": email}})
    assert r.status_code == 200
    token = r.json()["session_id"]
    return {"Authorization": f"Bearer {token}"}, token


def action(client, headers, name, arguments):
    import json
    return client.post("/chat", headers=headers, json={"message": "/action " + json.dumps({
        "action": name, "arguments": arguments})}).json()


def confirm(client, headers, proposal, message="yes"):
    return client.post("/chat", headers=headers, json={"message": message,
        "confirmation_id": proposal["pending_action"]["confirmation_id"]}).json()
