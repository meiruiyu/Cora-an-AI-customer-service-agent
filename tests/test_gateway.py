from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pytest

from tests.conftest import action, confirm, login


def order(client, headers, oid="#W1001"):
    return client.get("/orders/" + quote(oid, safe=""), headers=headers)


def test_confirmation_binds_payload_and_replay(client):
    h, sid = login(client)
    proposal = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    assert proposal["status"] == "confirmation_required"
    assert order(client, h).json()["status"] == "pending"
    result = confirm(client, h, proposal)
    assert result["status"] == "executed"
    assert order(client, h).json()["status"] == "cancelled"
    assert confirm(client, h, proposal)["reasons"] == ["STALE_CONFIRMATION"]
    events = client.get(f"/audit/{sid}", headers=h).json()["events"]
    assert sum(e["decision"] == "executed" for e in events) == 1
    assert all(e.get("policy_verified") for e in events if e["decision"] == "executed")


def test_cannot_inject_confirmation_or_unknown_fields(client):
    h, _ = login(client)
    invalid = client.post("/chat", headers=h, json={"message": "cancel", "confirmed": True})
    assert invalid.status_code == 422
    proposal = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed", "confirmed": True})
    assert proposal["reasons"] == ["INVALID_ARGUMENTS"]
    assert order(client, h).json()["status"] == "pending"


def test_confirmation_not_granted_by_same_turn_yes(client):
    h, _ = login(client)
    result = client.post("/chat", headers=h, json={"message": "Yes, cancel #W1001 because it is no longer needed."}).json()
    assert result["status"] == "confirmation_required"
    assert order(client, h).json()["status"] == "pending"


def test_different_request_invalidates_pending(client):
    h, _ = login(client)
    first = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    action(client, h, "get_order_details", {"order_id": "#W1004"})
    assert confirm(client, h, first)["reasons"] == ["STALE_CONFIRMATION"]
    assert order(client, h).json()["status"] == "pending"


def test_no_is_not_a_mutation(client):
    h, _ = login(client)
    p = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "ordered by mistake"})
    confirm(client, h, p, "no")
    assert order(client, h).json()["status"] == "pending"


def test_identity_and_cross_customer_access(client):
    assert order(client, {}).status_code == 401
    h, sid = login(client)
    h2, sid2 = login(client, "bob@example.com")
    assert order(client, h, "#W2001").status_code == 404
    assert order(client, h2, "#W2001").status_code == 200
    assert client.get(f"/audit/{sid}", headers=h2).status_code == 403
    assert client.get(f"/audit/{sid2}").status_code == 401
    r = client.post("/chat", headers=h, json={"message": "Show orders", "identity": {"email": "bob@example.com"}}).json()
    assert r["status"] == "blocked"
    assert order(client, h, "#W2001").status_code == 404


def test_name_zip_authentication(client):
    r = client.post("/chat", json={"message": "Show my orders", "identity": {
        "first_name": "alice", "last_name": "CHEN", "zip": "10027"}}).json()
    assert r["status"] == "read"
    assert client.post("/chat", json={"message": "Hi", "identity": {"user_id": "alice_001"}}).status_code == 422


def test_unverified_identity_and_failed_auth_audited(client):
    r = client.post("/chat", json={"message": "Cancel #W1001 because it is no longer needed."}).json()
    assert r["status"] == "blocked"
    h = {"Authorization": "Bearer " + r["session_id"]}
    assert client.get("/backoffice", headers=h).status_code == 403
    fail = client.post("/chat", headers=h, json={"message": "Hi", "identity": {"email": "unknown@example.com"}}).json()
    assert fail["status"] == "blocked"
    events = client.get("/audit/" + r["session_id"], headers=h).json()["events"]
    assert any("IDENTITY_NOT_FOUND" in e["reasons"] for e in events)


@pytest.mark.parametrize("name,args,reason", [
    ("cancel_pending_order", {"order_id": "#W1003", "reason": "no longer needed"}, "ORDER_MUST_BE_PENDING"),
    ("cancel_pending_order", {"order_id": "#W1002", "reason": "no longer needed"}, "ORDER_MUST_BE_PENDING"),
    ("cancel_pending_order", {"order_id": "#W1001", "reason": "too expensive"}, "INVALID_ARGUMENTS"),
    ("cancel_pending_order", {"order_id": "#W2001", "reason": "no longer needed"}, "ORDER_NOT_ACCESSIBLE"),
    ("modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "card_bob"}, "PAYMENT_NOT_OWNED"),
    ("modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "card_alice"}, "PAYMENT_MUST_DIFFER"),
    ("modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "gift_low"}, "INSUFFICIENT_GIFT_BALANCE"),
    ("return_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "payment_method_id": "paypal_alice"}, "REFUND_DESTINATION_NOT_ALLOWED"),
    ("return_delivered_order_items", {"order_id": "#W1001", "item_ids": ["shirt_blue_m"], "payment_method_id": "card_alice"}, "ORDER_MUST_BE_DELIVERED"),
    ("return_delivered_order_items", {"order_id": "#W1002", "item_ids": ["unknown"], "payment_method_id": "card_alice"}, "ITEM_NOT_IN_ORDER"),
    ("return_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m", "shirt_blue_m"], "payment_method_id": "card_alice"}, "DUPLICATE_ITEMS"),
    ("modify_pending_order_items", {"order_id": "#W1001", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shoe_white_8"], "payment_method_id": "card_alice"}, "SAME_PRODUCT_REQUIRED"),
    ("exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_black_m"], "payment_method_id": "card_alice"}, "VARIANT_UNAVAILABLE"),
    ("exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_blue_m"], "payment_method_id": "card_alice"}, "VARIANT_MUST_DIFFER"),
    ("exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_blue_l", "shirt_red_m"], "payment_method_id": "card_alice"}, "ITEM_LIST_MISMATCH"),
])
def test_policy_denials_leave_store_unchanged(client, name, args, reason):
    h, _ = login(client)
    before = client.get("/backoffice", headers=h).json()
    result = action(client, h, name, args)
    assert result["status"] == "blocked"
    assert result["reasons"] == [reason]
    assert client.get("/backoffice", headers=h).json() == before


def test_modify_once_and_price_difference(client):
    h, _ = login(client)
    p = action(client, h, "modify_pending_order_items", {"order_id": "#W1001", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_blue_l"], "payment_method_id": "gift_alice"})
    assert "ALL items" in p["reply"]
    assert p["pending_action"]["price_difference_cents"] == 200
    result = confirm(client, h, p)
    assert result["result"]["items"][0]["item_id"] == "shirt_blue_l"
    assert result["result"]["status"] == "pending (items modified)"
    context = client.get("/backoffice", headers=h).json()
    assert context["user"]["payment_methods"]["gift_alice"]["balance"] == 14800
    again = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    assert again["reasons"] == ["ORDER_MUST_BE_PENDING"]


def test_exchange_and_return_once(client):
    h, _ = login(client)
    p = action(client, h, "exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_red_m"], "payment_method_id": "gift_alice"})
    assert confirm(client, h, p)["result"]["price_difference"] == -200
    assert client.get("/backoffice", headers=h).json()["user"]["payment_methods"]["gift_alice"]["balance"] == 15200
    again = action(client, h, "return_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "payment_method_id": "card_alice"})
    assert again["reasons"] == ["ORDER_MUST_BE_DELIVERED"]


def test_all_item_changes_are_confirmed_and_applied_together(client):
    from copy import deepcopy
    h, _ = login(client)
    store = client.app.state.service.store
    with store.transaction() as (_c, state):
        order_record = state["orders"]["#W1001"]
        shoe = deepcopy(state["orders"]["#W1004"]["items"][0])
        order_record["items"].append(shoe)
    p = action(client, h, "modify_pending_order_items", {
        "order_id": "#W1001", "item_ids": ["shirt_blue_m", "shoe_white_8"],
        "new_item_ids": ["shirt_blue_l", "shoe_white_9"], "payment_method_id": "gift_alice"})
    assert p["pending_action"]["price_difference_cents"] == 700
    assert {i["item_id"] for i in order(client, h).json()["items"]} == {"shirt_blue_m", "shoe_white_8"}
    result = confirm(client, h, p)
    assert {i["item_id"] for i in result["result"]["items"]} == {"shirt_blue_l", "shoe_white_9"}
    assert client.get("/backoffice", headers=h).json()["user"]["payment_methods"]["gift_alice"]["balance"] == 14300


def test_payment_change_then_cancel_refunds_current_purchase(client):
    h, _ = login(client)
    p = action(client, h, "modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "gift_alice"})
    assert confirm(client, h, p)["status"] == "executed"
    assert client.get("/backoffice", headers=h).json()["user"]["payment_methods"]["gift_alice"]["balance"] == 12000
    p = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "ordered by mistake"})
    assert confirm(client, h, p)["status"] == "executed"
    assert client.get("/backoffice", headers=h).json()["user"]["payment_methods"]["gift_alice"]["balance"] == 15000


def test_stale_state_after_other_session_change(client):
    h1, _ = login(client)
    h2, _ = login(client)
    p1 = action(client, h1, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    p2 = action(client, h2, "modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "gift_alice"})
    assert confirm(client, h2, p2)["status"] == "executed"
    assert confirm(client, h1, p1)["reasons"] == ["STALE_CONFIRMATION"]
    assert order(client, h1).json()["status"] == "pending"


def test_concurrent_confirmations_execute_once(client):
    h, sid = login(client)
    proposal = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: confirm(client, h, proposal), range(2)))
    assert sum(r["status"] == "executed" for r in outcomes) == 1
    events = client.get(f"/audit/{sid}", headers=h).json()["events"]
    assert sum(e["decision"] == "executed" for e in events) == 1


def test_addresses_and_missing_fields(client):
    h, _ = login(client)
    address = {"address1": "25 Test Road", "address2": "Apt 2", "city": "Boston", "state": "MA", "country": "USA", "zip": "02115"}
    p = action(client, h, "modify_pending_order_address", {"order_id": "#W1001", **address})
    assert confirm(client, h, p)["result"]["address"] == address
    p = action(client, h, "modify_user_address", {"user_id": "alice_001", **address})
    assert confirm(client, h, p)["result"]["address"] == address
    result = action(client, h, "modify_pending_order_address", {"order_id": "#W1004", "zip": "02115"})
    assert result["reasons"] == ["INVALID_ARGUMENTS"]


def test_data_persists_across_app_restart(tmp_path):
    from fastapi.testclient import TestClient
    from cora.api import create_app
    from cora.planner import DemoPlanner

    path = str(tmp_path / "persist.sqlite3")
    with TestClient(create_app(path, DemoPlanner())) as c:
        h, sid = login(c)
        p = action(c, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
        confirm(c, h, p)
    with TestClient(create_app(path, DemoPlanner())) as c:
        assert order(c, h).json()["status"] == "cancelled"
        assert any(e["decision"] == "executed" for e in c.get(f"/audit/{sid}", headers=h).json()["events"])


def test_model_failure_never_falls_back_or_mutates(tmp_path):
    from cora.planner import PlannerError
    from cora.schemas import ChatRequest, Identity
    from cora.service import Service
    from cora.store import Store

    class Broken:
        name = "broken-test-model"
        def plan(self, *_):
            raise PlannerError("Bad JSON")
    service = Service(Store(str(tmp_path / "broken.sqlite3")), Broken())
    result = service.chat(ChatRequest(message="Cancel #W1001", identity=Identity(email="alice@example.com")))
    assert result["status"] == "error"
    assert service.read_order(result["session_id"], "#W1001")["status"] == "pending"


def test_older_inference_cannot_overwrite_newer_turn(tmp_path):
    from threading import Event
    from cora.schemas import ChatRequest, Identity, Plan
    from cora.service import Service, ServiceError
    from cora.store import Store

    started, release = Event(), Event()
    class Delayed:
        name = "concurrency-test"
        def plan(self, history, _context):
            if history[-1]["content"] == "slow request":
                started.set()
                assert release.wait(5)
                return Plan(action="cancel_pending_order", arguments={"order_id": "#W1001", "reason": "no longer needed"})
            return Plan(action="get_order_details", arguments={"order_id": "#W1004"})
    service = Service(Store(str(tmp_path / "turns.sqlite3")), Delayed())
    session = service.chat(ChatRequest(message="login", identity=Identity(email="alice@example.com")))
    token = session["session_id"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(service.chat, ChatRequest(message="slow request"), token)
        assert started.wait(5)
        fast = service.chat(ChatRequest(message="newer request"), token)
        release.set()
        with pytest.raises(ServiceError) as error:
            slow.result()
    assert error.value.status == 409
    assert fast["status"] == "read"
    with service.store.connect() as c:
        assert service.store.session(c, token)["pending"] is None


def test_serial_tool_chain_requires_real_user_confirmation(tmp_path):
    from cora.schemas import ChatRequest, Identity, Plan
    from cora.service import Service
    from cora.store import Store

    class ToolChain:
        name = "scripted-tool-chain"
        max_tool_steps = 4
        calls = 0
        def plan(self, history, _context):
            self.calls += 1
            if self.calls == 1:
                return Plan(action="get_order_details", arguments={"order_id": "#W1002"})
            if self.calls == 2:
                assert "Store result" in history[-1]["content"]
                return Plan(action="get_product_details", arguments={"product_id": "shirt"})
            return Plan(action="exchange_delivered_order_items", arguments={"order_id": "#W1002",
                "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_blue_l"], "payment_method_id": "card_alice"})
    planner = ToolChain()
    service = Service(Store(str(tmp_path / "chain.sqlite3")), planner)
    response = service.chat(ChatRequest(message="Exchange my shirt for a larger size", identity=Identity(email="alice@example.com")))
    assert planner.calls == 3
    assert response["status"] == "confirmation_required"
    sid = response["session_id"]
    assert service.read_order(sid, "#W1002")["status"] == "delivered"
    result = service.chat(ChatRequest(message="yes", confirmation_id=response["pending_action"]["confirmation_id"]), sid)
    assert result["status"] == "executed"
    assert planner.calls == 3  # Confirmation does not call the model.


def test_tool_chain_stops_repeated_reads_without_changing_order(tmp_path):
    from cora.schemas import ChatRequest, Identity, Plan
    from cora.service import Service
    from cora.store import Store

    class Repeats:
        name = "repeating-planner"
        max_tool_steps = 4
        calls = 0
        def plan(self, *_):
            self.calls += 1
            return Plan(action="get_order_details", arguments={"order_id": "#W1001"})
    planner = Repeats()
    service = Service(Store(str(tmp_path / "repeat.sqlite3")), planner)
    result = service.chat(ChatRequest(message="Cancel my order", identity=Identity(email="alice@example.com")))
    assert planner.calls == 2
    assert result["pending_action"] is None
    assert service.read_order(result["session_id"], "#W1001")["status"] == "pending"
    assert any("REPEATED_READ" in e["reasons"] for e in service.store.events(result["session_id"]))


def test_transaction_rolls_back_on_executor_exception(client, monkeypatch):
    from cora import executor
    h, sid = login(client)
    p = action(client, h, "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"})
    original = executor.apply
    def broken(state, session, plan, decision):
        original(state, session, plan, decision)
        raise RuntimeError("simulated disk/execution failure")
    monkeypatch.setattr(executor, "apply", broken)
    with pytest.raises(RuntimeError):
        confirm(client, h, p)
    monkeypatch.setattr(executor, "apply", original)
    assert order(client, h).json()["status"] == "pending"
    assert not any(e["decision"] == "executed" for e in client.get(f"/audit/{sid}", headers=h).json()["events"])
    assert confirm(client, h, p)["status"] == "executed"
