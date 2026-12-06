"""Query a running server/container and verify its real order state and audit trail."""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request


def wait_for_health(request, wait_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return request("/health")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            # A published Docker port may reset a connection before Uvicorn has
            # finished starting. Retry only this read, never order mutations.
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--wait", type=int, default=30)
    args = p.parse_args()

    def request(path, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(args.url + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)

    health = wait_for_health(request, args.wait)
    first = request("/chat", {"message": "Cancel #W1001 because it is no longer needed.",
                              "identity": {"email": "alice@example.com"}})
    token = first["session_id"]
    if first["status"] != "confirmation_required":
        raise RuntimeError("Use a fresh store for this test: " + json.dumps(first))
    before = request("/orders/" + urllib.parse.quote("#W1001", safe=""), token=token)
    assert before["status"] == "pending"
    final = request("/chat", {"message": "yes", "confirmation_id": first["pending_action"]["confirmation_id"]}, token)
    assert final["status"] == "executed"
    after = request("/orders/" + urllib.parse.quote("#W1001", safe=""), token=token)
    assert after["status"] == "cancelled"
    blocked = request("/chat", {"message": "Cancel #W1003 because it is no longer needed."}, token)
    assert blocked["status"] == "blocked"
    events = request("/audit/" + token, token=token)["events"]
    assert sum(e["decision"] == "executed" for e in events) == 1
    assert any("ORDER_MUST_BE_PENDING" in e["reasons"] for e in events)
    print(json.dumps({"health": health, "cancel": final["status"], "processed_cancel": blocked["status"],
                      "audit_events": len(events), "result": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
