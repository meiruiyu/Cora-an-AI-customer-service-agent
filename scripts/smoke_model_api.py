"""Verify a real local Qwen container can load weights and query its store."""
import argparse
import json
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8011")
    args = p.parse_args()
    payload = json.dumps({"identity": {"email": "alice@example.com"},
                          "message": "What is the status of #W1001? Use get_order_details."}).encode()
    req = urllib.request.Request(args.url + "/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    if result["status"] != "read" or not isinstance(result.get("result"), dict):
        raise RuntimeError("Model failed store lookup: " + json.dumps(result))
    assert result["result"]["order_id"] == "#W1001"
    assert result["result"]["status"] == "pending"
    with urllib.request.urlopen(args.url + "/health") as response:
        health = json.load(response)
    assert health["backend"].startswith("qwen") and health["model_loaded"]
    print(json.dumps({"result": "PASS", "backend": health["backend"], "model_loaded": True,
                      "order_id": result["result"]["order_id"], "order_status": "pending"}, indent=2))


if __name__ == "__main__":
    main()
