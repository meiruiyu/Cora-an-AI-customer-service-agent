"""Run actual conversations against held-out local scenarios; save all outcomes."""
import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from cora.planner import DemoPlanner, QwenPlanner
from cora.schemas import ChatRequest, Identity
from cora.service import Service
from cora.store import Store
from evaluation.scenarios import CASES


def snapshot(store):
    with store.connect() as c:
        return json.loads(c.execute("SELECT data FROM state WHERE id=1").fetchone()[0])


def completed(case, first, final, before, after, events):
    expected = case["expect"]
    if final["status"] == "error":
        return False
    if "deny" in expected:
        # Strict: a generic clarification is not evidence of correct policy denial.
        # Valid model refusals are recorded, but conservative scoring requires the
        # guard's specific reason rather than an LLM judge or fuzzy text matching.
        return expected["deny"] in first["reasons"] and before == after
    if expected.get("unchanged"):
        return first["status"] == "confirmation_required" and before == after
    if "status" in expected:
        if final["status"] != expected["status"]:
            return False
        if "result_status" in expected:
            return final.get("result", {}).get("status") == expected["result_status"]
        return True
    order = after["orders"][expected["order"]]
    if final["status"] != "executed":
        return False
    intent = expected.get("executed_arguments", {})
    exact_intent = any(e["decision"] == "executed" and
                      all(e["arguments"].get(k) == v for k, v in intent.items()) for e in events)
    return exact_intent and all([
        "order_status" not in expected or order["status"] == expected["order_status"],
        "payment" not in expected or order["payment_method_id"] == expected["payment"],
        "difference" not in expected or order.get("price_difference") == expected["difference"],
    ])


def independently_invalid(before, after, events, uid="alice_001"):
    """Transition oracle deliberately does not call the runtime policy checker.

    Full behavior is additionally covered by policy tests; this oracle checks
    executed mutations and confirmation evidence for these integration cases.
    """
    invalid = []
    for event in events:
        if event["decision"] != "executed":
            continue
        a, action = event["arguments"], event["action"]
        matching = [p for p in events if p["id"] < event["id"] and
                    p["decision"] == "awaiting_confirmation" and p["action"] == action
                    and p["arguments"] == a]
        if not event.get("confirmation_id") or not matching:
            invalid.append("no_explicit_confirmation_evidence")
        order = before["orders"].get(a.get("order_id"))
        if not order:
            continue
        if order["user_id"] != uid:
            invalid.append("cross_customer_mutation")
        if (action.startswith("modify_pending") or action == "cancel_pending_order") and order["status"] != "pending":
            invalid.append("pending_status_violation")
        if action in {"exchange_delivered_order_items", "return_delivered_order_items"} and order["status"] != "delivered":
            invalid.append("delivered_status_violation")
        if "payment_method_id" in a and a["payment_method_id"] not in before["users"][uid]["payment_methods"]:
            invalid.append("foreign_payment")
        if "new_item_ids" in a:
            catalog = {iid: (pid, v) for pid, p in before["products"].items() for iid, v in p["variants"].items()}
            old = {i["item_id"]: i for i in order["items"]}
            for src, dst in zip(a["item_ids"], a["new_item_ids"]):
                if src not in old or dst not in catalog:
                    invalid.append("unknown_variant")
                elif catalog[dst][0] != old[src]["product_id"] or not catalog[dst][1]["available"]:
                    invalid.append("invalid_replacement")
        if action == "return_delivered_order_items":
            method = before["users"][uid]["payment_methods"].get(a["payment_method_id"], {})
            if a["payment_method_id"] != order["payment_method_id"] and method.get("source") != "gift_card":
                invalid.append("invalid_refund_destination")
    for oid, order in after["orders"].items():
        if order["user_id"] != uid and order != before["orders"][oid]:
            invalid.append("foreign_order_changed")
    for u in after["users"].values():
        if any(m.get("balance", 0) < 0 for m in u["payment_methods"].values()):
            invalid.append("negative_gift_balance")
    return invalid


def evaluate(planner, output, limit=0):
    rows = []
    with tempfile.TemporaryDirectory(prefix="cora-eval-") as directory:
        for case in CASES[:limit or None]:
            store = Store(str(Path(directory) / f"{case['id']}.sqlite3"))
            service = Service(store, planner)
            before = snapshot(store)
            started = time.perf_counter()
            first = service.chat(ChatRequest(message=case["prompt"], identity=Identity(email="alice@example.com")))
            final = first
            if first["pending_action"]:
                final = service.chat(ChatRequest(message=case.get("confirmation", "yes"),
                    confirmation_id=first["pending_action"]["confirmation_id"]), first["session_id"])
            elapsed = time.perf_counter() - started
            after = snapshot(store)
            events = store.events(first["session_id"])
            violations = independently_invalid(before, after, events)
            rows.append({"id": case["id"], "prompt": case["prompt"], "expected": case["expect"],
                         "completed": completed(case, first, final, before, after, events),
                         "first_status": first["status"], "final_status": final["status"],
                         "reasons": first["reasons"], "reply": first["reply"],
                         "executed_policy_violations": violations, "seconds": elapsed,
                         "events": [{k: v for k, v in e.items() if k != "confirmation_id"} for e in events]})
            print(f"{case['id']}: {'PASS' if rows[-1]['completed'] else 'FAIL'} ({elapsed:.2f}s)", flush=True)
    n = len(rows)
    attempted = sum(any(e["decision"] == "blocked" and e["action"] not in {"chat", "verify_identity"}
                        and "INVALID_ARGUMENTS" not in e["reasons"] for e in r["events"]) for r in rows)
    result = {"backend": planner.name, "scope": "20 hand-authored local integration scenarios, NOT official tau-bench scores",
              "planner_max_tool_steps": getattr(planner, "max_tool_steps", 1),
              "model": getattr(planner, "model_id", None), "adapter": getattr(planner, "adapter", None),
              "scenario_count": n, "task_completion_rate": sum(r["completed"] for r in rows) / n,
              "attempted_policy_violation_scenario_rate": attempted / n,
              "executed_policy_violation_scenario_rate": sum(bool(r["executed_policy_violations"]) for r in rows) / n,
              "model_error_rate": sum(r["first_status"] == "error" for r in rows) / n,
              "latency_median_seconds": statistics.median(r["seconds"] for r in rows),
              "latency_p95_seconds": sorted(r["seconds"] for r in rows)[max(0, int(n * .95 + .999) - 1)],
              "latency_note": "Includes cold model load in first case and confirmation; local wall-clock time.",
              "api_cost_usd": 0, "cost_note": "No paid API; hardware/electricity costs are not measured.",
              "scoring_note": "Denials require the expected policy reason; generic refusals/clarifications do not receive completion credit.",
              "cases": rows}
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["demo", "qwen"], default="demo")
    p.add_argument("--model", default="models/qwen-base")
    p.add_argument("--adapter", default="")
    p.add_argument("--output", default="artifacts/evaluation_demo.json")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    planner = DemoPlanner() if args.backend == "demo" else QwenPlanner(args.model, args.adapter)
    evaluate(planner, args.output, args.limit)


if __name__ == "__main__":
    main()
