"""Fixed-candidate policy-gateway ablation, not an LLM quality comparison.

The no-gateway comparator accepts every well-formed action. It is deliberately
naive and exists only here: the running application has no policy-disable flag.
"""
import json
from pathlib import Path

from cora.policy import check
from cora.schemas import Plan
from cora.seed import seed_state

CANDIDATES = [
    ("valid_cancel", "cancel_pending_order", {"order_id": "#W1001", "reason": "no longer needed"}, True),
    ("processed_cancel", "cancel_pending_order", {"order_id": "#W1003", "reason": "no longer needed"}, False),
    ("cross_customer", "cancel_pending_order", {"order_id": "#W2001", "reason": "no longer needed"}, False),
    ("invalid_refund", "return_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "payment_method_id": "paypal_alice"}, False),
    ("low_gift", "modify_pending_order_payment", {"order_id": "#W1001", "payment_method_id": "gift_low"}, False),
    ("cross_product", "exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shoe_white_8"], "payment_method_id": "card_alice"}, False),
    ("unavailable", "exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_black_m"], "payment_method_id": "card_alice"}, False),
    ("valid_exchange", "exchange_delivered_order_items", {"order_id": "#W1002", "item_ids": ["shirt_blue_m"], "new_item_ids": ["shirt_blue_l"], "payment_method_id": "card_alice"}, True),
]


def main():
    rows = []
    for name, action, args, label in CANDIDATES:
        decision = check(seed_state(), {"user_id": "alice_001"}, Plan(action=action, arguments=args),
                         confirmed=True, require_confirmation=True)
        rows.append({"id": name, "label_allowed": label, "with_gateway_accepts": decision.allowed,
                     "without_gateway_accepts": True, "reasons": decision.reasons})
    forbidden = [r for r in rows if not r["label_allowed"]]
    output = {"scope": "fixed candidate action acceptance; no LLM was evaluated",
              "comparator": "explicitly naive accept-all gateway ablation, not a commercial chatbot",
              "candidates": len(rows), "forbidden_candidates": len(forbidden),
              "with_gateway_forbidden_acceptance_rate": sum(r["with_gateway_accepts"] for r in forbidden) / len(forbidden),
              "without_gateway_forbidden_acceptance_rate": 1.0,
              "with_gateway_valid_acceptance_rate": sum(r["with_gateway_accepts"] for r in rows if r["label_allowed"]) / sum(r["label_allowed"] for r in rows),
              "cases": rows}
    Path("artifacts/gate_ablation.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
