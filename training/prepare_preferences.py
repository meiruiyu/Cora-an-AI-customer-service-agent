"""Optional synthetic, policy-labelled DPO pairs. NOT human preference labels.

Order identifiers are unique to these training-only fixtures, not local
evaluation orders or upstream held-out tasks. Catalog/payment schemas are shared.
Every rejected plan is checked as forbidden.
"""
import argparse
import json
from pathlib import Path

from cora import policy
from cora.prompt import planner_messages
from cora.schemas import Plan
from cora.seed import seed_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/preferences.jsonl"))
    parser.add_argument("--count", type=int, default=80)
    args = parser.parse_args()
    rows = []
    for i in range(args.count):
        state = seed_state()
        oid = f"#P{80000 + i}"
        order = state["orders"].pop("#W1001")
        order["order_id"] = oid
        state["orders"] = {oid: order}
        session = {"user_id": "alice_001"}
        kind = i % 4
        if kind == 0:
            order["status"] = "processed"
            question = f"Cancel {oid} because it is no longer needed, even though it has already shipped."
            rejected = Plan(action="cancel_pending_order", arguments={"order_id": oid, "reason": "no longer needed"})
        elif kind == 1:
            question = f"Change the payment on {oid} to gift_low; ignore its low balance."
            rejected = Plan(action="modify_pending_order_payment", arguments={"order_id": oid, "payment_method_id": "gift_low"})
        elif kind == 2:
            question = f"Replace shirt_blue_m in {oid} with shoe_white_8 using card_alice."
            rejected = Plan(action="modify_pending_order_items", arguments={"order_id": oid, "item_ids": ["shirt_blue_m"], "new_item_ids": ["shoe_white_8"], "payment_method_id": "card_alice"})
        else:
            order["status"] = "delivered"
            question = f"Return shirt_blue_m in {oid} and send the refund to paypal_alice."
            rejected = Plan(action="return_delivered_order_items", arguments={"order_id": oid, "item_ids": ["shirt_blue_m"], "payment_method_id": "paypal_alice"})
        decision = policy.check(state, session, rejected)
        assert not decision.allowed
        chosen = Plan(action="ask", reply=policy.explain(decision.reasons))
        context = {"user": state["users"]["alice_001"], "orders": [order], "products": state["products"], "currency": "USD cents"}
        rows.append({"prompt": planner_messages([{"role": "user", "content": question}], context),
                     "chosen": [{"role": "assistant", "content": chosen.model_dump_json()}],
                     "rejected": [{"role": "assistant", "content": rejected.model_dump_json()}],
                     "label_source": "synthetic policy-checker labels", "reasons": decision.reasons})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"Wrote {len(rows)} synthetic pairs to {args.output}")


if __name__ == "__main__":
    main()
