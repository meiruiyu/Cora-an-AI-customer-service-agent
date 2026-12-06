"""Simulated store operations. Called only after the independent policy check."""
from copy import deepcopy


def payment(state, uid, order, method_id, amount, kind):
    method = state["users"][uid]["payment_methods"][method_id]
    settlement = "immediate" if method["source"] == "gift_card" else "5-7 business days"
    if method["source"] == "gift_card":
        method["balance"] += amount if kind == "refund" else -amount
        state["users"][uid]["revision"] += 1
    order["payment_history"].append({"transaction_type": kind, "amount": amount,
                                     "payment_method_id": method_id,
                                     "settlement": settlement, "simulated": True})


def apply(state, session, plan, decision):
    action, a, uid = plan.action, decision.arguments, session["user_id"]
    user = state["users"][uid]
    order = state["orders"].get(a.get("order_id"))
    if action == "get_order_details":
        return deepcopy(order)
    if action == "get_user_details":
        return {**deepcopy(user), "orders": [o["order_id"] for o in state["orders"].values()
                                             if o["user_id"] == uid]}
    if action == "get_product_details":
        return deepcopy(state["products"][a["product_id"]])
    if action == "transfer_to_human_agents":
        ticket = {"ticket_id": f"T{len(state['tickets']) + 1:05}", "user_id": uid,
                  "summary": a["summary"], "status": "simulated_handoff"}
        state["tickets"].append(ticket)
        return ticket
    if action == "modify_user_address":
        user["address"] = {k: v for k, v in a.items() if k != "user_id"}
        user["revision"] += 1
        return {"address": deepcopy(user["address"]), "revision": user["revision"]}
    if action == "cancel_pending_order":
        order["status"] = "cancelled"
        order["cancel_reason"] = a["reason"]
        payment(state, uid, order, order["payment_method_id"],
                sum(i["price"] for i in order["items"]), "refund")
    elif action == "modify_pending_order_address":
        order["address"] = {k: v for k, v in a.items() if k != "order_id"}
    elif action == "modify_pending_order_payment":
        total = sum(i["price"] for i in order["items"])
        payment(state, uid, order, order["payment_method_id"], total, "refund")
        payment(state, uid, order, a["payment_method_id"], total, "payment")
        order["payment_method_id"] = a["payment_method_id"]
    elif action == "return_delivered_order_items":
        order["status"] = "return requested"
        order["return_items"] = a["item_ids"]
        order["return_payment_method_id"] = a["payment_method_id"]
        order["refund_due"] = sum(i["price"] for i in order["items"]
                                   if i["item_id"] in a["item_ids"])
        order["notification"] = "Simulated return-instructions email queued; no email was sent."
    elif action in {"modify_pending_order_items", "exchange_delivered_order_items"}:
        replacements = dict(zip(a["item_ids"], a["new_item_ids"]))
        if action == "modify_pending_order_items":
            for item in order["items"]:
                if item["item_id"] in replacements:
                    iid = replacements[item["item_id"]]
                    item.update(item_id=iid, **deepcopy(
                        state["products"][item["product_id"]]["variants"][iid]))
            order["status"] = "pending (items modified)"
            order["items_changed"] = True
        else:
            order["status"] = "exchange requested"
            order["exchanged"] = True
            order["exchange_items"] = replacements
            order["notification"] = "Simulated exchange-instructions email queued; no email was sent."
        order["price_difference"] = decision.price_difference
        order["adjustment_payment_method_id"] = a["payment_method_id"]
        delta = decision.price_difference
        if delta:
            payment(state, uid, order, a["payment_method_id"], abs(delta),
                    "payment" if delta > 0 else "refund")
    else:
        raise ValueError(f"Unsupported operation: {action}")
    order["revision"] += 1
    return deepcopy(order)
