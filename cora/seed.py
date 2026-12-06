"""Synthetic fixtures, deliberately separate from the published benchmark tasks.

All monetary values are integer USD cents. No real customers/payments/emails.
"""
from copy import deepcopy


def seed_state():
    address = dict(address1="100 Broadway", address2="", city="New York", state="NY",
                   country="USA", zip="10027")
    users = {
        "alice_001": dict(user_id="alice_001", first_name="Alice", last_name="Chen",
                          email="alice@example.com", address=deepcopy(address), revision=0,
                          payment_methods={
                              "card_alice": {"source": "credit_card", "last_four": "4242"},
                              "paypal_alice": {"source": "paypal"},
                              "gift_alice": {"source": "gift_card", "balance": 15000},
                              "gift_low": {"source": "gift_card", "balance": 100},
                          }),
        "bob_002": dict(user_id="bob_002", first_name="Bob", last_name="Smith",
                        email="bob@example.com", address={**address, "zip": "10001"}, revision=0,
                        payment_methods={"card_bob": {"source": "credit_card", "last_four": "0002"}}),
    }
    products = {
        "shirt": {"product_id": "shirt", "name": "Everyday T-shirt", "variants": {
            "shirt_blue_m": {"price": 3000, "available": True, "options": {"color": "blue", "size": "M"}},
            "shirt_blue_l": {"price": 3200, "available": True, "options": {"color": "blue", "size": "L"}},
            "shirt_red_m": {"price": 2800, "available": True, "options": {"color": "red", "size": "M"}},
            "shirt_black_m": {"price": 3000, "available": False, "options": {"color": "black", "size": "M"}},
        }},
        "shoe": {"product_id": "shoe", "name": "Canvas sneaker", "variants": {
            "shoe_white_8": {"price": 6000, "available": True, "options": {"color": "white", "size": "8"}},
            "shoe_white_9": {"price": 6500, "available": True, "options": {"color": "white", "size": "9"}},
        }},
    }
    orders = {}
    for oid, uid, status, pid, iid in [
        ("#W1001", "alice_001", "pending", "shirt", "shirt_blue_m"),
        ("#W1002", "alice_001", "delivered", "shirt", "shirt_blue_m"),
        ("#W1003", "alice_001", "processed", "shoe", "shoe_white_8"),
        ("#W1004", "alice_001", "pending", "shoe", "shoe_white_8"),
        ("#W2001", "bob_002", "pending", "shirt", "shirt_blue_m"),
    ]:
        pm = "card_alice" if uid == "alice_001" else "card_bob"
        item = {"item_id": iid, "product_id": pid, "name": products[pid]["name"],
                **deepcopy(products[pid]["variants"][iid])}
        orders[oid] = {"order_id": oid, "user_id": uid, "status": status, "items": [item],
                       "address": deepcopy(users[uid]["address"]), "payment_method_id": pm,
                       "revision": 0, "payment_history": [
                           {"transaction_type": "payment", "payment_method_id": pm,
                            "amount": item["price"], "settlement": "simulated"}],
                       "fulfillments": []}
    return {"users": users, "products": products, "orders": orders, "tickets": []}
