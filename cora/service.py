import json
import re
from copy import deepcopy
from secrets import token_urlsafe
from time import perf_counter

from cora import executor, policy
from cora.planner import PlannerError
from cora.schemas import Plan, WRITES
from cora.store import Store

AFFIRMATIONS = {"yes", "yes please", "confirm", "i confirm", "是", "确认", "确认执行", "同意"}
NEGATIONS = {"no", "no thanks", "reject", "never mind", "否", "不要", "取消操作"}
ACTION_WORDS = {"cancel", "return", "exchange", "swap", "change", "modify", "update", "refund",
                "human", "larger", "smaller", "different size", "different color",
                "取消", "退货", "换货", "修改", "更改", "人工", "换大", "换小"}


class ServiceError(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


def normalize(text):
    return re.sub(r"[.!。！\s]+$", "", text.strip().lower())


class Service:
    def __init__(self, store: Store, planner):
        self.store, self.planner = store, planner

    def require_session(self, c, token):
        session = self.store.session(c, token) if token else None
        if not session:
            raise ServiceError(401, "A valid Bearer session token is required.")
        return session

    def authenticate(self, c, state, session, identity):
        if identity.email:
            matches = [u for u in state["users"].values()
                       if u["email"].casefold() == identity.email.strip().casefold()]
        else:
            matches = [u for u in state["users"].values()
                       if u["first_name"].casefold() == identity.first_name.strip().casefold()
                       and u["last_name"].casefold() == identity.last_name.strip().casefold()
                       and u["address"]["zip"] == identity.zip.strip()]
        if len(matches) != 1:
            self.store.log(c, session["id"], "verify_identity", "blocked", ["IDENTITY_NOT_FOUND"])
            return "Identity could not be verified. Check your email or name and ZIP code."
        uid = matches[0]["user_id"]
        if session["user_id"] and session["user_id"] != uid:
            self.store.log(c, session["id"], "verify_identity", "blocked", ["SESSION_IDENTITY_LOCKED"])
            return "This conversation is locked to one customer. Start a new session to switch."
        session["user_id"] = uid
        self.store.log(c, session["id"], "verify_identity", "allowed")
        return None

    @staticmethod
    def context(state, session):
        uid = session["user_id"]
        return {"user": deepcopy(state["users"][uid]), "currency": "USD cents",
                "orders": [deepcopy(o) for o in state["orders"].values() if o["user_id"] == uid],
                "products": deepcopy(state["products"])}

    def respond(self, c, session, reply, *, status="message", result=None, reasons=None):
        session["history"].append({"role": "assistant", "content": reply})
        session["history"] = session["history"][-24:]
        self.store.save_session(c, session)
        return {"session_id": session["id"], "reply": reply, "status": status,
                "identity_verified": bool(session["user_id"]),
                "backend": self.planner.name, "pending_action": deepcopy(session["pending"]),
                "result": result, "reasons": reasons or []}

    def chat(self, req, token=None):
        started = perf_counter()
        if token is None:
            token = self.store.create_session()["id"]
        with self.store.transaction() as (c, state):
            session = self.require_session(c, token)
            session["turn"] += 1
            turn = session["turn"]
            session["history"].append({"role": "user", "content": req.message})
            if req.identity:
                error = self.authenticate(c, state, session, req.identity)
                if error:
                    return self.respond(c, session, error, status="blocked")
            if not session["user_id"]:
                self.store.log(c, token, "chat", "blocked", ["IDENTITY_REQUIRED"])
                return self.respond(c, session, policy.explain(["IDENTITY_REQUIRED"]), status="blocked")
            pending = session["pending"]
            if req.confirmation_id and (not pending or pending["confirmation_id"] != req.confirmation_id):
                self.store.log(c, token, "confirm", "blocked", ["STALE_CONFIRMATION"])
                return self.respond(c, session, policy.explain(["STALE_CONFIRMATION"]),
                                    status="blocked", reasons=["STALE_CONFIRMATION"])
            if pending and normalize(req.message) in NEGATIONS:
                session["pending"] = None
                self.store.log(c, token, "confirm", "rejected")
                return self.respond(c, session, "Proposal discarded. No order change was made.")
            if pending and normalize(req.message) in AFFIRMATIONS:
                return self.confirm(c, state, session, pending)
            # A new request invalidates a previous proposal, including prompt injection
            # attempts to change its arguments. Model output cannot grant confirmation.
            if pending:
                self.store.log(c, token, "confirm", "invalidated", ["NEW_REQUEST"])
            session["pending"] = None
            self.store.save_session(c, session)
            history, context = deepcopy(session["history"]), self.context(state, session)
        # A read can be an intermediate tool call in a change request. Continue
        # serially from its trusted result, with no synthetic user affirmation.
        # This heuristic only determines whether to keep planning; it cannot
        # create an action, supply arguments, or authorize a database change.
        steps = getattr(self.planner, "max_tool_steps", 1)
        if not any(word in req.message.casefold() for word in ACTION_WORDS):
            steps = 1
        seen_reads = set()
        for step in range(steps):
            try:
                plan = self.planner.plan(history, context)
            except PlannerError as exc:
                with self.store.transaction() as (c, _):
                    session = self.require_session(c, token)
                    if session["turn"] != turn:
                        raise ServiceError(409, "A newer request superseded this turn.")
                    self.store.log(c, token, "planner", "error", ["MODEL_OUTPUT_INVALID"],
                                   latency_ms=round((perf_counter() - started) * 1000, 2))
                    return self.respond(c, session, str(exc) + " No action was executed. Please rephrase or retry.",
                                        status="error", reasons=["MODEL_OUTPUT_INVALID"])
            with self.store.transaction() as (c, state):
                session = self.require_session(c, token)
                if session["turn"] != turn:
                    raise ServiceError(409, "A newer request superseded this turn.")
                fingerprint = json.dumps([plan.action, plan.arguments], sort_keys=True)
                if fingerprint in seen_reads:
                    self.store.log(c, token, "planner", "stopped", ["REPEATED_READ"])
                    return self.respond(c, session, "I retrieved the store information, but still need to clarify the requested change. Please restate the items, payment method, or other action details.")
                response = self.propose(c, state, session, plan, started)
                if response["status"] != "read" or steps == 1:
                    return response
                seen_reads.add(fingerprint)
                if step == steps - 1:
                    self.store.log(c, token, "planner", "stopped", ["TOOL_STEP_LIMIT"])
                    return self.respond(c, session, "I retrieved the store information, but could not complete the change request. Please clarify the action details or request a human agent.")
                history, context = deepcopy(session["history"]), self.context(state, session)
        raise RuntimeError("Unreachable planner loop")

    def propose(self, c, state, session, plan, started):
        if plan.action == "ask":
            self.store.log(c, session["id"], "ask", "message")
            return self.respond(c, session, plan.reply or "Please provide the order ID and all action details.")
        decision = policy.check(state, session, plan)
        latency_ms = round((perf_counter() - started) * 1000, 2)
        if not decision.allowed:
            self.store.log(c, session["id"], plan.action, "blocked", decision.reasons,
                           plan.arguments, latency_ms=latency_ms)
            return self.respond(c, session, policy.explain(decision.reasons), status="blocked", reasons=decision.reasons)
        plan = Plan(action=plan.action, arguments=decision.arguments)
        if plan.action in WRITES:
            session["pending"] = {"confirmation_id": token_urlsafe(20), "action": plan.action,
                                  "arguments": decision.arguments, "state_version": policy.version(state, session, plan),
                                  "price_difference_cents": decision.price_difference}
            warning = ""
            if plan.action in {"modify_pending_order_items", "exchange_delivered_order_items"}:
                warning = " Confirm that this includes ALL items you want to change. This operation can only be performed once per order."
            if plan.action == "modify_pending_order_items":
                warning += " Afterwards this order cannot be modified or cancelled."
            if decision.price_difference:
                warning += f" Amount to charge/refund: {decision.price_difference / 100:+.2f} USD."
            self.store.log(c, session["id"], plan.action, "awaiting_confirmation", [], decision.arguments,
                           latency_ms=latency_ms)
            return self.respond(c, session,
                f"Please review {plan.action}:\n{json.dumps(decision.arguments, indent=2, ensure_ascii=False)}"
                + warning + "\nReply yes to confirm, or no to discard.", status="confirmation_required")
        result = executor.apply(state, session, plan, decision)
        self.store.log(c, session["id"], plan.action, "allowed", [], decision.arguments, latency_ms=latency_ms)
        if plan.action == "transfer_to_human_agents":
            reply = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON. (Simulated handoff ticket created.)"
        else:
            reply = "Store result (amounts in USD cents):\n" + json.dumps(result, indent=2, ensure_ascii=False)
        return self.respond(c, session, reply, status="read" if plan.action != "transfer_to_human_agents" else "handoff", result=result)

    def confirm(self, c, state, session, pending):
        plan = Plan(action=pending["action"], arguments=pending["arguments"])
        session["pending"] = None  # Consumed once, in the same transaction as the write.
        if pending["state_version"] != policy.version(state, session, plan):
            reasons = ["STALE_CONFIRMATION"]
        else:
            decision = policy.check(state, session, plan, confirmed=True, require_confirmation=True)
            reasons = decision.reasons
        if reasons:
            self.store.log(c, session["id"], plan.action, "blocked", reasons, plan.arguments)
            return self.respond(c, session, policy.explain(reasons), status="blocked", reasons=reasons)
        result = executor.apply(state, session, plan, decision)
        self.store.log(c, session["id"], plan.action, "executed", [], plan.arguments,
                       confirmation_id=pending["confirmation_id"], policy_verified=True,
                       state_version=pending["state_version"])
        return self.respond(c, session, "Completed in the simulated store.\n" +
                            json.dumps(result, indent=2, ensure_ascii=False), status="executed", result=result)

    def read_order(self, token, oid):
        with self.store.transaction() as (c, state):
            session = self.require_session(c, token)
            plan = Plan(action="get_order_details", arguments={"order_id": oid})
            d = policy.check(state, session, plan)
            if not d.allowed:
                self.store.log(c, token, plan.action, "blocked", d.reasons, plan.arguments)
                # Return after commit so the blocked audit entry is retained.
                result = None
            else:
                result = executor.apply(state, session, plan, d)
                self.store.log(c, token, plan.action, "allowed", [], plan.arguments)
        if result is None:
            raise ServiceError(404, "Order not accessible.")
        return result

    def backoffice(self, token):
        with self.store.transaction() as (c, state):
            session = self.require_session(c, token)
            if not session["user_id"]:
                raise ServiceError(403, "Verify identity first.")
            return self.context(state, session)

    def audit(self, token, sid):
        with self.store.connect() as c:
            self.require_session(c, token)
            if token != sid:
                raise ServiceError(403, "Audit access is limited to your session.")
        return self.store.events(sid)
