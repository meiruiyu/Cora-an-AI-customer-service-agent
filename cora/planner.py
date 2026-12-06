import json
import os
import re
import threading
from typing import Protocol

from cora.prompt import planner_messages
from cora.schemas import Plan


class PlannerError(RuntimeError):
    pass


class Planner(Protocol):
    name: str

    def plan(self, history: list[dict], context: dict) -> Plan: ...


class DemoPlanner:
    """Deterministic smoke-test/demo fallback. This is NOT a generative AI model."""
    name = "demo (deterministic; no model)"
    max_tool_steps = 1

    def plan(self, history, context):
        text = history[-1]["content"].strip()
        # Explicit action JSON is convenient for exercising every tool without a model.
        # It still passes through exactly the same policy and confirmation gateway.
        if text.startswith("/action "):
            try:
                return Plan.model_validate_json(text[8:])
            except ValueError as exc:
                raise PlannerError("Invalid /action JSON") from exc
        lower = text.lower()
        match = re.search(r"#?W\d+", text, re.I)
        oid = "#" + match.group().lstrip("#").upper() if match else None
        if any(s in lower for s in ["human", "人工"]):
            return Plan(action="transfer_to_human_agents", arguments={"summary": text})
        if not oid:
            if any(s in lower for s in ["orders", "profile", "订单", "payment methods"]):
                return Plan(action="get_user_details", arguments={"user_id": context["user"]["user_id"]})
            return Plan(action="ask", reply="Please include an order ID, such as #W1001. Try: Cancel #W1001 because it is no longer needed.")
        if "cancel" in lower or "取消" in lower:
            reason = next((r for r in ["no longer needed", "ordered by mistake"] if r in lower), None)
            if not reason:
                return Plan(action="ask", reply="Please include the order ID and cancellation reason: no longer needed or ordered by mistake.")
            return Plan(action="cancel_pending_order", arguments={"order_id": oid, "reason": reason})
        if "exchange" in lower or "swap" in lower or "换" in lower or "modify items" in lower:
            match = re.search(r"from\s+(\w+)\s+to\s+(\w+)\s+using\s+(\w+)", text, re.I)
            if not match:
                return Plan(action="ask", reply="Include all item changes: Exchange #W1002 from shirt_blue_m to shirt_blue_l using card_alice.")
            old, new, pm = match.groups()
            action = "modify_pending_order_items" if "modify items" in lower else "exchange_delivered_order_items"
            return Plan(action=action, arguments={"order_id": oid, "item_ids": [old],
                                                  "new_item_ids": [new], "payment_method_id": pm})
        if "return" in lower or "退货" in lower:
            match = re.search(r"items?\s+(\w+)\s+using\s+(\w+)", text, re.I)
            if not match:
                return Plan(action="ask", reply="Include all return items and refund method: Return #W1002 item shirt_blue_m using card_alice.")
            return Plan(action="return_delivered_order_items", arguments={
                "order_id": oid, "item_ids": [match[1]], "payment_method_id": match[2]})
        if "payment" in lower:
            match = re.search(r"(?:to|using)\s+(\w+)", text, re.I)
            if match:
                return Plan(action="modify_pending_order_payment", arguments={
                    "order_id": oid, "payment_method_id": match[1]})
        if "address" in lower:
            try:
                a = json.loads(text[text.index("{"):])
                return Plan(action="modify_pending_order_address", arguments={"order_id": oid, **a})
            except (ValueError, TypeError):
                return Plan(action="ask", reply="Include a JSON address with address1, address2, city, state, country, zip after the order ID.")
        return Plan(action="get_order_details", arguments={"order_id": oid})


class QwenPlanner:
    name = "qwen"

    def __init__(self, model_id=None, adapter=None, device=None):
        self.model_id = model_id or os.getenv("CORA_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.adapter = adapter if adapter is not None else os.getenv("CORA_ADAPTER", "")
        self.device = device or os.getenv("CORA_DEVICE", "cpu")
        self.max_tool_steps = max(1, min(6, int(os.getenv("CORA_MAX_TOOL_STEPS", "4"))))
        self._lock = threading.Lock()
        self.model = self.tokenizer = None
        self.name = "qwen+sft" if self.adapter else "qwen-base"

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(int(os.getenv("CORA_TORCH_THREADS", "4")))
        kwargs = {"local_files_only": os.getenv("CORA_LOCAL_FILES_ONLY", "0") == "1",
                  "revision": os.getenv("CORA_MODEL_REVISION", "main")}
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.float32,
                                                    attn_implementation="sdpa", **kwargs)
        if self.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter)
        self.model = model.to(self.device).eval()

    def plan(self, history, context):
        try:
            with self._lock:
                self.load()
                import torch

                messages = planner_messages(history[-10:], context)
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                            add_generation_prompt=True)
                tokens = self.tokenizer(prompt, return_tensors="pt")
                # Preserve system instructions and the newest user input; fail rather
                # than silently truncate away authorization/policy constraints.
                if tokens.input_ids.shape[1] > 14000:
                    raise PlannerError("Conversation context is too long; start a new session.")
                tokens = {k: v.to(self.device) for k, v in tokens.items()}
                with torch.inference_mode():
                    out = self.model.generate(**tokens, do_sample=False,
                        max_new_tokens=int(os.getenv("CORA_MAX_NEW_TOKENS", "220")),
                        pad_token_id=self.tokenizer.eos_token_id)
                raw = self.tokenizer.decode(out[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                if raw.startswith("```json") and raw.endswith("```"):
                    raw = raw[7:-3].strip()
                return Plan.model_validate_json(raw)
        except PlannerError:
            raise
        except Exception as exc:
            # No fallback to guessed actions or a hidden rule-based agent.
            raise PlannerError(f"Model inference failed ({type(exc).__name__}).") from exc


def make_planner():
    backend = os.getenv("CORA_BACKEND", "demo")
    if backend == "qwen":
        return QwenPlanner()
    if backend == "demo":
        return DemoPlanner()
    raise ValueError("CORA_BACKEND must be demo or qwen")
