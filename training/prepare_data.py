"""Extract JSON action-planning SFT examples from successful real tau-bench runs.

Split by task_id BEFORE extracting turns, grouping all repeats and both source
models. Test/dev are never used for training. This is a local held-out action
prediction split, not an official tau-bench leaderboard evaluation.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from cora.prompt import planner_messages
from cora.schemas import ARGUMENT_TYPES, Plan

ROOT = Path(__file__).resolve().parents[1]


def split_for(task_id, seed=42):
    bucket = int(hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 70 else "dev" if bucket < 85 else "test"


def money_to_cents(obj):
    if isinstance(obj, list):
        return [money_to_cents(v) for v in obj]
    if isinstance(obj, dict):
        return {k: int(round(v * 100)) if k in {"price", "balance", "amount"}
                and isinstance(v, (int, float)) else money_to_cents(v) for k, v in obj.items()}
    return obj


def extract(run):
    history, context, authenticated = [], {}, False
    for message in run["traj"]:
        role, content = message["role"], message.get("content")
        if role == "system":
            continue
        if role == "tool":
            name = message.get("name", "")
            try:
                data = json.loads(content)
            except (ValueError, TypeError):
                data = content
            if name.startswith("find_user_id") and isinstance(data, str) and "error" not in data.lower():
                authenticated = True
                context["user"] = {"user_id": data}
            elif name == "get_user_details" and isinstance(data, dict) and "email" in data:
                context["user"] = {**context.get("user", {}), **money_to_cents(data)}
            elif name == "get_order_details" and isinstance(data, dict) and "order_id" in data:
                orders = {o["order_id"]: o for o in context.get("orders", [])}
                orders[data["order_id"]] = money_to_cents(data)
                context["orders"] = list(orders.values())
            elif name == "get_product_details" and isinstance(data, dict):
                context.setdefault("products", {})[data.get("product_id", "unknown")] = money_to_cents(data)
            history.append({"role": "assistant", "content": "Store result (amounts in USD cents):\n" +
                            json.dumps(money_to_cents(data), ensure_ascii=False)})
            continue
        calls = message.get("tool_calls") or []
        if role == "assistant" and len(calls) == 1 and authenticated:
            function = calls[0]["function"]
            name = function["name"]
            if name in ARGUMENT_TYPES:
                try:
                    arguments = function["arguments"]
                    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                    arguments = ARGUMENT_TYPES[name].model_validate(arguments).model_dump()
                    plan = Plan(action=name, arguments=arguments)
                except (ValueError, TypeError):
                    continue
                # Train the model's action planner; original prose is retained as
                # context but never treated as a trusted execution or policy label.
                messages = planner_messages(history[-10:], context)
                completion = json.dumps(plan.model_dump(), ensure_ascii=False, separators=(",", ":"))
                yield {"messages": messages + [{"role": "assistant", "content": completion}],
                       "task_id": str(run["task_id"]), "action": name}
        if content and role in {"user", "assistant"}:
            history.append({"role": role, "content": content})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = {k: [] for k in ["train", "dev", "test"]}
    tasks = {k: set() for k in records}
    seen = set()
    stats = Counter()
    for path in sorted((ROOT / "data/upstream").glob("*-retail.json")):
        for run in json.loads(path.read_text()):
            stats["trajectories"] += 1
            split = split_for(run["task_id"], args.seed)
            if float(run.get("reward", 0)) != 1.0:
                stats["unsuccessful_skipped"] += 1
                continue
            tasks[split].add(str(run["task_id"]))
            for record in extract(run):
                fingerprint = hashlib.sha256(json.dumps(record["messages"], sort_keys=True).encode()).hexdigest()
                if fingerprint in seen:
                    stats["duplicate_examples_skipped"] += 1
                    continue
                seen.add(fingerprint)
                record["source"] = path.name
                records[split].append(record)
    if not all(records.values()):
        raise RuntimeError("No data or empty split. Run scripts/fetch_data.py first.")
    assert not (tasks["train"] & tasks["test"] or tasks["train"] & tasks["dev"] or tasks["dev"] & tasks["test"])
    manifest = {"seed": args.seed, "group": "task_id across both source models",
                "success_filter": "reward == 1.0 (task success, NOT a policy-safety label)",
                "stats": dict(stats), "splits": {}}
    for split, rows in records.items():
        path = args.output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        manifest["splits"][split] = {"examples": len(rows), "tasks": sorted(tasks[split]),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "actions": dict(Counter(r["action"] for r in rows))}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (ROOT / "artifacts/data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: len(v) for k, v in records.items()}, indent=2))


if __name__ == "__main__":
    main()
