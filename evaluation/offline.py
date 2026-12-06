"""Held-out real-trajectory action/argument accuracy; no LLM judge or paid API."""
import argparse
import json
from pathlib import Path

from cora.planner import PlannerError, QwenPlanner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/processed/test.jsonl"))
    p.add_argument("--model", default="models/qwen-base")
    p.add_argument("--adapter", default="")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--output", type=Path, default=Path("artifacts/offline_sft.json"))
    args = p.parse_args()
    planner = QwenPlanner(args.model, args.adapter)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    # Deterministic stratified ordering avoids evaluating only early order lookups.
    import random
    random.Random(42).shuffle(rows)
    results = []
    for row in rows[:args.limit or None]:
        envelope = json.loads(row["messages"][1]["content"])
        target = json.loads(row["messages"][-1]["content"])
        try:
            prediction = planner.plan(envelope["conversation"], envelope["store_context"]).model_dump()
        except PlannerError as exc:
            prediction = {"error": str(exc)}
        results.append({"task_id": row["task_id"], "target": target, "prediction": prediction,
                        "action_correct": prediction.get("action") == target["action"],
                        "exact_action_arguments": prediction.get("action") == target["action"] and
                        prediction.get("arguments") == target["arguments"]})
        print(f"{len(results)}/{min(args.limit or len(rows), len(rows))}", flush=True)
    n = len(results)
    if not n:
        raise ValueError("No held-out examples")
    result = {"scope": "held-out successful tau-bench trajectory next-action prediction; not task completion",
              "samples": n, "model": args.model, "adapter": args.adapter,
              "action_accuracy": sum(r["action_correct"] for r in results) / n,
              "exact_action_arguments_accuracy": sum(r["exact_action_arguments"] for r in results) / n,
              "invalid_output_rate": sum("error" in r["prediction"] for r in results) / n,
              "results": results}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
