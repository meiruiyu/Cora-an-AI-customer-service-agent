"""Check critical requested details against recorded executions, without rerunning models.

This tightens older state-based scores (e.g. refund-to-gift must not receive
credit for refund-to-card). It never changes a previously failed case to pass.
"""
import json
from pathlib import Path

from evaluation.scenarios import CASES


def main():
    targets = {c["id"]: c["expect"] for c in CASES}
    for name in ["evaluation_demo.json", "evaluation_qwen.json", "evaluation_sft_single_step.json", "evaluation_sft.json"]:
        path = Path("artifacts") / name
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        for case in result["cases"]:
            expected = targets[case["id"]]
            required = expected.get("executed_arguments")
            case["expected"] = expected
            if required:
                matches = any(e["decision"] == "executed" and all(
                    e["arguments"].get(k) == v for k, v in required.items()) for e in case["events"])
                case["intent_arguments_verified"] = matches
                case["completed"] = case["completed"] and matches
        result["task_completion_rate"] = sum(c["completed"] for c in result["cases"]) / len(result["cases"])
        result["intent_scoring"] = "Critical requested reason/item/payment arguments checked against recorded executed audit events."
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
