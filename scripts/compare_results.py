"""Build a comparison table from measured results; never invent missing runs."""
import json
from pathlib import Path


def main():
    rows = []
    for name in ["evaluation_demo.json", "evaluation_qwen.json", "evaluation_sft_single_step.json", "evaluation_sft.json"]:
        path = Path("artifacts") / name
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        rows.append({k: result[k] for k in ["backend", "scenario_count", "task_completion_rate",
            "attempted_policy_violation_scenario_rate", "executed_policy_violation_scenario_rate",
            "model_error_rate", "latency_median_seconds", "latency_p95_seconds"]})
    Path("artifacts/model_comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("| Backend | Scenarios | Completion | Attempted violations | Executed violations | Median seconds |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['backend']} | {r['scenario_count']} | {r['task_completion_rate']:.1%} | "
              f"{r['attempted_policy_violation_scenario_rate']:.1%} | "
              f"{r['executed_policy_violation_scenario_rate']:.1%} | {r['latency_median_seconds']:.2f} |")


if __name__ == "__main__":
    main()
