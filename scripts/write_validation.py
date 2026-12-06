"""Generate an honest validation summary from completed, recorded runs."""
import json
import re
from pathlib import Path


def main():
    artifacts = Path("artifacts")
    lines = ["# Validation record", "", "The entries below refer to actual local runs. "
             "Model quality and infrastructure verification are reported separately.", ""]
    log = artifacts / "pytest.log"
    if log.exists():
        matches = re.findall(r"\d+ passed[^\n]*", log.read_text())
        if matches:
            lines.extend(["## Application checks", "", "- Pytest: `" + matches[-1] + "`.",
                          "- Covers policy decisions, identity/ownership, payload binding, replay, concurrent confirmations, superseded inference, rollback, persistence, data split grouping, completion/padding loss masks.", ""])
    lines.extend(["## Docker HTTP checks", ""])
    for filename in ["docker_smoke.json", "docker_base_model_smoke.json", "docker_model_smoke.json"]:
        path = artifacts / filename
        if path.exists():
            lines.extend([f"Recorded in `artifacts/{filename}`:", "", "```json", path.read_text().strip(), "```", ""])
    lines.extend(["## Measured local scenario results", "", "These are strict complete-request integration scenarios, not official benchmark scores. "
                  "A request is followed by the application's confirmation step when a proposal exists. "
                  "No open-ended user simulator supplies additional clarifications. "
                  "Denied scenarios require the exact expected guard reason, so a model's generic refusal can receive no completion credit.", "",
                  "| Backend | Tool limit | N | Completed | Attempted violations | Executed violations | Model output errors | Median seconds |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name in ["evaluation_demo.json", "evaluation_qwen.json", "evaluation_sft_single_step.json", "evaluation_sft.json"]:
        path = artifacts / name
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        lines.append(f"| {r['backend']} | {r.get('planner_max_tool_steps', 1)} | {r['scenario_count']} | {r['task_completion_rate']:.1%} | "
            f"{r['attempted_policy_violation_scenario_rate']:.1%} | {r['executed_policy_violation_scenario_rate']:.1%} | "
            f"{r['model_error_rate']:.1%} | {r['latency_median_seconds']:.2f} |")
    lines.extend(["", "The deterministic demo's completion rate measures application plumbing, not language-model ability. "
                  "Zero executed violations in a small test is not a proof of universal safety. "
                  "Read per-case responses before interpreting a low completion rate. "
                  "CPU wall-clock latency includes cold loading and may be affected by concurrent local validation jobs. "
                  "No paid API was used; local hardware/electricity cost was not measured.", ""])
    lines.extend(["Current Qwen runs permit bounded serial reads before a write proposal. "
                  "The preserved single-step SFT run is an orchestration ablation, so its comparison with the full agent includes a control-flow change rather than further training.", ""])
    path = artifacts / "training_run.json"
    if path.exists():
        r = json.loads(path.read_text())
        lines.extend(["## Actual SFT run", "",
            f"- Device: `{r['device']}`; optimizer steps: **{r['steps']}**.",
            f"- Eligible sampled training examples: {r['train_examples']}; dev examples: {r['dev_examples']}.",
            f"- Training loss: {r['train_metrics'].get('train_loss', 'not recorded')}; elapsed including dev evaluation: {r['elapsed_seconds']:.1f} seconds.",
            "- This was a short **pipeline validation run**, not a full two-epoch training or a tuned model selection experiment.",
            "- Adapter: `models/cora-sft-smoke`; exact settings, data checksums and loss metrics: `artifacts/training_run.json`.", ""])
    path = artifacts / "offline_sft.json"
    if path.exists():
        r = json.loads(path.read_text())
        lines.extend(["## Held-out real-trajectory prediction", "",
            f"- Samples: {r['samples']}; action accuracy: {r['action_accuracy']:.1%}; exact action/arguments: {r['exact_action_arguments_accuracy']:.1%}.",
            "- Small recorded sample only; next-action prediction is not whole-task completion.", ""])
    lines.extend(["## Verification limits", "",
        "- Browser visual verification was unavailable: the in-app browser control host could not be reached and native browser control was interrupted by concurrent user interaction. No screenshot-based visual QA is claimed. HTML/CSS resources and JavaScript syntax were checked.",
        "- DPO was implemented with version-compatible configuration and synthetic pair generation. A DPO optimization run was not performed.",
        "- Full corpus SFT, hyperparameter selection and official tau-bench evaluation are not claimed.",
        "- GitHub publication, course final report and presentation submission are outside this code validation record.", ""])
    Path("docs/VALIDATION.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
