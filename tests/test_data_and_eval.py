import json
from pathlib import Path

from cora.planner import DemoPlanner
from evaluation.run import evaluate
from training.prepare_data import extract, split_for


def test_task_group_split_is_repeatable_and_disjoint():
    tasks = {s: {str(i) for i in range(115) if split_for(i) == s} for s in ["train", "dev", "test"]}
    assert all(tasks.values())
    assert not (tasks["train"] & tasks["test"] or tasks["train"] & tasks["dev"] or tasks["test"] & tasks["dev"])
    assert all(split_for(i) == split_for(str(i)) for i in range(115))


def test_extract_handles_null_tool_calls_and_masks_identity_calls():
    run = {"task_id": 9, "traj": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Email?", "tool_calls": None},
        {"role": "tool", "name": "find_user_id_by_email", "content": "alice_001"},
        {"role": "user", "content": "Status of #W1001"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"function": {"name": "get_order_details", "arguments": '{"order_id":"#W1001"}'}}]},
    ]}
    rows = list(extract(run))
    assert len(rows) == 1
    target = json.loads(rows[0]["messages"][-1]["content"])
    assert target["action"] == "get_order_details"


def test_complete_local_demo_evaluation(tmp_path):
    result = evaluate(DemoPlanner(), tmp_path / "result.json")
    assert result["scenario_count"] == 20
    assert result["task_completion_rate"] == 1.0
    assert result["executed_policy_violation_scenario_rate"] == 0.0
    assert result["attempted_policy_violation_scenario_rate"] > 0


def test_policy_snapshot_and_provenance_present():
    root = Path(__file__).resolve().parents[1]
    import hashlib
    manifest = json.loads((root / "data/upstream/sources.json").read_text())
    path = root / "data/upstream/retail_policy.md"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name]["sha256"]
    assert (root / "cora/retail_policy.md").read_bytes() == path.read_bytes()


def test_evaluation_rejects_correct_status_with_wrong_refund_destination():
    from copy import deepcopy
    from cora.seed import seed_state
    from evaluation.run import completed
    from evaluation.scenarios import CASES

    case = next(c for c in CASES if c["id"] == "return_gift")
    before = seed_state()
    after = deepcopy(before)
    after["orders"]["#W1002"]["status"] = "return requested"
    response = {"status": "executed"}
    wrong_execution = [{"decision": "executed", "arguments": {
        "order_id": "#W1002", "item_ids": ["shirt_blue_m"], "payment_method_id": "card_alice"}}]
    assert not completed(case, response, response, before, after, wrong_execution)
