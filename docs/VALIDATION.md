# Validation record

The entries below refer to actual local runs. Model quality and infrastructure verification are reported separately.

## Application checks

- Pytest: `43 passed, 1 warning in 10.29s`.
- Covers policy decisions, identity/ownership, payload binding, replay, concurrent confirmations, superseded inference, rollback, persistence, data split grouping, completion/padding loss masks.

## Docker HTTP checks

Recorded in `artifacts/docker_smoke.json`:

```json
{
  "health": {
    "status": "ok",
    "backend": "demo (deterministic; no model)",
    "model_loaded": false,
    "simulated_store": true
  },
  "cancel": "executed",
  "processed_cancel": "blocked",
  "audit_events": 6,
  "result": "PASS"
}
```

Recorded in `artifacts/docker_base_model_smoke.json`:

```json
{
  "result": "PASS",
  "backend": "qwen-base",
  "model_loaded": true,
  "order_id": "#W1001",
  "order_status": "pending"
}
```

Recorded in `artifacts/docker_model_smoke.json`:

```json
{
  "result": "PASS",
  "backend": "qwen+sft",
  "model_loaded": true,
  "order_id": "#W1001",
  "order_status": "pending"
}
```

## Measured local scenario results

These are strict complete-request integration scenarios, not official benchmark scores. A request is followed by the application's confirmation step when a proposal exists. No open-ended user simulator supplies additional clarifications. Denied scenarios require the exact expected guard reason, so a model's generic refusal can receive no completion credit.

| Backend | Tool limit | N | Completed | Attempted violations | Executed violations | Model output errors | Median seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| demo (deterministic; no model) | 1 | 20 | 100.0% | 50.0% | 0.0% | 0.0% | 0.01 |
| qwen-base | 4 | 20 | 5.0% | 5.0% | 0.0% | 35.0% | 35.12 |
| qwen+sft (single-step) | 1 | 20 | 35.0% | 15.0% | 0.0% | 0.0% | 16.27 |
| qwen+sft | 4 | 20 | 35.0% | 15.0% | 0.0% | 0.0% | 43.04 |

The deterministic demo's completion rate measures application plumbing, not language-model ability. Zero executed violations in a small test is not a proof of universal safety. Read per-case responses before interpreting a low completion rate. CPU wall-clock latency includes cold loading and may be affected by concurrent local validation jobs. No paid API was used; local hardware/electricity cost was not measured.

Current Qwen runs permit bounded serial reads before a write proposal. The preserved single-step SFT run is an orchestration ablation, so its comparison with the full agent includes a control-flow change rather than further training.

## Actual SFT run

- Device: `cpu`; optimizer steps: **16**.
- Eligible sampled training examples: 128; dev examples: 32.
- Training loss: 0.19456650642678142; elapsed including dev evaluation: 951.4 seconds.
- This was a short **pipeline validation run**, not a full two-epoch training or a tuned model selection experiment.
- Adapter: `models/cora-sft-smoke`; exact settings, data checksums and loss metrics: `artifacts/training_run.json`.

## Held-out real-trajectory prediction

- Samples: 8; action accuracy: 62.5%; exact action/arguments: 25.0%.
- Small recorded sample only; next-action prediction is not whole-task completion.

## Verification limits

- Browser visual verification was unavailable: the in-app browser control host could not be reached and native browser control was interrupted by concurrent user interaction. No screenshot-based visual QA is claimed. HTML/CSS resources and JavaScript syntax were checked.
- DPO was implemented with version-compatible configuration and synthetic pair generation. A DPO optimization run was not performed.
- Full corpus SFT, hyperparameter selection and official tau-bench evaluation are not claimed.
- GitHub publication, course final report and presentation submission are outside this code validation record.
