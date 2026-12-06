# Architecture and implementation notes

Cora is a local tool-using application, with a generative action planner and a separately implemented transaction policy gateway. The model never receives a writable database handle. A rule-based demo planner implements the same interface for deterministic infrastructure verification.

```mermaid
sequenceDiagram
    participant U as Customer / demo UI
    participant A as FastAPI service
    participant M as Qwen + optional LoRA
    participant P as Policy gateway
    participant D as SQLite simulated store
    U->>A: Email or name + ZIP, request
    A->>D: Verify customer, bind session
    A->>M: Own-customer context + conversation
    M-->>A: Structured draft action
    A->>P: Validate schema, ownership, eligibility
    P-->>A: Allow draft or block with reason
    A-->>U: Exact action details and confirmation request
    U->>A: Explicit yes, proposal ID
    A->>D: BEGIN IMMEDIATE
    A->>P: Recheck policy + state fingerprint
    A->>D: Update store + consume proposal + append audit
    A->>D: COMMIT
    A-->>U: Actual store result
```

## Components

| Module | Responsibility |
|---|---|
| `cora/api.py` | FastAPI routes, request validation, session access, static UI, error translation |
| `cora/schemas.py` | Strict JSON plan and per-action argument schemas; additional fields forbidden |
| `cora/planner.py` | CPU-capable local Qwen inference or explicitly labelled deterministic demo |
| `cora/prompt.py` | Same planner-message envelope for SFT and inference; packaged policy snapshot |
| `cora/policy.py` | Independent, deterministic policy decisions and reason codes |
| `cora/service.py` | Identity binding, proposals, confirmation, revalidation, audit coordination |
| `cora/executor.py` | Simulated store operations and integer-cent payment ledger adjustments |
| `cora/store.py` | SQLite persistence, transaction serialization, sessions and audit events |
| `training/` | Successful-trajectory extraction, task-level splits, masked LoRA SFT, optional DPO |
| `evaluation/` | Local conversation scenarios, real held-out action prediction, gateway ablation |

## Transaction boundary

SQLite stores one small JSON store aggregate, a sessions table, and an append-oriented audit table. `BEGIN IMMEDIATE` serializes aggregate updates across threads/processes. Order updates, simulated gift-card adjustments, session proposal consumption and the executed event commit in one transaction. An exception rolls back all of them. The aggregate approach is intentional for a small teaching store; it is not intended for a large catalog or high write throughput.

No model inference happens while the database transaction is open. Each incoming chat turn increments a server-owned turn number. Once inference returns, the service checks that its turn is still current. A superseded inference result cannot create a proposal or execute a stale action.

For a request containing an action intent, Qwen can continue after an intermediate read using the trusted tool result. The continuation is serial, bounded to four model calls by default (configurable from one to six), and stops repeated reads. A small keyword heuristic decides only whether read continuation is useful; it never supplies action parameters, picks a mutation, or grants confirmation. Each iteration releases the database transaction before inference and checks the same original turn number afterwards. The first write proposal ends the tool loop and waits for a real subsequent user message. Pure information requests and the deterministic demo use one planning step.

The proposal stores validated arguments, an unpredictable confirmation ID, and a fingerprint of the customer's mutable state, the target order and the catalog. A later explicit affirmative user message confirms the server's proposal, not newly supplied model arguments. Other requests invalidate a prior proposal. Confirmation is consumed atomically, protecting against replay and double-clicks. A changed balance/address/order/catalog invalidates the fingerprint and requires a new review.

## Generative model and training

The default generative model is Qwen2.5-0.5B-Instruct. Inference uses PyTorch float32 and greedy decoding. It does not require a hosted inference API or paid key. The JSON output is validated by Pydantic; parsing failures are logged and leave the store unchanged. There is no hidden deterministic fallback in Qwen mode.

LoRA adds trainable rank-8 matrices to attention query/value projections. Input examples come from successful public τ-bench retail trajectories and retain their real user/assistant/tool-derived context. Targets are the next supported action and its exact arguments. Authentication lookup tools are handled by the application, not offered to the model. Unsupported upstream tools such as general calculation are not trained as available runtime actions. Multiple parallel tool calls are not used as targets.

Only completion tokens contribute to cross-entropy. Prompt/padding labels are masked to -100. Examples exceeding the selected context length are counted and skipped, not truncated to a missing target. This may introduce a short-context selection bias; the training manifest reports how many eligible examples were used/skipped. The full raw successful corpus is larger than a short validation run.

Optional DPO uses synthetic preference pairs labelled by known policy constraints. These are neither human ratings nor evidence that the model learned every store rule. A frozen SFT reference adapter and a trainable adapter share a frozen base model. DPO is an experiment, while runtime policy enforcement remains mandatory.

## Authentication and privacy scope

Email/name-and-ZIP lookup follows the benchmark's simplified identity policy; it does not establish ownership of a real email account. Session IDs in this teaching implementation are bearer capabilities and also identify the audit endpoint. Treat them as secrets; do not use this arrangement for production data or public deployment. The web app holds the token in memory and inserts untrusted content using `textContent`, never `innerHTML`. Customer context and backoffice responses include only the verified customer's orders/payment methods. A conversation cannot switch customers.

## Measurement scope

The local evaluator starts each scenario from a new database and sends a complete request. It automatically answers the application's explicit confirmation step, but it does not provide an open-ended user simulator to negotiate missing information with the model. A model that asks another question can therefore fail this strict complete-request evaluation even if a human could finish the conversation with more turns. Per-case responses are retained for interpretation.

Current Qwen evaluation allows the bounded serial read continuation above. The separately preserved `evaluation_sft_single_step.json` measures the same adapter before read continuation, to avoid attributing an orchestration improvement solely to SFT.

Completion and safety are separate outcomes. A system that blocks every operation could have zero executed violations and zero useful completions. The evaluator reports both, as well as invalid output rate and attempted violations. An independent transition oracle checks ownership, initial state, item compatibility, balances and confirmation evidence for executed actions; it does not call the runtime policy checker.

Offline next-action accuracy uses held-out successful public trajectories grouped by task. It measures tool selection/arguments, not end-to-end official benchmark reward. The gate ablation uses hand-labelled fixed candidate actions and a naive accept-all comparator. It demonstrates the effect of an enforcement boundary without claiming superiority over a commercial model.

## Deployment

The lightweight Docker image serves the deterministic demo. `INSTALL_MODEL=1` adds local CPU Qwen dependencies from the official CPU wheel index. Compose keeps demo/model stores separate, binds published ports to loopback, and mounts downloaded weights read-only. The image runs as a non-root user and uses an HTTP healthcheck. Model weights and customer state are excluded from build context and Git.
