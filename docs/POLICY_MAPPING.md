# τ²-bench retail policy mapping

Source: [pinned retail policy](https://github.com/sierra-research/tau2-bench/blob/65e418bb7cea9cbf546811ac9ec96e7f4468e6c4/data/tau2/domains/retail/policy.md). The original snapshot and upstream license are retained in `data/upstream/`; the same snapshot is packaged in `cora/retail_policy.md` for installed inference.

| Policy requirement | Implementation |
|---|---|
| Authenticate by email or name + ZIP, even when a user ID is provided | `Service.authenticate`, `Identity` schema; no arbitrary user ID login |
| One customer per conversation | Immutable verified session customer; cross-customer identity change denied |
| Only own profile/orders | Ownership checks in `policy.check`, `/orders`, `/backoffice` and audit access |
| List action details and obtain explicit yes before database changes | Server-owned pending proposal; affirmative message must occur after proposal |
| One tool at a time | One validated plan per inference call; bounded serial read continuation; never parallel execution |
| Do not invent facts | Structured tools return actual fixture state; execution replies are produced from results; model free-text replies remain a model limitation |
| Deny policy violations | All mutations pass gateway before proposal and again before execution |
| Transfer for requests outside scope | Simulated human-handoff tool and ticket; explicit human request treated as outside automated service scope |
| Cancel pending only | Exact `pending` status required |
| Cancellation reasons limited to two values | `CancelArgs` enum: `no longer needed`, `ordered by mistake` |
| Cancellation refunds purchase payment | Simulated ledger event, gift-card balance adjusted immediately, other settlement labelled 5–7 business days |
| Modify pending address/payment/options only | Explicit allowlist of supported mutation actions |
| Payment method must be different and customer-owned | Payment lookup and `PAYMENT_MUST_DIFFER` checks |
| Gift-card funds must cover purchase/difference | Integer-cent checks before and during confirmation |
| Modify items once, collect all changes | Array-based action, confirmation warning, `items_changed` flag |
| Item modification locks further cancellation/modification | Status becomes `pending (items modified)`; exact-pending check rejects subsequent actions |
| Replacement available, same product, different options | Catalog membership, product ID, availability, differing variant checks |
| Payment method required for price difference | Required argument, owner/balance check, positive charge or negative refund ledger event |
| Return delivered only | Exact `delivered` status required |
| Confirm full list and refund destination | Nonempty unique item IDs, proposal includes all IDs and payment method |
| Refund purchase payment or existing gift card | Return destination check; other owned methods still rejected |
| Return changes status and provides instructions | `return requested`; simulated instruction notification, refund due recorded |
| Exchange delivered, once, all items collected | Exact status, unique matched lists, warning, `exchanged` flag |
| Exchange same product/available options, settle difference | Same catalog/price/payment checks as modification |
| Exchange requests change status, no new order | `exchange requested`, mapping retained, simulated notification |
| Modify default customer address | `modify_user_address`, same write-confirmation and ownership rules |

The service deliberately does not add invented time windows (e.g. 30-day returns) or extra refund methods that are absent from the source policy. `processed` is the seed store's shipped/non-pending state. Policy spelling `pending (items modifed)` is normalized to `pending (items modified)` in our store; both represent a locked item-modified state rather than ordinary pending.

The store has two product types and synthetic customers. It is not a complete port of the original benchmark environment or every original tool. Payment, notification and handoff are simulations; no external financial or messaging actions occur.

Operational protections beyond the policy include argument schema validation, immutable proposals, state-change detection, atomic audit/order updates, one-time confirmation, replay protection and transaction rollback. These protect the execution boundary even when the model proposes a forbidden operation or receives malicious instructions.
