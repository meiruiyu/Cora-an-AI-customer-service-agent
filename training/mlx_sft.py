"""Apple Silicon LoRA continuation, exporting the standard PEFT adapter for CPU serving.

Uses pre-encoded task-disjoint examples from prepare_mlx (the serving tokenizer),
class-balanced training sampling, exact completion-only causal CE, validation
checkpoint selection, finite-gradient checks and a bounded allocator cache.
"""
import argparse
import hashlib
import json
import math
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from safetensors.numpy import load_file, save_file

from training.adapter_io import mlx_to_peft, peft_to_mlx


def records(path):
    data = np.load(path, allow_pickle=False)
    tokens, offsets = data["tokens"], data["offsets"]
    return [(tokens[offsets[i]:offsets[i + 1]], int(data["prompts"][i]), str(data["actions"][i]))
            for i in range(len(data["prompts"]))]


def causal_completion_loss(model, tokens, prompt_length):
    inputs = tokens[:, :-1]
    hidden = model.model(inputs)[:, prompt_length - 1:, :]
    logits = (model.model.embed_tokens.as_linear(hidden) if model.args.tie_word_embeddings
              else model.lm_head(hidden))
    return nn.losses.cross_entropy(logits.astype(mx.float32), tokens[:, prompt_length:], reduction="mean")


def selected_validation(rows, count, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row[2]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < count:
        changed = False
        for action in sorted(groups):
            if groups[action] and len(selected) < count:
                selected.append(groups[action].pop())
                changed = True
        if not changed:
            break
    return selected


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_adapter(model, destination, template_config):
    destination.mkdir(exist_ok=True, parents=True)
    native = {name: np.asarray(value, dtype=np.float32)
              for name, value in tree_flatten(model.trainable_parameters())}
    tensors = mlx_to_peft(native)
    temporary = destination / "adapter_model.safetensors.tmp"
    save_file(tensors, str(temporary), metadata={"format": "pt"})
    temporary.replace(destination / "adapter_model.safetensors")
    atomic_json(destination / "adapter_config.json", template_config)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/qwen-base")
    p.add_argument("--adapter", type=Path, default=Path("models/cora-sft-smoke"))
    p.add_argument("--data", type=Path, default=Path("data/processed-mlx"))
    p.add_argument("--output", type=Path, default=Path("models/cora-sft"))
    p.add_argument("--manifest", type=Path, default=Path("artifacts/training_run_extended.json"))
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=32)
    p.add_argument("--dev-examples", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.dev_examples) < 1:
        p.error("Steps and validation settings must be positive")
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal GPU is unavailable")
    started = time.perf_counter()
    mx.random.seed(args.seed)
    rng = random.Random(args.seed)
    train = records(args.data / "train.npz")
    dev = selected_validation(records(args.data / "dev.npz"), args.dev_examples, args.seed)
    groups = defaultdict(list)
    for row in train:
        groups[row[2]].append(row)
    actions = sorted(groups)
    config = json.loads((args.adapter / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("This exporter supports standard bias-free LoRA only")
    scale = config["lora_alpha"] / config["r"]
    model, _tokenizer = load(args.model)
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), {
        "rank": config["r"], "scale": scale, "dropout": config.get("lora_dropout", 0.0),
        "keys": [f"self_attn.{name}" for name in config["target_modules"]],
    })
    source = load_file(str(args.adapter / "adapter_model.safetensors"))
    warm = peft_to_mlx(source)
    expected = dict(tree_flatten(model.trainable_parameters()))
    if set(warm) != set(expected) or any(warm[n].shape != expected[n].shape for n in warm):
        raise ValueError("MLX adapter layout does not match the original PEFT adapter")
    model.load_weights([(n, mx.array(a)) for n, a in warm.items()], strict=False)
    mx.eval(model.parameters())
    grad_checkpoint(model.layers[0])
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.0)
    loss_and_grad = nn.value_and_grad(model, causal_completion_loss)
    args.output.mkdir(exist_ok=True, parents=True)
    history, sampled = [], Counter()
    best_loss, best_step, stalled = math.inf, 0, 0

    def progress(status, step, **extra):
        atomic_json(args.output / "progress.json", {
            "status": status, "step": step, "max_steps": args.steps,
            "elapsed_seconds": time.perf_counter() - started,
            "best_eval_loss": best_loss if math.isfinite(best_loss) else None,
            "best_step": best_step, "active_memory_gib": mx.get_active_memory() / 1024**3,
            **extra,
        })

    def validate():
        model.eval()
        values = []
        for ids, offset, _action in dev:
            value = float(causal_completion_loss(model, mx.array(ids)[None, :], offset).item())
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite validation loss")
            values.append(value)
            mx.clear_cache()
        model.train()
        return sum(values) / len(values)

    step = 0
    progress("initial_validation", step)
    try:
        initial_loss = validate()
        best_loss = initial_loss
        save_adapter(model, args.output / "best", config)
        print(json.dumps({"initial_dev_loss": initial_loss, "train_examples": len(train),
                          "action_counts": dict(Counter(r[2] for r in train)),
                          "dev_actions": dict(Counter(r[2] for r in dev))}), flush=True)
        for step in range(1, args.steps + 1):
            action = rng.choice(actions)
            ids, offset, _ = rng.choice(groups[action])
            sampled[action] += 1
            loss, gradients = loss_and_grad(model, mx.array(ids)[None, :], offset)
            gradients, norm = optim.clip_grad_norm(gradients, max_norm=1.0)
            mx.eval(loss, norm, gradients)
            value, gradient_norm = float(loss.item()), float(norm.item())
            if not math.isfinite(value) or not math.isfinite(gradient_norm):
                raise FloatingPointError("Non-finite loss or gradient; adapter not updated")
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state)
            metrics = {"step": step, "action": action, "loss": value, "grad_norm": gradient_norm,
                       "tokens": len(ids), "completion_tokens": len(ids) - offset}
            if step % args.eval_every == 0 or step == args.steps:
                dev_loss = validate()
                metrics["dev_loss"] = dev_loss
                save_adapter(model, args.output / "latest", config)
                if dev_loss < best_loss:
                    best_loss, best_step, stalled = dev_loss, step, 0
                    save_adapter(model, args.output / "best", config)
                else:
                    stalled += 1
            history.append(metrics)
            progress("training", step, metrics=metrics)
            print(json.dumps(metrics), flush=True)
            mx.clear_cache()
            if args.patience and stalled >= args.patience:
                break
        for name in ["adapter_config.json", "adapter_model.safetensors"]:
            shutil.copy2(args.output / "best" / name, args.output / name)
        metadata = {
            "backend": "MLX Metal", "model": args.model, "warm_start_adapter": str(args.adapter),
            "steps": step, "planned_steps": args.steps, "best_step": best_step,
            "initial_dev_loss": initial_loss, "best_eval_loss": best_loss,
            "elapsed_seconds": time.perf_counter() - started, "seed": args.seed,
            "learning_rate": args.learning_rate, "sampling": "uniform action class, then uniform example",
            "eligible_examples": len(train), "eligible_action_counts": dict(Counter(r[2] for r in train)),
            "sampled_action_counts": dict(sampled), "dev_examples": len(dev),
            "dev_selection": "fixed round-robin stratified sample from dev only",
            "data_manifest": json.loads((args.data / "manifest.json").read_text()),
            "export": "PEFT; transposed LoRA matrices; scale = alpha/r; original frozen base",
            "adapter_sha256": hashlib.sha256((args.output / "adapter_model.safetensors").read_bytes()).hexdigest(),
            "history": history,
        }
        atomic_json(args.output / "training_run.json", metadata)
        atomic_json(args.manifest, metadata)
        progress("complete", step)
        print(json.dumps({k: v for k, v in metadata.items() if k not in {"history", "data_manifest"}}, indent=2), flush=True)
    except BaseException as exc:
        progress("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", step,
                 error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
