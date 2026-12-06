"""LoRA SFT with prompt masking; CPU, CUDA, and Apple MPS are supported."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback,
                          Trainer, TrainerCallback, TrainingArguments, set_seed)


class CompletionDataset(Dataset):
    def __init__(self, path, tokenizer, max_length, limit=None, seed=42):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        random.Random(seed).shuffle(rows)
        self.examples = []
        self.actions = []
        self.source_tasks = []
        self.skipped = 0
        for row in rows:
            messages = row["messages"]
            prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            p = tokenizer.encode(prefix, add_special_tokens=False)
            f = tokenizer.encode(full, add_special_tokens=False)
            # Do not truncate away the target or silently train on an empty target.
            if len(f) > max_length or len(f) <= len(p) or f[:len(p)] != p:
                self.skipped += 1
                continue
            self.examples.append({"input_ids": f, "attention_mask": [1] * len(f),
                                  "labels": [-100] * len(p) + f[len(p):]})
            action = row.get("action")
            if not action:
                try:
                    action = json.loads(messages[-1]["content"]).get("action", "unknown")
                except (ValueError, AttributeError):
                    action = "unknown"
            self.actions.append(action)
            self.source_tasks.append(str(row.get("task_id", "unknown")))
            if limit and len(self.examples) >= limit:
                break
        if not self.examples:
            raise ValueError("No eligible examples; increase --max-length or prepare data first.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class PadCompletions:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, examples):
        length = max(len(x["input_ids"]) for x in examples)
        result = {}
        for key, pad in [("input_ids", self.pad_id), ("attention_mask", 0), ("labels", -100)]:
            result[key] = torch.tensor([x[key] + [pad] * (length - len(x[key])) for x in examples])
        return result


def completion_loss(model, inputs, num_items_in_batch=None):
    """The same shifted masked CE, without prompt-token vocabulary projections.

    Qwen supports selecting logits positions. Computing the 152k-way head for
    every ignored prompt token otherwise dominates memory on a laptop.
    """
    labels = inputs["labels"]
    active = (labels[:, 1:].detach().cpu() != -100).any(dim=0)
    positions = active.nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        raise ValueError("Batch contains no completion labels")
    first_position = int(positions[0])
    model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    # A contiguous suffix also works with MPS float16 backward, where tensor
    # index scatter gradients are unsupported in the pinned PyTorch release.
    outputs = model(**model_inputs, logits_to_keep=labels.shape[1] - first_position)
    logits = outputs.logits[:, :-1, :]
    targets = labels[:, first_position + 1:]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                             targets.reshape(-1), ignore_index=-100, reduction=reduction)
    if num_items_in_batch is not None:
        loss = loss / torch.as_tensor(num_items_in_batch, device=loss.device)
    return loss, outputs


class CompletionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = completion_loss(model, inputs, num_items_in_batch)
        return (loss, outputs) if return_outputs else loss


class ActionBalancedTrainer(CompletionTrainer):
    """Uniform action-class sampling, using train labels only, on a single device."""
    def _get_train_sampler(self):
        counts = Counter(self.train_dataset.actions)
        weights = [1.0 / counts[action] for action in self.train_dataset.actions]
        return WeightedRandomSampler(weights, len(weights), replacement=True,
            generator=torch.Generator().manual_seed(self.args.seed))


class ProgressFile(TrainerCallback):
    def __init__(self, output):
        self.path = Path(output) / "progress.json"
        self.started = time.perf_counter()

    def write(self, state, status="training", logs=None):
        data = {"status": status, "step": state.global_step, "max_steps": state.max_steps,
                "elapsed_seconds": time.perf_counter() - self.started,
                "best_eval_loss": state.best_metric, "metrics": logs or {}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(self.path)

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key, value in (logs or {}).items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                self.write(state, "failed", {"error": f"Non-finite {key}"})
                raise FloatingPointError(f"Non-finite training metric: {key}")
        self.write(state, logs=logs)

    def on_train_begin(self, args, state, control, **kwargs):
        self.write(state)

    def on_train_end(self, args, state, control, **kwargs):
        self.write(state, "training_finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--adapter", type=Path, help="Warm-start an existing LoRA adapter")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("data/processed/dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("models/cora-sft"))
    parser.add_argument("--run-manifest", type=Path, default=Path("artifacts/training_run.json"))
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--sampling", choices=["uniform", "balanced"], default="uniform")
    parser.add_argument("--eval-examples", type=int, default=32)
    parser.add_argument("--eval-steps", type=int, default=0)
    parser.add_argument("--checkpoint-steps", type=int, default=50)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cpu" and args.dtype == "float16":
        parser.error("Use float32 for CPU training; float16 is for MPS/CUDA.")
    if args.sampling == "balanced" and int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("Balanced sampling currently supports one training device.")
    if args.eval_steps < 0 or args.checkpoint_steps < 1 or args.eval_examples < 1:
        parser.error("Evaluation/checkpoint settings must be positive (eval-steps may be 0).")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    # Explicitly prevent Trainer from selecting MPS/CUDA when CPU was requested.
    if args.device == "cpu":
        os.environ["ACCELERATE_USE_CPU"] = "true"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                                                torch_dtype=getattr(torch, args.dtype), attn_implementation="sdpa")
    model.config.use_cache = False
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                               target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    train = CompletionDataset(args.train, tokenizer, args.max_length, args.max_examples or None, args.seed)
    dev = CompletionDataset(args.dev, tokenizer, args.max_length, args.eval_examples, args.seed)
    print(json.dumps({"eligible_train_examples": len(train), "skipped_long": train.skipped,
                      "action_counts": dict(Counter(train.actions)), "sampling": args.sampling,
                      "dtype": args.dtype, "device_requested": args.device}), flush=True)
    config = TrainingArguments(output_dir=str(args.output), use_cpu=args.device == "cpu",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, num_train_epochs=args.epochs, max_steps=args.max_steps,
        logging_steps=1, save_strategy="steps", save_steps=args.eval_steps or args.checkpoint_steps,
        save_total_limit=2, eval_strategy="steps" if args.eval_steps else "no",
        eval_steps=args.eval_steps or None, load_best_model_at_end=bool(args.eval_steps),
        metric_for_best_model="eval_loss", greater_is_better=False, report_to="none",
        label_names=["labels"],
        dataloader_pin_memory=False, seed=args.seed, optim="adamw_torch",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    progress = ProgressFile(args.output)
    callbacks = [progress]
    if args.early_stopping_patience:
        if not args.eval_steps:
            parser.error("Early stopping requires --eval-steps.")
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience))
    trainer_cls = ActionBalancedTrainer if args.sampling == "balanced" else CompletionTrainer
    trainer = trainer_cls(model=model, args=config, train_dataset=train, eval_dataset=dev,
                      data_collator=PadCompletions(tokenizer.pad_token_id), processing_class=tokenizer,
                      callbacks=callbacks)
    if trainer.args.device.type != args.device:
        raise RuntimeError(f"Requested {args.device}, but Trainer selected {trainer.args.device}")
    started = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint)
                               if args.resume_from_checkpoint else None)
    except BaseException as exc:
        progress.write(trainer.state, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       {"error_type": type(exc).__name__})
        raise
    # Preserve completed optimization before running potentially slow validation.
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metrics = trainer.evaluate()
    manifest = {"model": args.model, "revision_requested": args.revision,
                "model_commit": getattr(model.config, "_commit_hash", None),
                "device": str(trainer.args.device), "seed": args.seed,
                "train_examples": len(train), "train_skipped_long": train.skipped,
                "eligible_action_counts": dict(Counter(train.actions)), "sampling": args.sampling,
                "loss_implementation": "exact masked shifted CE with completion-only vocabulary projections",
                "dev_examples": len(dev), "steps": trainer.state.global_step,
                "best_checkpoint": trainer.state.best_model_checkpoint,
                "best_eval_loss": trainer.state.best_metric,
                "elapsed_seconds": time.perf_counter() - started,
                "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                "dev_sha256": hashlib.sha256(args.dev.read_bytes()).hexdigest(),
                "train_metrics": result.metrics, "dev_metrics": metrics,
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "note": "Short runs validate the pipeline; they do not establish model quality."}
    download_manifest = Path(args.model) / "cora_download.json"
    if download_manifest.exists():
        manifest["local_model_manifest"] = json.loads(download_manifest.read_text())
    (args.output / "training_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    args.run_manifest.parent.mkdir(exist_ok=True, parents=True)
    args.run_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    progress.write(trainer.state, "complete", metrics)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
