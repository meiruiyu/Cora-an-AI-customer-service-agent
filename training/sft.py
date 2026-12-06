"""LoRA SFT with prompt masking; CPU, CUDA, and Apple MPS are supported."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed


class CompletionDataset(Dataset):
    def __init__(self, path, tokenizer, max_length, limit=None, seed=42):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        random.Random(seed).shuffle(rows)
        self.examples = []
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("data/processed/dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("models/cora-sft"))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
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
                                                torch_dtype=torch.float32, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                           target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    train = CompletionDataset(args.train, tokenizer, args.max_length, args.max_examples or None, args.seed)
    dev = CompletionDataset(args.dev, tokenizer, args.max_length, 32, args.seed)
    config = TrainingArguments(output_dir=str(args.output), use_cpu=args.device == "cpu",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, num_train_epochs=args.epochs, max_steps=args.max_steps,
        logging_steps=1, save_strategy="no", eval_strategy="no", report_to="none",
        label_names=["labels"],
        dataloader_pin_memory=False, seed=args.seed, optim="adamw_torch",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = Trainer(model=model, args=config, train_dataset=train, eval_dataset=dev,
                      data_collator=PadCompletions(tokenizer.pad_token_id), processing_class=tokenizer)
    started = time.perf_counter()
    result = trainer.train()
    # Preserve completed optimization before running potentially slow validation.
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metrics = trainer.evaluate()
    manifest = {"model": args.model, "revision_requested": args.revision,
                "model_commit": getattr(model.config, "_commit_hash", None),
                "device": str(trainer.args.device), "seed": args.seed,
                "train_examples": len(train), "train_skipped_long": train.skipped,
                "dev_examples": len(dev), "steps": trainer.state.global_step,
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
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/training_run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
