"""Optional DPO continuation of an SFT LoRA adapter; never required by the API."""
import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/qwen-base")
    p.add_argument("--adapter", default="models/cora-sft")
    p.add_argument("--data", type=Path, default=Path("data/processed/preferences.jsonl"))
    p.add_argument("--output", default="models/cora-dpo")
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = p.parse_args()
    if args.device == "cpu":
        os.environ["ACCELERATE_USE_CPU"] = "true"
    set_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    # Two adapters share a frozen base; the reference stays at the SFT checkpoint.
    model = PeftModel.from_pretrained(base, args.adapter, adapter_name="train", is_trainable=True)
    model.load_adapter(args.adapter, adapter_name="reference", is_trainable=False)
    model.set_adapter("train")
    records = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    dataset = Dataset.from_list([{k: r[k] for k in ["prompt", "chosen", "rejected"]} for r in records])
    config = DPOConfig(output_dir=args.output, use_cpu=args.device == "cpu", beta=0.1,
        model_adapter_name="train", ref_adapter_name="reference", max_steps=args.max_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=5e-6, max_length=8192, max_prompt_length=7600,
        logging_steps=1, report_to="none", save_strategy="no", dataloader_pin_memory=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = DPOTrainer(model=model, ref_model=None, args=config, processing_class=tokenizer,
                         train_dataset=dataset)
    result = trainer.train()
    # Peft saves a named adapter in <output>/train. Point CORA_ADAPTER there.
    model.save_pretrained(args.output, selected_adapters=["train"])
    tokenizer.save_pretrained(args.output)
    Path(args.output, "dpo_run.json").write_text(json.dumps({"metrics": result.metrics,
        "data": str(args.data), "labels": "synthetic policy-checker preferences",
        "inference_adapter": str(Path(args.output) / "train")}, indent=2) + "\n")


if __name__ == "__main__":
    main()
