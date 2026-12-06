"""Encode existing task-disjoint data once with the serving tokenizer for MLX."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from training.sft import CompletionDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/qwen-base")
    p.add_argument("--max-length", type=int, default=6144)
    p.add_argument("--output", type=Path, default=Path("data/processed-mlx"))
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    manifest = {"tokenizer": args.model, "max_length": args.max_length,
                "note": "Same token IDs and completion boundary as PyTorch SFT. No test data used.",
                "splits": {}}
    for split in ["train", "dev"]:
        source = Path(f"data/processed/{split}.jsonl")
        data = CompletionDataset(source, tokenizer, args.max_length)
        sequences = [np.asarray(e["input_ids"], dtype=np.int32) for e in data.examples]
        offsets = np.concatenate(([0], np.cumsum([len(s) for s in sequences])))
        prompts = np.asarray([next(i for i, v in enumerate(e["labels"]) if v != -100)
                              for e in data.examples], dtype=np.int32)
        dest = args.output / f"{split}.npz"
        np.savez_compressed(dest, tokens=np.concatenate(sequences), offsets=offsets,
                            prompts=prompts, actions=np.asarray(data.actions),
                            tasks=np.asarray(data.source_tasks))
        manifest["splits"][split] = {
            "examples": len(data), "skipped_long": data.skipped,
            "actions": dict(Counter(data.actions)), "tasks": sorted(set(data.source_tasks)),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "encoded_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
        print(split, manifest["splits"][split]["examples"], manifest["splits"][split]["actions"], flush=True)
    assert not (set(manifest["splits"]["train"]["tasks"]) & set(manifest["splits"]["dev"]["tasks"]))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    Path("artifacts/data_manifest_extended.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
