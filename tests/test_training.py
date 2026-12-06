"""Meaningful label/padding checks; skip when the optional ML stack is absent."""
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
from training.sft import CompletionDataset, PadCompletions


class ToyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"{m['role']}:" + m["content"] + ";" for m in messages)
        return text + ("assistant:" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def test_sft_masks_prompt_and_padding_but_trains_on_completion(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "hello"},
        {"role": "assistant", "content": "action"}]}) + "\n")
    dataset = CompletionDataset(path, ToyTokenizer(), max_length=1000)
    example = dataset[0]
    target_start = example["labels"].index(ord("a"))
    assert all(v == -100 for v in example["labels"][:target_start])
    assert example["labels"][target_start:] == example["input_ids"][target_start:]
    shorter = {k: v[:-2] for k, v in example.items()}
    batch = PadCompletions(0)([example, shorter])
    assert batch["labels"][1, -2:].tolist() == [-100, -100]
    assert batch["attention_mask"][1, -2:].tolist() == [0, 0]


def test_overlong_examples_are_rejected_instead_of_empty_target(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"messages": [{"role": "user", "content": "long prompt"},
        {"role": "assistant", "content": "action"}]}) + "\n")
    with pytest.raises(ValueError, match="No eligible"):
        CompletionDataset(path, ToyTokenizer(), max_length=3)
