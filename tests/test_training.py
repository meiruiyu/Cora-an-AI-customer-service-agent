"""Meaningful label/padding checks; skip when the optional ML stack is absent."""
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
from training.sft import (ActionBalancedTrainer, CompletionDataset, PadCompletions,
                          ProgressFile, completion_loss)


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


def test_balanced_sampler_gives_rare_actions_equal_total_weight():
    from types import SimpleNamespace
    class ActionDataset:
        actions = ["read"] * 99 + ["return"]
        def __len__(self):
            return len(self.actions)
    dataset = ActionDataset()
    trainer = SimpleNamespace(train_dataset=dataset, args=SimpleNamespace(seed=42))
    sampler = ActionBalancedTrainer._get_train_sampler(trainer)
    assert sampler.weights[:99].sum().item() == pytest.approx(sampler.weights[99].item())
    second = ActionBalancedTrainer._get_train_sampler(trainer)
    assert list(sampler) == list(second)


def test_training_progress_records_resumable_state(tmp_path):
    from types import SimpleNamespace
    progress = ProgressFile(tmp_path)
    state = SimpleNamespace(global_step=32, max_steps=256, best_metric=0.1)
    progress.write(state, "training", {"loss": 0.2})
    data = json.loads((tmp_path / "progress.json").read_text())
    assert data["step"] == 32 and data["max_steps"] == 256
    assert data["status"] == "training" and data["metrics"]["loss"] == 0.2
    assert not (tmp_path / "progress.json.tmp").exists()


def test_completion_only_logits_match_dense_loss_and_gradients():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(17)
    config = Qwen2Config(vocab_size=23, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         attention_dropout=0.0, use_cache=False)
    model = Qwen2ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 0, 0]])
    labels = ids.clone()
    labels[0, :4] = -100
    labels[1, :2] = -100
    labels[1, 5:] = -100
    inputs = {"input_ids": ids, "attention_mask": (ids != 0).long(), "labels": labels}
    dense = model(**inputs).loss
    dense.backward()
    gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    sparse, outputs = completion_loss(model, inputs)
    sparse.backward()
    torch.testing.assert_close(sparse, dense, rtol=1e-6, atol=1e-6)
    for name, p in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(p.grad, gradients[name], rtol=1e-5, atol=1e-6)
    assert outputs.logits.shape[1] < ids.shape[1]


def test_peft_mlx_conversion_preserves_matrix_updates():
    import numpy as np
    from training.adapter_io import mlx_to_peft, peft_to_mlx
    rng = np.random.default_rng(42)
    stem = "base_model.model.model.layers.0.self_attn.q_proj"
    source = {stem + ".lora_A.weight": rng.normal(size=(8, 24)).astype(np.float32),
              stem + ".lora_B.weight": rng.normal(size=(12, 8)).astype(np.float32)}
    native = peft_to_mlx(source)
    restored = mlx_to_peft(native)
    for name in source:
        np.testing.assert_array_equal(source[name], restored[name])
    x = rng.normal(size=(3, 24)).astype(np.float32)
    expected = 2 * (x @ source[stem + ".lora_A.weight"].T @ source[stem + ".lora_B.weight"].T)
    actual = 2 * (x @ native["model.layers.0.self_attn.q_proj.lora_a"] @
                  native["model.layers.0.self_attn.q_proj.lora_b"])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_nonfinite_gradient_aborts_training_progress(tmp_path):
    from types import SimpleNamespace
    progress = ProgressFile(tmp_path)
    state = SimpleNamespace(global_step=1, max_steps=256, best_metric=None)
    with pytest.raises(FloatingPointError):
        progress.on_log(None, state, None, {"loss": 0.1, "grad_norm": float("nan")})
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"
