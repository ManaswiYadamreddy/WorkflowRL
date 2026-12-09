"""modeling.py with REAL transformers + PEFT on a tiny random Qwen2 model (built from a config: no download).

Skipped unless the train extra is installed:  uv run --extra train pytest -q tests/test_training_modeling.py
Checks the parts that depend on library APIs: LoRA wrapping, saving only the adapter, loading the SFT
adapter twice (policy + frozen reference), reference_mode switching, gradients only on the policy.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from workflowrl.training import modeling  # noqa: E402
from workflowrl.training.losses import grpo_token_loss  # noqa: E402


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    config = transformers.Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(config)
    path = tmp_path_factory.mktemp("tiny_base")
    model.save_pretrained(path)
    return str(path)


def lora_params(model, adapter):
    return [p for n, p in model.named_parameters() if f".{adapter}." in n and "lora_" in n]


def test_fresh_lora_equals_base_and_only_lora_trains(tiny_base):
    model = modeling.add_new_lora(modeling.load_base_model(tiny_base, "cpu"), r=4, alpha=8, dropout=0.0)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    ids = torch.randint(0, 128, (24,))
    mask = torch.ones(24, dtype=torch.long)
    model.train()
    pol = modeling.token_logprobs(model, ids, mask)
    with torch.no_grad(), modeling.reference_mode(model, None):
        ref = modeling.token_logprobs(model, ids, mask)
    assert torch.allclose(pol, ref, atol=1e-5)  # B = 0 at init: LoRA on == LoRA off


def test_sft_adapter_as_policy_and_frozen_reference(tiny_base, tmp_path):
    # make an "SFT adapter" with non-zero weights and save it (adapter files only)
    sft = modeling.add_new_lora(modeling.load_base_model(tiny_base, "cpu"), r=4, alpha=8, dropout=0.0)
    with torch.no_grad():
        for p in lora_params(sft, "default"):
            p.normal_(0, 0.5)
    modeling.save_adapter(sft, tmp_path / "sft")
    assert (tmp_path / "sft" / "adapter_config.json").exists()
    assert not (tmp_path / "sft" / "model.safetensors").exists()  # never the base weights
    assert modeling.lora_rank_of(tmp_path / "sft") == 4

    model = modeling.load_lora(modeling.load_base_model(tiny_base, "cpu"), tmp_path / "sft", trainable=True)
    modeling.add_reference_adapter(model, tmp_path / "sft")
    modeling.disable_dropout(model)
    params = modeling.trainable_parameters(model)
    assert params and all(any(p is q for q in lora_params(model, "default")) for p in params)

    ids = torch.randint(0, 128, (24,))
    mask = torch.ones(24, dtype=torch.long)
    model.train()
    with torch.no_grad(), modeling.reference_mode(model, modeling.REFERENCE_ADAPTER):
        ref = modeling.token_logprobs(model, ids, mask)
    with torch.no_grad(), modeling.reference_mode(model, None):
        base = modeling.token_logprobs(model, ids, mask)
    logp = modeling.token_logprobs(model, ids, mask)
    assert torch.allclose(logp, ref, atol=1e-5)  # policy starts AS the SFT model
    assert not torch.allclose(ref, base, atol=1e-3)  # and the reference is SFT, not the base model
    # after switching back, only the policy adapter is trainable and it gets gradients
    assert all(p.requires_grad for p in lora_params(model, "default"))
    assert not any(p.requires_grad for p in lora_params(model, "reference"))
    loss, _ = grpo_token_loss(logp, ref, advantage=1.0, beta=0.1)
    loss.mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora_params(model, "default"))
    assert all(p.grad is None for p in lora_params(model, "reference"))

    modeling.save_adapter(model, tmp_path / "policy")
    assert not (tmp_path / "policy" / "reference").exists()  # only the policy adapter is saved
