"""Model plumbing shared by sft.py and grpo.py: load the base model, add/load LoRA, compute per-token
log-probabilities, save adapters.

Needs the `train` extra (torch, transformers, peft):  uv sync --extra train
Everything heavy is imported inside functions, so `import workflowrl.training.modeling` is cheap.

LoRA in one paragraph
---------------------
A weight matrix W (d_out x d_in) of the base model stays FROZEN. LoRA adds a trainable low-rank update:
    W' = W + (alpha / r) * B @ A        A: r x d_in,  B: d_out x r,  r small (16 here)
B starts at zero, so at step 0 the model is exactly the base model. Only A and B are trained: for a ~4B
model with r = 16 on all attention + MLP projections that is ~30M parameters (<1%), so the optimizer state
is small, the saved "adapter" is ~100 MB instead of 8 GB, and vLLM can hot-swap adapters at runtime.
`r` (rank) limits how much the update can express; `alpha / r` scales it (alpha = 2r is a common choice).
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

# Qwen2/Qwen3 module names: attention (q, k, v, o) and MLP (gate, up, down) projections in every layer.
DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

POLICY_ADAPTER = "default"  # PEFT's name for the adapter we train
REFERENCE_ADAPTER = "reference"  # frozen copy of the starting adapter (GRPO from an SFT checkpoint)


def pick_device(requested: str | None = None) -> str:
    import torch

    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(base_model: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(base_model: str, device: str, gradient_checkpointing: bool = True):
    """The base model in bf16 on `device`, ready for LoRA training.

    Gradient checkpointing: during the forward pass, normally every layer's intermediate activations are
    kept for the backward pass. With 16k-token conversations that is tens of GB. Checkpointing keeps only
    each layer's input and recomputes the inside during backward: ~30% more compute, far less memory.
    use_reentrant=False is the variant that works with frozen base weights + LoRA without extra hooks.
    """
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    model.config.use_cache = False  # the KV cache is for generation; in training it only wastes memory
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def add_new_lora(model, r: int, alpha: int, dropout: float, target_modules=DEFAULT_TARGET_MODULES):
    """Wrap the base model with a fresh, trainable LoRA adapter (B = 0, so it starts as the base model)."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(target_modules),
                        bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def load_lora(model, adapter_dir: str | Path, trainable: bool):
    """Wrap the base model with a saved adapter (e.g. the SFT result) as the policy adapter."""
    from peft import PeftModel

    return PeftModel.from_pretrained(model, str(adapter_dir), adapter_name=POLICY_ADAPTER, is_trainable=trainable)


def add_reference_adapter(peft_model, adapter_dir: str | Path) -> None:
    """Load a second, FROZEN copy of an adapter, used only to compute reference log-probs (GRPO from SFT)."""
    peft_model.load_adapter(str(adapter_dir), adapter_name=REFERENCE_ADAPTER, is_trainable=False)
    peft_model.set_adapter(POLICY_ADAPTER)  # loading does not activate it; make sure the policy is active


def disable_dropout(model) -> None:
    """Set every dropout probability to 0 (used by GRPO). With dropout on, the log-probs we train on would be
    those of a randomly thinned network, not of the policy that generated the rollouts. (We can't simply
    call model.eval(): gradient checkpointing only runs in training mode.)"""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def trainable_parameters(model) -> list:
    return [p for p in model.parameters() if p.requires_grad]


@contextlib.contextmanager
def reference_mode(peft_model, reference_adapter: str | None):
    """Run the block with the REFERENCE model instead of the policy, using the same weights in memory.

    - GRPO from the base model (no SFT): the reference is the base model itself. `disable_adapter()`
      temporarily switches every LoRA layer off, so the forward pass is exactly the frozen base model.
      That is the trick: one copy of the 8 GB weights serves as both policy (LoRA on) and reference
      (LoRA off), instead of loading a second model.
    - GRPO from an SFT adapter: the reference should be the SFT model (we want to stay close to where RL
      started, not to the prompted base model). The SFT adapter is loaded a second time as a frozen
      adapter named "reference", and we switch the active adapter to it for the block.
    Always use under torch.no_grad(): the reference is never trained.
    """
    if reference_adapter is None:
        with peft_model.disable_adapter():
            yield
        return
    peft_model.set_adapter(reference_adapter, inference_mode=True)
    try:
        yield
    finally:
        # set_adapter(name) makes `name` active and trainable again; the reference stays frozen.
        peft_model.set_adapter(POLICY_ADAPTER)
        peft_model.set_requires_grad(reference_adapter, requires_grad=False)


def _decoder_and_head(model):
    """(transformer body, lm_head) of a causal LM, also when wrapped by PEFT; None if not available."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(inner, "get_decoder") and hasattr(inner, "get_output_embeddings"):
        decoder, head = inner.get_decoder(), inner.get_output_embeddings()
        if decoder is not None and head is not None:
            return decoder, head
    return None


def token_logprobs(model, input_ids, target_mask, chunk_size: int = 1024):
    """log p(token_t | tokens_<t) for every position t where target_mask[t] == 1, as a 1-D tensor.

    input_ids: 1-D LongTensor (one conversation). target_mask: 1-D 0/1 tensor, same length.

    Memory: the usual `model(input_ids).logits` is a (seq_len x vocab) matrix; for 16k tokens and Qwen's
    151k-word vocabulary that is ~10 GB in float32. But we only need log-probs at the assistant tokens
    (usually a small fraction: most of the text is tool results). So we run the transformer body once,
    pick the hidden states that PREDICT assistant tokens (position t-1 predicts token t), and apply the
    output layer (lm_head) to those rows only, in chunks.
    """
    import torch

    ids = input_ids.unsqueeze(0)
    targets_at = torch.nonzero(target_mask[1:].bool(), as_tuple=False).squeeze(-1) + 1  # token positions >= 1
    parts = _decoder_and_head(model)
    if parts is None:  # fallback: full logits (fine for small models)
        logits = model(input_ids=ids).logits[0]
        logp = torch.log_softmax(logits[targets_at - 1].float(), dim=-1)
        return logp.gather(-1, input_ids[targets_at].unsqueeze(-1)).squeeze(-1)
    decoder, head = parts
    hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]  # (seq_len, hidden_size)
    out = []
    for start in range(0, targets_at.numel(), chunk_size):
        pos = targets_at[start: start + chunk_size]
        logits = head(hidden[pos - 1]).float()  # (chunk, vocab)
        logp = torch.log_softmax(logits, dim=-1)
        out.append(logp.gather(-1, input_ids[pos].unsqueeze(-1)).squeeze(-1))
    if not out:
        return hidden.new_zeros(0, dtype=torch.float32)
    return torch.cat(out)


def save_adapter(peft_model, out_dir: str | Path, tokenizer=None, extra: dict | None = None) -> Path:
    """Save ONLY the policy adapter (a few hundred MB at most), never the 8 GB base model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir), selected_adapters=[POLICY_ADAPTER])
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out_dir))
    if extra:
        (out_dir / "workflowrl_adapter.json").write_text(json.dumps(extra, indent=2) + "\n")
    return out_dir


def lora_rank_of(adapter_dir: str | Path) -> int | None:
    """The r stored in a saved adapter's adapter_config.json (vLLM's --max-lora-rank must be >= this)."""
    path = Path(adapter_dir) / "adapter_config.json"
    if not path.exists():
        return None
    return json.loads(path.read_text()).get("r")
