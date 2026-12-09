"""Loss math with a tiny torch model (skipped when torch is not installed, e.g. the plain dev env).

Run them with:  uv run --extra train pytest -q tests/test_training_losses.py
"""

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from _training_fakes import FakeChatTokenizer, conversation  # noqa: E402
from workflowrl.training import grpo  # noqa: E402
from workflowrl.training.chat_tokenize import tokenize_conversation  # noqa: E402
from workflowrl.training.losses import grpo_token_loss, k3_kl, sft_token_loss  # noqa: E402
from workflowrl.training.modeling import reference_mode, token_logprobs  # noqa: E402

VOCAB = 1200  # the fake tokenizer's ids are < 1200


class TinyDecoder(torch.nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.emb = torch.nn.Embedding(VOCAB, dim)
        self.mix = torch.nn.Linear(dim, dim)
        self.lora_delta = torch.nn.Linear(dim, dim, bias=False)  # plays the role of a LoRA adapter
        torch.nn.init.zeros_(self.lora_delta.weight)
        self.adapter_on = True

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        h = torch.cumsum(h, dim=1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)  # causal: mean of the prefix
        out = torch.tanh(self.mix(h))
        if self.adapter_on:
            out = out + self.lora_delta(out)
        return SimpleNamespace(last_hidden_state=out)


class TinyLM(torch.nn.Module):
    """Has the same hooks the real code uses: get_decoder, get_output_embeddings, disable_adapter."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.decoder = TinyDecoder()
        self.head = torch.nn.Linear(16, VOCAB, bias=False)
        for p in list(self.decoder.emb.parameters()) + list(self.decoder.mix.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)  # frozen "base model"; only lora_delta trains

    def get_decoder(self):
        return self.decoder

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.head(self.decoder(input_ids).last_hidden_state))

    @contextlib.contextmanager
    def disable_adapter(self):
        self.decoder.adapter_on = False
        try:
            yield
        finally:
            self.decoder.adapter_on = True


def test_k3_is_zero_when_equal_and_positive_otherwise():
    lp = torch.tensor([-1.0, -2.0, -0.5])
    assert torch.allclose(k3_kl(lp, lp), torch.zeros(3))
    assert (k3_kl(lp, lp + torch.tensor([0.3, -0.7, 1.0])) > 0).all()


def test_k3_is_unbiased_estimate_of_kl():
    p = torch.tensor([0.7, 0.2, 0.1])
    q = torch.tensor([0.5, 0.3, 0.2])
    exact = float((p * (p / q).log()).sum())  # KL(p || q)
    expected_k3 = float((p * k3_kl(p.log(), q.log())).sum())  # E_{x~p}[k3]
    assert expected_k3 == pytest.approx(exact, rel=1e-5)


def test_ratio_is_one_on_policy_so_clipping_is_a_no_op():
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss, _ = grpo_token_loss(logp, logp.detach(), advantage=2.0, beta=0.0)
    assert torch.allclose(loss, torch.tensor([-2.0, -2.0]))  # -A * ratio with ratio == 1
    loss.sum().backward()
    assert torch.allclose(logp.grad, torch.tensor([-2.0, -2.0]))  # = -A * d logp: plain policy gradient


def test_chunked_logprobs_match_full_logits():
    model = TinyLM()
    ids = torch.randint(0, VOCAB, (40,))
    mask = (torch.arange(40) % 3 == 0).long()
    fast = token_logprobs(model, ids, mask, chunk_size=4)
    logits = model(ids.unsqueeze(0)).logits[0]
    pos = torch.nonzero(mask[1:]).squeeze(-1) + 1
    slow = torch.log_softmax(logits[pos - 1], -1).gather(-1, ids[pos].unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(fast, slow, atol=1e-5)


@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_loss_sign_positive_advantage_raises_logprob(advantage):
    model = TinyLM()
    ids = torch.randint(0, VOCAB, (30,))
    mask = torch.ones(30, dtype=torch.long)
    opt = torch.optim.SGD([model.decoder.lora_delta.weight], lr=0.5)
    before = token_logprobs(model, ids, mask).sum().item()
    for _ in range(3):
        opt.zero_grad()
        with torch.no_grad(), model.disable_adapter():
            ref = token_logprobs(model, ids, mask)
        logp = token_logprobs(model, ids, mask)
        loss, _ = grpo_token_loss(logp, ref, advantage, beta=0.0)
        loss.mean().backward()
        opt.step()
    after = token_logprobs(model, ids, mask).sum().item()
    assert (after > before) if advantage > 0 else (after < before)


def test_reference_mode_disables_adapter_and_kl_starts_at_zero():
    model = TinyLM()
    ids = torch.randint(0, VOCAB, (20,))
    mask = torch.ones(20, dtype=torch.long)
    with torch.no_grad():
        model.decoder.lora_delta.weight.fill_(0.3)
        with reference_mode(model, None):
            ref = token_logprobs(model, ids, mask)
        pol = token_logprobs(model, ids, mask)
    assert not torch.allclose(ref, pol)  # adapter on vs off differ
    assert model.decoder.adapter_on  # restored after the block
    with torch.no_grad():
        model.decoder.lora_delta.weight.zero_()  # fresh LoRA (B = 0): policy == reference, so KL == 0
        with reference_mode(model, None):
            ref = token_logprobs(model, ids, mask)
        assert torch.allclose(k3_kl(token_logprobs(model, ids, mask), ref), torch.zeros_like(ref))


def test_sft_loss_is_negative_logprob():
    lp = torch.tensor([-0.1, -2.0])
    assert torch.allclose(sft_token_loss(lp), torch.tensor([0.1, 2.0]))


def test_grpo_step_end_to_end_with_fakes():
    model = TinyLM()
    tok = FakeChatTokenizer()
    params = [model.decoder.lora_delta.weight]
    opt = torch.optim.SGD(params, lr=0.1)
    msgs = conversation()

    def r(task, sample, reward):
        return grpo.Rollout(task, sample, reward, SimpleNamespace(messages=msgs, messy="clean"))

    rollouts = [r("a", 0, 1.0), r("a", 1, 0.0), r("b", 0, 1.0), r("b", 1, 1.0)]
    grpo.assign_advantages(rollouts)
    stats = grpo.grpo_step(model, opt, params, tok, rollouts, beta=0.04, clip_eps=0.2, max_len=200_000,
                           long_policy="truncate", max_grad_norm=1.0, device="cpu", reference_adapter=None)
    tc = tokenize_conversation(msgs, grpo.episode_tools(SimpleNamespace(messy="clean")), tok)
    assert stats["stepped"] and stats["trained_trajectories"] == 2  # group b had no signal
    assert stats["assistant_tokens"] == 2 * tc.n_assistant_tokens
    assert stats["kl_mean"] == pytest.approx(0.0, abs=1e-6)  # policy == reference before the step
    # identical conversations with A = +1 and -1 cancel exactly: the gradient (and the step) is zero
    assert stats["grad_norm"] == pytest.approx(0.0, abs=1e-6)

    skipped = grpo.grpo_step(model, opt, params, tok, rollouts, beta=0.04, clip_eps=0.2, max_len=50,
                             long_policy="skip", max_grad_norm=1.0, device="cpu", reference_adapter=None)
    assert skipped["skipped_long"] == 2 and not skipped["stepped"]
