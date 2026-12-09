"""The loss math for SFT and GRPO, as small pure functions on tensors (easy to test, easy to read).

Notation (one trajectory = one conversation; t runs over the ASSISTANT tokens only):
    logp_t      log-probability of token t under the policy we are training (LoRA on). Has gradients.
    ref_logp_t  log-probability of the same token under the frozen reference model. No gradients.
    A           the trajectory's advantage (one number for the whole trajectory, from grpo.group_advantages).

SFT:   loss = mean_t( -logp_t )                              (= cross-entropy on the assistant tokens)
GRPO:  loss = mean_t( -A * ratio_t + beta * KL_t )           (ratio_t = 1 in value; see grpo_token_loss)

torch is imported inside the functions' module only; nothing else in the package needs it.
"""

import torch


def k3_kl(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Per-token estimate of KL(policy || reference), the "k3" estimator (Schulman, 2020; used by GRPO).

    With r = ref_p / p = exp(ref_logp - logp):   k3 = r - log(r) - 1   ( = (r - 1) - log r )

    Why this one: the exact KL needs the full distribution over the vocabulary at every position; we only
    have the probability of the token that was actually sampled. -log r alone ("k1") is unbiased but can be
    negative and is noisy. k3 is also unbiased (E_p[r] = 1, so E_p[r - 1] = 0), and it is ALWAYS >= 0
    because x - 1 >= log x. It is 0 exactly when the two models agree on that token.
    Gradients flow through `logp` only (ref_logp comes from a frozen model under no_grad).
    """
    log_ratio = ref_logp - logp
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_token_loss(logp: torch.Tensor, ref_logp: torch.Tensor, advantage: float,
                    beta: float, clip_eps: float = 0.2,
                    old_logp: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token GRPO loss for ONE trajectory. Returns (loss_per_token, kl_per_token); the caller sums
    them and divides by the number of assistant tokens in the whole batch ("token-mean").

    The PPO-style clipped objective, written out so its parts are visible:
        ratio_t = p_new(t) / p_old(t) = exp(logp_t - old_logp_t)
        objective_t = min(ratio_t * A, clip(ratio_t, 1 - eps, 1 + eps) * A)
        loss_t = -objective_t + beta * KL_t

    In this project old_logp = logp.detach(): we do exactly ONE optimizer step per batch of fresh rollouts
    ("fully on-policy", mu = 1). The rollouts were sampled from the current weights, so before the step the
    new and old policies are the same model: ratio_t has VALUE 1 and the clip never triggers. But its
    GRADIENT is still d ratio/d theta = d logp/d theta, so the loss reduces to the plain policy gradient
    -A * grad(logp_t). Clipping only matters when the same rollouts are reused for several steps (mu > 1);
    it is kept here so the code reads like the GRPO/PPO formula, and so mu > 1 would be a small change.

    Sign check (tested): if A > 0, minimizing the loss INCREASES logp of this trajectory's tokens
    (the model does more of what scored above its group's average); if A < 0 it decreases them.
    """
    if old_logp is None:
        old_logp = logp.detach()
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantage
    policy_term = -torch.minimum(unclipped, clipped)
    kl = k3_kl(logp, ref_logp)
    return policy_term + beta * kl, kl


def sft_token_loss(logp: torch.Tensor) -> torch.Tensor:
    """Per-token SFT loss: negative log-likelihood of each assistant token (cross-entropy)."""
    return -logp
