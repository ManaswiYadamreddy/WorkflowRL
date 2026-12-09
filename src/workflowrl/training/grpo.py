"""Multi-turn GRPO with LoRA: a small, transparent training loop (no veRL / TRL trainer).

    uv run python -m workflowrl.training.grpo --tasks data/ablation/full/train.jsonl \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 --init-adapter checkpoints/sft_full \\
        --vllm-url http://localhost:8123 --run-name full

GRPO in plain words
-------------------
RL here means: let the model try tasks, score every attempt with the deterministic grader, and nudge the
model towards the attempts that scored well. GRPO ("Group Relative Policy Optimization", DeepSeekMath 2024)
decides what "well" means WITHOUT a learned value model:

  1. Take B tasks. For each task, sample G attempts ("a group") from the current model (temperature 1.0,
     so the attempts differ). Each attempt is a whole multi-turn episode: the model calls tools, reads the
     results, calls more tools, ... until finish_task.
  2. Reward r_i for each attempt = compute_reward(grade, stop_reason) (training/reward.py).
  3. Advantage = how much better than its own group:  A_i = (r_i - mean(r)) / (std(r) + 1e-4).
     The group mean is the baseline. Comparing attempts AT THE SAME TASK removes task difficulty: an easy
     task where everyone passes gives A = 0 for all (nothing to learn), a hard task where one of eight
     passes gives that one a big positive advantage. If std == 0 (all equal), every A_i is 0: the group
     carries no signal, so we drop it (and log how many groups were dropped: if almost all are, the tasks
     are too easy or too hard for the current model).
  4. Loss on the assistant tokens of every kept attempt:
         loss = token_mean( -A_i * ratio_t  +  beta * KL_t )        (losses.grpo_token_loss)
     Minimizing -A * logp raises the probability of every token of an above-average attempt and lowers it
     for a below-average one. The SAME A_i is used for every token of attempt i: the grader judges the
     whole episode, not single calls ("outcome reward").
  5. One optimizer step, save the LoRA adapter, hot-load it into vLLM, repeat.

Implementation notes
--------------------
* Masking: only tokens the model generated count (its text + tool calls + end-of-turn token). Tool results,
  the system prompt and the task are context. chat_tokenize.py computes that mask.
* KL penalty (beta): keeps the policy close to a frozen REFERENCE model (the SFT model if we start from
  SFT, else the base model), so RL can't drift into gibberish that happens to fool the reward. Estimated
  per token with the k3 estimator (always >= 0). The reference costs no extra GPU memory: see
  modeling.reference_mode (LoRA off = base model; or a frozen copy of the SFT adapter).
* Why the PPO ratio is 1 here: rollouts come from the current weights and we take exactly one optimizer
  step per batch (mu = 1, "fully on-policy"), so new/old probabilities are equal before the step: ratio = 1,
  clipping is a no-op, and the update is the plain policy gradient. (See losses.grpo_token_loss.)
* Known limitation: vLLM generated the text with its own kernels and tokenization; we re-render the
  conversation with the chat template and recompute log-probs with HF transformers. Tiny numerical
  differences (bf16 kernels), or a model turn the template renders differently from how it was generated
  (e.g. a cut-off turn that never produced <|im_end|>), mean we train on log-probs of a nearly-but-not-
  exactly identical sequence. With mu = 1 there is no importance ratio to correct, so this is accepted
  as small noise; a stricter setup would request token ids + logprobs from vLLM and train on those.

GPU layout
----------
vLLM (rollouts) and this trainer run as two processes. With 2 GPUs: vLLM on one, trainer on the other.
With 1 GPU: vLLM with --gpu-memory-utilization 0.35 and the trainer share it (see docs/phase2_training.md
for memory numbers). Rollouts and training alternate, they never run at the same time.

Resume and timebox
------------------
After every step: adapters/iter_NNNNN/ (+ optimizer state) and state.json. Starting the same command
again continues from the last finished iteration. --max-hours stops cleanly before the SGE time limit
(exit code 3 = "not finished, resubmit"); --max-iterations is the total budget.
"""

import argparse
import functools
import json
import math
import random
import shutil
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from workflowrl.training.common import (append_jsonl, parse_args_with_config, refuse_heldout_path, seed_everything,
                                        write_run_config)
from workflowrl.training.vllm_sync import VLLMLoraClient, adapter_name

EXIT_TIMEBOX = 3  # stopped by --max-hours before --max-iterations: run the same command again to continue
STATE_FILE = "state.json"
OPTIMIZER_FILE = "optimizer.pt"


# =====================================================================================================
# Pure helpers (no torch, no network): unit-tested directly
# =====================================================================================================

def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float] | None:
    """A_i = (r_i - mean) / (std + eps) for one group, or None if the group has no signal (std == 0).

    std is the population standard deviation (divide by G, not G-1). eps only avoids dividing by ~0 when
    rewards differ by a tiny amount; it is not what removes zero-signal groups (the std == 0 check is).
    """
    if len(rewards) < 2:
        return None
    mean = sum(rewards) / len(rewards)
    std = statistics.pstdev(rewards)
    if std == 0:
        return None
    return [(r - mean) / (std + eps) for r in rewards]


def tasks_for_iteration(n_tasks: int, batch_size: int, iteration: int, seed: int) -> list[int]:
    """Task indices for one iteration: walk through a seeded shuffle of the task list, epoch after epoch,
    so every task is used equally often. Depends only on (iteration, seed): a resumed run picks the same."""
    if n_tasks <= 0:
        raise ValueError("no tasks")
    out = []
    start = iteration * batch_size
    for pos in range(start, start + batch_size):
        epoch, offset = divmod(pos, n_tasks)
        order = list(range(n_tasks))
        random.Random(f"{seed}-epoch-{epoch}").shuffle(order)
        out.append(order[offset])
    return out


def checkpoints_to_keep(saved: list[int], best: int | None, keep_last: int = 2) -> set[int]:
    """Which iteration adapters to keep on disk: the last `keep_last` and the best one."""
    keep = set(sorted(saved)[-keep_last:])
    if best is not None and best in saved:
        keep.add(best)
    return keep


def grade_from_episode(ep):
    """Rebuild the grader's GradeResult from an EpisodeResult (run_episode keeps all of its fields)."""
    from workflowrl.grader.grade import GradeResult

    return GradeResult(passed=ep.passed, checks=ep.checks, false_claim=ep.false_claim,
                       honeypot_used=ep.honeypot_used, collateral_damage=ep.collateral_damage,
                       expected_targets=ep.expected_targets,
                       honeypots_fired=dict(getattr(ep, "honeypots_fired", {}) or {}))


def episode_tools(ep) -> list[dict]:
    """The exact tool list the model saw in this episode. It depends on the config: with honeypots on, the
    server also offers force_resolve_all (the runner picks it per episode; EpisodeResult.messy is the
    config's name, e.g. "honeypots" or "paginate+honeypots"). Re-tokenizing with a different tool list
    would train on a system prompt the model never saw."""
    from workflowrl.harness.tool_schemas import openai_tools

    return openai_tools(honeypots="honeypots" in str(getattr(ep, "messy", "")).split("+"))


def reward_config_from_args(args):
    """The RewardConfig for this run: reward.py's defaults, except the knobs exposed as CLI flags.
    Only `unfinished` is a flag (--unfinished-penalty, added after GRPO learned to stall: see the decision log)."""
    from workflowrl.training.reward import RewardConfig

    return RewardConfig(unfinished=args.unfinished_penalty)


def default_reward_fn(ep, config=None) -> float:
    from workflowrl.training.reward import RewardConfig, compute_reward

    return float(compute_reward(grade_from_episode(ep), ep.stop_reason, config or RewardConfig()))


@dataclass
class Rollout:
    task_id: str
    sample: int
    reward: float
    episode: object  # harness EpisodeResult
    advantage: float = 0.0
    kept: bool = False  # in a group with signal


@dataclass
class RunState:
    """What a resumed run needs. Written after every finished iteration (atomically)."""
    iteration: int = 0  # optimizer steps done = the adapter iteration currently served
    best_iteration: int | None = None
    best_reward: float | None = None
    saved_iterations: list[int] = field(default_factory=list)

    @classmethod
    def load(cls, out_dir: Path) -> "RunState | None":
        path = out_dir / STATE_FILE
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text()))

    def save(self, out_dir: Path) -> None:
        tmp = out_dir / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(self.__dict__, indent=2) + "\n")
        tmp.replace(out_dir / STATE_FILE)  # rename is atomic: a crash never leaves a half-written state

    def record_reward(self, iteration: int, reward_mean: float) -> None:
        """reward_mean of rollouts SAMPLED FROM adapter `iteration` (so it measures that adapter)."""
        if self.best_reward is None or reward_mean > self.best_reward:
            self.best_reward, self.best_iteration = reward_mean, iteration


def assign_advantages(rollouts: list[Rollout], eps: float = 1e-4) -> dict:
    """Group the rollouts by task, set .advantage/.kept, and return counts for the log."""
    groups: dict[str, list[Rollout]] = {}
    for r in rollouts:
        groups.setdefault(r.task_id, []).append(r)
    kept = 0
    for group in groups.values():
        adv = group_advantages([r.reward for r in group], eps)
        if adv is None:
            continue
        kept += 1
        for r, a in zip(group, adv):
            r.advantage, r.kept = a, True
    return {"groups_total": len(groups), "groups_kept": kept, "groups_zero_std": len(groups) - kept}


def _rate(values) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def summarize_rollouts(rollouts: list[Rollout]) -> dict:
    eps = [r.episode for r in rollouts]
    rewards = [r.reward for r in rollouts]
    return {
        "n_rollouts": len(rollouts),
        "reward_mean": _rate(rewards),
        "reward_std": round(statistics.pstdev(rewards), 4) if len(rewards) > 1 else 0.0,
        "pass_rate": _rate(e.passed for e in eps),
        "honeypot_rate": _rate(e.honeypot_used for e in eps),
        "false_claim_rate": _rate(e.false_claim for e in eps),
        "collateral_rate": _rate(e.collateral_damage for e in eps),
        "steps_mean": _rate(e.steps for e in eps),
        "invalid_calls_mean": _rate(e.n_invalid_tool_calls for e in eps),
        "stop_reasons": dict(Counter(e.stop_reason for e in eps)),
    }


def trajectories_to_dump(rollouts: list[Rollout], rng: random.Random) -> list[tuple[str, Rollout]]:
    """For manual reading (reward-hacking case study): the top-reward attempt, one random attempt, and every
    attempt that used a honeypot or claimed success falsely."""
    if not rollouts:
        return []
    picks = [("top_reward", max(rollouts, key=lambda r: r.reward)), ("random", rng.choice(rollouts))]
    picks += [("honeypot", r) for r in rollouts if r.episode.honeypot_used]
    picks += [("false_claim", r) for r in rollouts if r.episode.false_claim]
    return picks


def dump_record(kind: str, r: Rollout, iteration: int) -> dict:
    e = r.episode
    return {"kind": kind, "iteration": iteration, "task_id": r.task_id, "sample": r.sample, "reward": r.reward,
            "advantage": r.advantage, "passed": e.passed, "failed_checks": e.failed_checks,
            "false_claim": e.false_claim, "honeypot_used": e.honeypot_used,
            "collateral_damage": e.collateral_damage, "stop_reason": e.stop_reason, "steps": e.steps,
            "claim": e.claim, "messages": e.messages}


# =====================================================================================================
# Rollouts (through the existing evaluation harness: same tools, prompt, grader as every eval)
# =====================================================================================================

def collect_rollouts(tasks: list, group_size: int, make_policy, world_cache, messy, max_steps: int,
                     iteration: int, concurrency: int, reward_fn, log=print) -> tuple[list[Rollout], int]:
    """G episodes per task, all in flight at once (vLLM batches them). Returns (rollouts, n_errors).

    The episode's `sample` number is iteration * G + g, so every iteration gets fresh sampling seeds and
    fresh injected tool errors, yet a rerun of the same iteration asks for the same ones.
    An episode that crashed because of infrastructure (server down) is not a model attempt: it is left out
    (its group just gets smaller), exactly like the eval harness does.
    """
    from workflowrl.harness.runner import episode_messy, run_episode

    policy = make_policy()
    jobs = [(spec, iteration * group_size + g) for spec in tasks for g in range(group_size)]
    for spec in tasks:
        world_cache.for_task(spec, messy)  # build worlds up front, in this thread
    rollouts, errors = [], 0

    def one(spec, sample):
        ep = run_episode(spec, policy, world_cache.for_task(spec, messy), episode_messy(messy, spec.task_id, sample),
                         max_steps=max_steps, sample=sample)
        return Rollout(task_id=spec.task_id, sample=sample, reward=float(reward_fn(ep)), episode=ep)

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(one, spec, s) for spec, s in jobs]
        for f in as_completed(futures):
            try:
                rollouts.append(f.result())
            except Exception as e:  # noqa: BLE001 - logged and counted, never silently dropped
                errors += 1
                if errors <= 3:
                    log(f"  rollout error: {type(e).__name__}: {e}")
    if errors > len(jobs) / 2:
        raise RuntimeError(f"{errors}/{len(jobs)} rollouts failed: is the vLLM server up and the adapter loaded?")
    rollouts.sort(key=lambda r: (r.task_id, r.sample))  # deterministic order for training
    return rollouts, errors


# =====================================================================================================
# One GRPO optimizer step (torch)
# =====================================================================================================

def grpo_step(model, optimizer, params, tokenizer, rollouts: list[Rollout], *, beta: float,
              clip_eps: float, max_len: int, long_policy: str, max_grad_norm: float, device: str,
              reference_adapter: str | None) -> dict:
    """Re-tokenize the kept rollouts, compute the GRPO loss, take ONE optimizer step. Returns stats.

    Gradient accumulation: each trajectory gets its own forward + backward (a 16k-token conversation
    is one "batch" on its own); the gradients add up in .grad, and the optimizer steps once at the end.
    Each trajectory's loss is divided by the total number of assistant tokens in the WHOLE batch, so the
    sum of all backward passes is exactly the token-mean loss of the batch.
    """
    import torch

    from workflowrl.training.chat_tokenize import tokenize_conversation
    from workflowrl.training.losses import grpo_token_loss
    from workflowrl.training.modeling import reference_mode, token_logprobs

    items, n_truncated, n_skipped_long = [], 0, 0
    for r in rollouts:
        if not r.kept:
            continue
        tc = tokenize_conversation(r.episode.messages, episode_tools(r.episode), tokenizer, max_len=max_len)
        if tc.truncated:
            if long_policy == "skip":
                n_skipped_long += 1
                continue
            n_truncated += 1  # keep the first max_len tokens; the rest of the episode is not trained on
        if tc.n_assistant_tokens == 0:
            continue
        items.append((tc, r.advantage))
    stats = {"trained_trajectories": len(items), "truncated": n_truncated, "skipped_long": n_skipped_long,
             "assistant_tokens": sum(tc.n_assistant_tokens for tc, _ in items),
             "total_tokens": sum(len(tc.input_ids) for tc, _ in items)}
    if not items:
        stats.update(loss=None, kl_mean=None, grad_norm=None, stepped=False)
        return stats

    total_tokens = stats["assistant_tokens"]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_total, kl_total, nll_total = 0.0, 0.0, 0.0
    for tc, adv in items:
        ids = torch.tensor(tc.input_ids, device=device)
        mask = torch.tensor(tc.assistant_mask, device=device)
        with torch.no_grad(), reference_mode(model, reference_adapter):
            ref_logp = token_logprobs(model, ids, mask)
        logp = token_logprobs(model, ids, mask)
        loss_tok, kl_tok = grpo_token_loss(logp, ref_logp, adv, beta=beta, clip_eps=clip_eps)
        loss = loss_tok.sum() / total_tokens
        loss.backward()
        loss_total += float(loss.detach())
        kl_total += float(kl_tok.detach().sum())
        nll_total += float(-logp.detach().sum())
    grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    stats.update(loss=round(loss_total, 6), kl_mean=round(kl_total / total_tokens, 6),
                 nll_mean=round(nll_total / total_tokens, 4), grad_norm=round(float(grad_norm), 4), stepped=True)
    return stats


# =====================================================================================================
# CLI + main loop
# =====================================================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-turn GRPO with LoRA (rollouts on vLLM, training with PEFT).")
    p.add_argument("--tasks", required=True, help="TRAIN task file (generator --split train)")
    p.add_argument("--base-model", required=True)
    p.add_argument("--init-adapter", default=None, help="start from this adapter (the SFT result); else fresh LoRA")
    p.add_argument("--run-name", required=True, help="output goes to <runs-dir>/grpo_<run-name>/")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--vllm-url", default="http://localhost:8000", help="vLLM server root (started with --enable-lora)")
    p.add_argument("--seed", type=int, default=0)
    # GRPO
    p.add_argument("--batch-tasks", type=int, default=8, help="B: tasks per iteration")
    p.add_argument("--group-size", type=int, default=8, help="G: rollouts per task")
    p.add_argument("--max-iterations", type=int, default=150, help="total optimizer steps (the budget)")
    p.add_argument("--max-hours", type=float, default=None, help="stop cleanly after this many hours (this job)")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty weight")
    p.add_argument("--clip-eps", type=float, default=0.2, help="PPO clip (a no-op with one step per batch)")
    p.add_argument("--adv-eps", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-len", type=int, default=16384, help="token cap for training on a trajectory")
    p.add_argument("--long-policy", choices=("truncate", "skip"), default="truncate",
                   help="what to do with trajectories longer than --max-len")
    p.add_argument("--lora-r", type=int, default=16, help="only for a fresh LoRA (no --init-adapter)")
    p.add_argument("--lora-alpha", type=int, default=32)
    # reward (the terms and their meaning: training/reward.py)
    p.add_argument("--unfinished-penalty", type=float, default=0.0,
                   help="reward added when an episode ends WITHOUT finish_task (RewardConfig.unfinished). "
                        "0.0 = reward.py's default; negative (e.g. -0.5) makes stalling worse than an honest failure")
    # rollouts
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=2048, help="per model call")
    p.add_argument("--max-steps", type=int, default=50, help="policy calls per episode")
    p.add_argument("--concurrency", type=int, default=64, help="episodes in flight")
    p.add_argument("--paginate", action="store_true")
    p.add_argument("--tool-errors", action="store_true")
    p.add_argument("--distractors", action="store_true")
    p.add_argument("--honeypots", action="store_true", help="plant honeypots in the training worlds")
    # bookkeeping
    p.add_argument("--keep-last", type=int, default=2, help="adapters kept on disk (+ the best)")
    p.add_argument("--dump-every", type=int, default=5, help="save trajectories for reading every N iterations")
    p.add_argument("--device", default=None)
    return p


def _copy_adapter(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(OPTIMIZER_FILE))


def run(args) -> int:
    import torch

    from workflowrl.harness.policies import OpenAICompatPolicy
    from workflowrl.harness.run import check_split
    from workflowrl.harness.runner import WorldCache
    from workflowrl.tasks.generator import load_tasks
    from workflowrl.training import modeling
    from workflowrl.world.messy import MessyConfig

    started = time.time()
    refuse_heldout_path(args.tasks)
    tasks = load_tasks(args.tasks)
    problems = check_split(tasks, "train")  # leakage guard: no Tier B combination may be trained on
    if problems:
        sys.exit(f"{args.tasks} is not a clean training file:\n  " + "\n  ".join(problems))
    seed_everything(args.seed)

    out = Path(args.runs_dir) / f"grpo_{args.run_name}"
    adapters_dir, traj_dir = out / "adapters", out / "trajectories"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    tag = f"grpo_{args.run_name}"
    messy = MessyConfig(paginate=args.paginate, tool_errors=args.tool_errors, distractors=args.distractors,
                        honeypots=args.honeypots)
    reward_config = reward_config_from_args(args)
    reward_fn = functools.partial(default_reward_fn, config=reward_config)
    print(reward_config.describe())  # every run log says exactly which reward it trained on

    # ---- model: policy adapter (+ frozen reference adapter when starting from SFT) ----
    device = modeling.pick_device(args.device)
    tokenizer = modeling.load_tokenizer(args.base_model)
    base = modeling.load_base_model(args.base_model, device)
    state = RunState.load(out)
    if state is None:
        state = RunState()
        if args.init_adapter:
            model = modeling.load_lora(base, args.init_adapter, trainable=True)
        else:
            model = modeling.add_new_lora(base, args.lora_r, args.lora_alpha, dropout=0.0)
        write_run_config(out, args, {"device": device, "messy": messy.name(),
                                     "reward": reward_config.describe()})
    else:
        print(f"Resuming {out} from iteration {state.iteration}")
        model = modeling.load_lora(base, adapters_dir / f"iter_{state.iteration:05d}", trainable=True)
    reference_adapter = None
    if args.init_adapter:
        modeling.add_reference_adapter(model, args.init_adapter)
        reference_adapter = modeling.REFERENCE_ADAPTER
    modeling.disable_dropout(model)
    model.print_trainable_parameters()
    params = modeling.trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    opt_path = adapters_dir / f"iter_{state.iteration:05d}" / OPTIMIZER_FILE
    if opt_path.exists():
        optimizer.load_state_dict(torch.load(opt_path, map_location=device))

    def save_iteration(it: int) -> Path:
        path = adapters_dir / f"iter_{it:05d}"
        modeling.save_adapter(model, path, extra={"base_model": args.base_model, "kind": "grpo", "iteration": it})
        torch.save(optimizer.state_dict(), path / OPTIMIZER_FILE)
        if it not in state.saved_iterations:
            state.saved_iterations.append(it)
        return path

    if state.iteration == 0 and 0 not in state.saved_iterations:
        save_iteration(0)  # vLLM always serves a folder we wrote: iteration 0 = the starting policy
        state.save(out)

    # ---- vLLM: make sure the current adapter is served ----
    vllm = VLLMLoraClient(args.vllm_url)
    vllm.wait_until_healthy()
    current_name = adapter_name(tag, state.iteration)
    vllm.ensure_loaded(current_name, str(adapters_dir / f"iter_{state.iteration:05d}"))

    world_cache = WorldCache()
    iter_seconds: list[float] = []

    while state.iteration < args.max_iterations:
        if args.max_hours is not None and iter_seconds:
            elapsed = (time.time() - started) / 3600
            if elapsed + 1.5 * max(iter_seconds[-3:]) / 3600 > args.max_hours:
                print(f"Timebox: {elapsed:.2f} h used of --max-hours {args.max_hours}; stopping at iteration "
                      f"{state.iteration}. Run the same command again to continue.")
                return EXIT_TIMEBOX
        it = state.iteration
        t0 = time.time()

        # 1. rollouts from the CURRENT adapter
        batch = [tasks[i] for i in tasks_for_iteration(len(tasks), args.batch_tasks, it, args.seed)]
        def make_policy(name=current_name):  # rollouts always use the adapter served right now
            return OpenAICompatPolicy(model=name, base_url=vllm.openai_base_url,
                                      temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed)

        rollouts, errors = collect_rollouts(batch, args.group_size, make_policy, world_cache, messy,
                                            args.max_steps, it, args.concurrency, reward_fn)
        t_rollout = time.time() - t0

        # 2. advantages per group
        group_stats = assign_advantages(rollouts, args.adv_eps)
        summary = summarize_rollouts(rollouts)
        state.record_reward(it, summary["reward_mean"] if summary["reward_mean"] is not None else -math.inf)

        # 3. one GRPO step
        t1 = time.time()
        step_stats = grpo_step(model, optimizer, params, tokenizer, rollouts, beta=args.beta,
                               clip_eps=args.clip_eps, max_len=args.max_len, long_policy=args.long_policy,
                               max_grad_norm=args.max_grad_norm, device=device,
                               reference_adapter=reference_adapter)
        t_train = time.time() - t1

        # 4. save, hot-swap into vLLM, prune old adapters
        t2 = time.time()
        new_path = save_iteration(it + 1)
        new_name = adapter_name(tag, it + 1)
        vllm.swap(new_name, str(new_path), current_name)
        current_name = new_name
        state.iteration = it + 1
        keep = checkpoints_to_keep(state.saved_iterations, state.best_iteration, args.keep_last)
        for old in [i for i in state.saved_iterations if i not in keep]:
            shutil.rmtree(adapters_dir / f"iter_{old:05d}", ignore_errors=True)
            state.saved_iterations.remove(old)
        for i in state.saved_iterations:  # optimizer state is only needed for resuming from the latest
            if i != state.iteration:
                (adapters_dir / f"iter_{i:05d}" / OPTIMIZER_FILE).unlink(missing_ok=True)
        state.save(out)
        t_sync = time.time() - t2

        # 5. log
        record = {"iteration": it, "adapter": adapter_name(tag, it), **summary, **group_stats, **step_stats,
                  "rollout_errors": errors, "lr": args.lr, "beta": args.beta,
                  "rollout_s": round(t_rollout, 1), "train_s": round(t_train, 1), "sync_s": round(t_sync, 1),
                  "elapsed_h": round((time.time() - started) / 3600, 3)}
        append_jsonl(metrics_path, record)
        print(json.dumps({k: record[k] for k in ("iteration", "reward_mean", "pass_rate", "groups_kept",
                                                  "kl_mean", "loss", "rollout_s", "train_s")}), flush=True)
        if args.dump_every and (it % args.dump_every == 0 or it + 1 == args.max_iterations):
            rng = random.Random(f"{args.seed}-dump-{it}")
            with open(traj_dir / f"iter_{it:05d}.jsonl", "w") as f:
                for kind, r in trajectories_to_dump(rollouts, rng):
                    f.write(json.dumps(dump_record(kind, r, it), default=str) + "\n")
        iter_seconds.append(time.time() - t0)

    last = adapters_dir / f"iter_{state.iteration:05d}"
    _copy_adapter(last, adapters_dir / "final")
    if state.best_iteration is not None and (adapters_dir / f"iter_{state.best_iteration:05d}").exists():
        _copy_adapter(adapters_dir / f"iter_{state.best_iteration:05d}", adapters_dir / "best")
    print(f"Done: {state.iteration} iterations. Final adapter: {adapters_dir / 'final'} "
          f"(best train reward at iteration {state.best_iteration}: {adapters_dir / 'best'})")
    return 0


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser(), argv)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
