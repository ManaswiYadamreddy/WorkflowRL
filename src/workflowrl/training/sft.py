"""Supervised fine-tuning (SFT) with LoRA on grader-correct conversations.

    uv run python -m workflowrl.training.sft --data data/sft/full.jsonl \\
        --base-model Qwen/Qwen3-4B-Instruct-2507 --out checkpoints/sft_full --seed 0

What SFT does: show the model complete, correct conversations (system prompt, task, its tool calls, the
tool results, ..., finish_task) and train it to give the same assistant turns, token by token. The loss is
the cross-entropy on the ASSISTANT tokens only (chat_tokenize.py builds that mask); the model reads the
tool results but is not trained to produce them.

Why a short custom loop instead of HF Trainer / TRL's SFTTrainer: the whole recipe fits on one screen,
it shares the exact masking and log-prob code with GRPO (so "what is trained on" is defined once), and
there is nothing hidden (no automatic packing, label shifting or loss averaging to look up).

Recipe (defaults): LoRA r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down; bf16; gradient checkpointing;
one conversation per forward pass (batch 1, no packing) and gradient accumulation of 16 conversations per
optimizer step; AdamW lr 1e-4 with warmup + cosine decay; 2 epochs; conversations longer than --max-len
tokens are skipped (a cut-off demonstration would end mid-task). Loss normalization: the summed token NLL of
the 16 conversations divided by their total number of assistant tokens ("token mean", like GRPO below).

5% of the TASKS (not conversations: all samples of a task stay together) are held out to measure eval loss
after every epoch, so over-fitting shows up as eval loss going up while train loss keeps going down.

Output (small on purpose; the project disk is near its quota): <out>/adapter_model.safetensors +
adapter_config.json (the LoRA weights only), the tokenizer files, run_config.json, metrics.jsonl.
"""

import argparse
import hashlib
import math
import random
import sys
import time
from pathlib import Path

from workflowrl.training.chat_tokenize import tokenize_conversation
from workflowrl.training.common import (append_jsonl, heldout_combo_rows, parse_args_with_config, read_jsonl,
                                        refuse_heldout_path, seed_everything, write_run_config)


def is_eval_task(task_id: str, eval_fraction: float) -> bool:
    """Deterministic train/eval split by task id (a hash, so it doesn't depend on the file order)."""
    h = int(hashlib.sha256(str(task_id).encode()).hexdigest()[:8], 16)
    return h / 2**32 < eval_fraction


def accumulation_windows(n_examples: int, grad_accum: int) -> list[range]:
    """Indices grouped into optimizer steps: [0..15], [16..31], ... (the last one may be shorter)."""
    return [range(i, min(i + grad_accum, n_examples)) for i in range(0, n_examples, grad_accum)]


def tokenize_rows(rows: list[dict], tokenizer, max_len: int, log=print) -> list:
    out, too_long, no_assistant = [], 0, 0
    for row in rows:
        tc = tokenize_conversation(row["messages"], row.get("tools"), tokenizer, max_len=max_len)
        if tc.truncated:
            too_long += 1
            continue
        if tc.n_assistant_tokens == 0:
            no_assistant += 1
            continue
        out.append(tc)
    log(f"tokenized {len(out)} conversations; skipped {too_long} longer than {max_len} tokens, "
        f"{no_assistant} without assistant tokens")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LoRA SFT on WorkflowRL conversations (assistant tokens only).")
    p.add_argument("--data", required=True, help="SFT JSONL from workflowrl.training.sft_data")
    p.add_argument("--base-model", required=True, help="Hugging Face id, e.g. Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--out", required=True, help="output folder for the adapter")
    p.add_argument("--init-adapter", default=None,
                   help="start from this saved adapter instead of a fresh LoRA (rejection-sampling baseline)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16, help="conversations per optimizer step")
    p.add_argument("--max-len", type=int, default=20480, help="skip conversations longer than this (tokens)")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--eval-fraction", type=float, default=0.05, help="fraction of TASKS held out for eval loss")
    p.add_argument("--limit", type=int, default=None, help="use only the first N rows (smoke tests)")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps (smoke tests)")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--log-every", type=int, default=1, help="optimizer steps between log lines")
    return p


def evaluate(model, examples, device) -> float:
    """Token-weighted mean NLL on the eval conversations (no gradients, no dropout)."""
    import torch

    from workflowrl.training.modeling import token_logprobs

    if not examples:
        return float("nan")
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ex in examples:
            ids = torch.tensor(ex.input_ids, device=device)
            mask = torch.tensor(ex.assistant_mask, device=device)
            logp = token_logprobs(model, ids, mask)
            total += float(-logp.sum())
            count += logp.numel()
    model.train()
    return total / max(count, 1)


def main(argv: list[str] | None = None) -> None:
    args = parse_args_with_config(build_parser(), argv)
    import torch
    from transformers import get_cosine_schedule_with_warmup

    from workflowrl.training import modeling
    from workflowrl.training.losses import sft_token_loss

    refuse_heldout_path(args.data)
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    leaked = heldout_combo_rows(rows)
    if leaked:
        sys.exit(f"{len(leaked)} SFT rows use held-out (Tier B) combinations, e.g. {leaked[:5]}. Refusing to train.")
    train_rows = [r for r in rows if not is_eval_task(r.get("task_id", ""), args.eval_fraction)]
    eval_rows = [r for r in rows if is_eval_task(r.get("task_id", ""), args.eval_fraction)]
    print(f"{len(rows)} rows: {len(train_rows)} train, {len(eval_rows)} eval (by task id)")

    tokenizer = modeling.load_tokenizer(args.base_model)
    train = tokenize_rows(train_rows, tokenizer, args.max_len)
    evals = tokenize_rows(eval_rows, tokenizer, args.max_len)
    if not train:
        sys.exit("No training conversations left after tokenization.")

    device = modeling.pick_device(args.device)
    model = modeling.load_base_model(args.base_model, device)
    if args.init_adapter:
        model = modeling.load_lora(model, args.init_adapter, trainable=True)
    else:
        model = modeling.add_new_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    model.print_trainable_parameters()
    model.train()

    params = modeling.trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    write_run_config(out, args, {"n_train": len(train), "n_eval": len(evals), "total_steps": total_steps,
                                 "device": device})

    rng = random.Random(args.seed)
    step, started = 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        rng.shuffle(order)
        for window in accumulation_windows(len(order), args.grad_accum):
            batch = [train[order[i]] for i in window]
            n_tokens = sum(ex.n_assistant_tokens for ex in batch)
            loss_sum = 0.0
            for ex in batch:  # one conversation per forward/backward; gradients add up in .grad
                ids = torch.tensor(ex.input_ids, device=device)
                mask = torch.tensor(ex.assistant_mask, device=device)
                logp = modeling.token_logprobs(model, ids, mask)
                loss = sft_token_loss(logp).sum() / n_tokens  # token mean over the whole window
                loss.backward()
                loss_sum += float(loss.detach())
            grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                record = {"step": step, "epoch": epoch, "train_loss": round(loss_sum, 5),
                          "grad_norm": round(float(grad_norm), 4), "lr": scheduler.get_last_lr()[0],
                          "tokens": n_tokens, "elapsed_s": round(time.time() - started, 1)}
                append_jsonl(metrics_path, record)
                print(record, flush=True)
            if step >= total_steps:
                break
        eval_loss = evaluate(model, evals, device)
        append_jsonl(metrics_path, {"step": step, "epoch": epoch, "eval_loss": round(eval_loss, 5)})
        print(f"epoch {epoch}: eval loss {eval_loss:.4f}", flush=True)
        if step >= total_steps:
            break

    modeling.save_adapter(model, out, tokenizer,
                          extra={"base_model": args.base_model, "kind": "sft", "data": args.data, "steps": step})
    print(f"Saved LoRA adapter to {out}")


if __name__ == "__main__":
    main()
