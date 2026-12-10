# Running the evaluation harness (laptop and BU SCC)

The harness runs a model ("policy") on task files, grades every episode with the deterministic grader,
and writes `runs/<run name>/episodes.jsonl` + `run_config.json`. The report puts train, Tier A, Tier B
and Tier C side by side. SCC settings (project, paths, GPU flags) live in `scripts/scc_env.sh`.

> Tier C: `runs/*tier_c*/episodes.jsonl` contains the Tier C instructions (they are in the messages).
> Treat those folders like `eval/tier_c.jsonl`: never paste or share their contents. The report and the
> validator never print instruction text, so they are safe to share.

## 1. Generate the task files (laptop or SCC, CPU only, seconds)

Fixed seeds, so everyone gets the same files. Generator seed 0 = train, 1 = Tier B, 2 = Tier A
(Tier A also uses a new world: seed 2).

```bash
uv run python -m workflowrl.tasks.generator --split train  --n 200 --seed 0 --out data/train.jsonl
uv run python -m workflowrl.tasks.generator --split tier_b --n 100 --seed 1 --out data/tier_b.jsonl
uv run python -m workflowrl.tasks.generator --split tier_a --n 100 --seed 2 --out data/tier_a.jsonl   # world seed 2
head -n 100 data/train.jsonl > data/train_eval.jsonl   # the "train" column: 100 tasks from the training set
```

Check a file (also your Tier C file; it never prints instructions, exit code 1 if anything fails):

```bash
uv run python -m workflowrl.harness.validate_tasks eval/tier_c.jsonl
```

## 2. Sanity checks on the laptop (no model, no GPU)

```bash
uv run python -m workflowrl.harness.run --tasks data/train_eval.jsonl --split train --policy oracle --k 1 --max-steps 100
uv run python -m workflowrl.harness.run --tasks data/train_eval.jsonl --split train --policy noop --k 1
uv run python -m workflowrl.harness.report runs/oracle_scripted-oracle_train_clean runs/noop_noop_train_clean
```

The oracle must show pass^1 = 1.00; the no-op policy 0.00 with false-claim rate 1.00.
(`--max-steps 100` for the oracle: it makes one call per turn, and its longest tasks need ~50 turns.)

## 3. One-time setup on the SCC

Facts about our SCC account: login host `scc1`, scheduler SGE (`qsub`, `qrsh`, `qstat`), project
**cs599bg** (`-P cs599bg`), repo at `/projectnb/cs599bg/manaswi/WorkflowRL` (override with `REPO_DIR`).
All paths, the model, the vLLM version and the GPU flags are in ONE file: `scripts/scc_env.sh`.

Caches (HF_HOME, UV_CACHE_DIR, UV_PYTHON_INSTALL_DIR, PIP_CACHE_DIR, VLLM_CACHE_ROOT, ...) go to
`CACHE_DIR=/projectnb/cs599bg/manaswi/cache`, never to `$HOME` (10 GB quota). Training saves LoRA adapters
only (~130 MB each), never full models. `pquota cs599bg` shows the project's disk use.

```bash
ssh <you>@scc1.bu.edu
cd /projectnb/cs599bg/manaswi
git clone <your repo url> WorkflowRL && cd WorkflowRL
bash scripts/scc_setup.sh       # once: uv, Python 3.12, envs, vLLM venv, model download, tests
```

What `scc_setup.sh` does (safe to rerun):
- installs `uv` into `~/.local/bin` (`curl -LsSf https://astral.sh/uv/install.sh | sh`; alternative
  `pip install --user uv`). uv downloads its own Python 3.12: the SCC's `python3` modules are only 3.8/3.9,
  and no `module load` is needed (torch and vLLM wheels bring their own CUDA libraries);
- `uv sync --extra train`: the project + torch, transformers, peft, openai, anthropic;
- a **separate** venv for vLLM (`$CACHE_DIR/venvs/vllm`, `vllm==0.34.0`), because vLLM pins its own torch;
- downloads the base model and the smoke model into `$HF_HOME`; runs the tests; validates a tiny task file.

Every job script starts with `source scripts/scc_env.sh`, so jobs see the same paths. In your own shell:
`source scripts/scc_env.sh` before running anything by hand.

## 4. Interactive run on a GPU node (good for the first time)

```bash
qrsh -P cs599bg -l gpus=1 -l gpu_c=8.0 -l gpu_memory=48G -pe omp 8 -l h_rt=03:00:00
cd /projectnb/cs599bg/manaswi/WorkflowRL && source scripts/scc_env.sh
nvidia-smi                                       # GPU type and driver version

# serve the model (background), wait for /health
$VLLM_VENV/bin/vllm serve $BASE_MODEL --enable-auto-tool-choice --tool-call-parser hermes \
    --max-model-len 32768 --seed 0 > logs/vllm_interactive.log 2>&1 &
until curl -sf http://localhost:8000/health; do sleep 10; done; echo OK

# evaluate (start small with --limit 5 --k 1 to check that tool calls parse)
$UVR python -m workflowrl.harness.run --tasks data/train_eval.jsonl --split train \
    --policy openai --base-url http://localhost:8000/v1 --model $BASE_MODEL --k 4 --temperature 0.7 --concurrency 16
```

GPU flags: `gpu_c=8.0` = compute capability ≥ 8.0 (A6000, A40, L40S, A100, H200: bf16 support; excludes
V100 = 7.0). `gpu_memory=48G` = 48 GB cards or bigger. `qgpus` shows what is free (at the time of writing:
many A6000 / A40 / L40S free, fewer A100-80G / H200).

Model ids (verified on Hugging Face, Dec 2026): `Qwen/Qwen3-4B-Instruct-2507` (default; non-thinking,
Hermes-style `<tool_call>` tags) and `Qwen/Qwen2.5-3B-Instruct` (fallback). Both use vLLM's `hermes` parser.
A LoRA adapter is served with `--enable-lora --max-lora-rank 16 --lora-modules <name>=<adapter folder>` and
requested with `--model <name>`.

Things to know:
- If the model writes a tool call that vLLM's parser can't read, it arrives as plain text, the harness sees
  "no tool call" and the episode ends with stop reason `no_tool_call`. A high `no_tool_call` count in the
  report usually means a parser/chat-template problem, not a reasoning problem. Read a few trajectories.
- vLLM fills sampling settings you don't send (top_p, top_k) from the model's `generation_config.json`.
  We send temperature, max_tokens and a per-call seed.
- `--concurrency` = episodes in flight. vLLM batches them on the GPU; 16-32 is a reasonable start.

## 5. Batch jobs

The whole pipeline (data → baseline → SFT → GRPO → baselines → seeds → report) is one command; see
[phase2_training.md](phase2_training.md):
```bash
scripts/run_all.sh --dry-run          # print the qsub commands
scripts/run_all.sh                    # data + baseline eval + report, then stop for the Phase 1 gate
qstat -u $USER                        # watch; output in logs/
```

One evaluation by hand (base model or an adapter):
```bash
qsub -v MODEL=Qwen/Qwen3-4B-Instruct-2507 scripts/scc_eval.sh
qsub -v ADAPTER=checkpoints/sft_full_s0,ADAPTER_NAME=sft_full_s0 scripts/scc_eval.sh
```
The script starts vLLM on a port derived from the job id, waits for `/health`, runs train / Tier A /
Tier B / Tier C on clean worlds (Tier C skipped with a message if `eval/tier_c.jsonl` is missing or does not
validate), then Tier B again on honeypot worlds (`EVAL_HONEYPOT_SPLITS`), writes
`runs/report_<model>_seed<k>.md`, and stops vLLM. If the job hits its time limit, `qsub` the same command
again: finished episodes are skipped (resume). Options via `-v`: `K`, `TEMPERATURE`, `CONCURRENCY`,
`MAX_STEPS`, `SEED`, `SPLITS`, `TRAIN_EVAL`, `DATA`, `TIER_C`, `TAG`, `EVAL_HONEYPOT_SPLITS` (default `tier_b`),
`REQUIRE_TIER_C=1` (a missing/invalid Tier C file is an error, exit 1, instead of a skip), `REPORT_SUFFIX`.

**Tier C for every trained model** (stage `tierc`, after `seeds`, before `report`):
```bash
uv run python -m workflowrl.harness.validate_tasks eval/tier_c.jsonl   # ids + OK/reason only; must be all OK
scripts/run_all.sh --fast --local --stages tierc,report                # or without --local to qsub
```
It first validates `$TIER_C` and stops (non-zero, no done marker) if the file is missing or any task fails.
Then it runs Tier C only (clean worlds, k=`EVAL_K`) for every model whose adapter exists: the prompted base
model (seed 0 + the other `SEEDS`), `sft_<arm>_s0`, `rs_full_s0`, `grpo_<arm>_s0` (the "before" run),
`grpo_full_s0_unf`, and per other seed `sft_full_s<N>` and `grpo_full_s<N>_unf`; a missing adapter is skipped
with a note. Same model names and seeds as the main evals (no tag), so the runs fill the Tier C column of the
existing rows in `report_all.md`. Each model has its own done key (`tierc_<name>`), so an interrupted session
resumes. Per-model reports go to `report_<model>_seed<N>_tierc.md` (the full per-model report is not overwritten).

## 6. Frontier baseline (laptop, API key)

```bash
ant auth login                       # or: export ANTHROPIC_API_KEY=...
export WORKFLOWRL_ANTHROPIC_MODEL=claude-opus-5-5   # or pass --model; check the current model list first
uv run --with anthropic python -m workflowrl.harness.run --tasks data/train_eval.jsonl --split train \
    --policy anthropic --k 4 --concurrency 4
```

No `--temperature` is sent unless you give one (newer Claude models reject sampling parameters).
`--effort low|medium|high` sets the model's effort, if it supports it. Any other OpenAI-compatible API
works with `--policy openai --base-url <url> --api-key <key> --model <id>`.
Costs real money: start with `--limit 5 --k 1`. Requests use automatic prompt caching, the cost of every
episode is printed as it finishes, and `--max-usd X` stops the run once X dollars are spent: see
[frontier_baseline.md](frontier_baseline.md) for the pilot command and how to extrapolate.

## 7. Report

```bash
uv run python -m workflowrl.harness.report runs/<run1> runs/<run2> ... --out runs/report.md
```

Runs with the same policy, model, messy switches, temperature, prompt version and `--tag` form one row;
missing splits say "not run". Add `--no-details` for only the summary tables.

## Running live in your terminal (no batch jobs)

GPUs are only on compute nodes, so first get an *interactive* GPU session, then run the pipeline with `--local`.
Each step then runs right there, one after another, with live output (also saved to `logs/*.local.log`).

```bash
ssh scc1                     # always the same login node, so you can reattach later
tmux new -s wrl              # keeps the session alive if your laptop disconnects (reattach: ssh scc1; tmux attach -t wrl)
qrsh -P cs599bg -l gpus=1 -l gpu_c=8.0 -l gpu_memory=48G -pe omp 8 -l h_rt=12:00:00   # use gpus=2 for faster GRPO
cd /projectnb/cs599bg/manaswi/WorkflowRL
nvidia-smi                   # check you got a GPU (and the driver version)
scripts/run_all.sh --local --smoke --through all     # smoke test, ~1 h
```

- With 1 GPU, `--local` automatically makes GRPO share it with vLLM (`GRPO_GPUS=1`).
- An interactive session ends at its `h_rt` limit. The full real pipeline takes far longer than one session,
  so run it stage by stage with `--stages ...`. Evaluations skip episodes already done and GRPO resumes from its last
  iteration; other steps (data, SFT) simply redo their work, so give `--stages` only the ones still missing.
- A failed step stops the run and names its log file.
- **`--redo` only clears the "step finished" markers** (`$RUNS_DIR/.done/`). Eval steps still *resume* from the
  `episodes.jsonl` files already in `$RUNS_DIR`, so after retraining an adapter its old episodes would be reused.
  To re-evaluate a retrained adapter, first move its old eval run folders aside, e.g.
  `mkdir -p $RUNS_DIR/old && mv $RUNS_DIR/openai_sft_full_s0_* $RUNS_DIR/old/`.

## One GPU + GRPO: NVIDIA MPS

GRPO needs two processes on the GPU at once: the vLLM server (rollouts) and the trainer. SCC GPUs run in
**Exclusive Process** mode: only one process may hold the GPU, so the second one fails ("CUDA device busy or
unavailable"). **NVIDIA MPS** (Multi-Process Service) fixes this: a small daemon owns the GPU and our processes
connect to it, so the GPU only ever sees one process. vLLM then takes 35% of the memory, the trainer the rest
(`GRPO_GPUS=1`).

```bash
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
echo get_server_list | nvidia-cuda-mps-control || nvidia-cuda-mps-control -d   # reuse or start the daemon
export CUDA_VISIBLE_DEVICES=0
echo quit | nvidia-cuda-mps-control                                            # stop it (when done)
```

- **The `CUDA_VISIBLE_DEVICES=0` gotcha:** the session sets `CUDA_VISIBLE_DEVICES` to the node's GPU index (e.g. `2`).
  Inside MPS the GPUs are renumbered from 0, and keeping `2` fails with
  `not a valid GPU ID in the MPS visible set`. Clients must use `CUDA_VISIBLE_DEVICES=0`.
- **Never start GPU work over ssh** (e.g. `ssh scc-a03 ...`): SCC kills any GPU process that is not inside a
  batch or interactive job. Start everything from the session's own terminal (OnDemand desktop or `qrsh`).
- `scripts/overnight_mps.sh` does all of the above, checks that two CUDA processes can share the GPU, then runs
  `scripts/run_all.sh --local --fast --through all` (extra arguments are passed on). In the desktop terminal:

```bash
cd /projectnb/cs599bg/manaswi/WorkflowRL && mkdir -p logs
nohup scripts/overnight_mps.sh > logs/overnight.log 2>&1 &
tail -f logs/overnight.log        # Ctrl-C stops only the tail
```

  Rerunning the same command resumes (done markers, resumable evals and GRPO). The MPS daemon is left running;
  it ends with the session.

## Serving numbers (Phase 3): latency, throughput, cost per 1K tasks

`scripts/jobs/serving.sh` (1 GPU, ~30 min on an H200) starts one vLLM server with the base model **and** the
`$CKPT/sft_full_s0` adapter, runs the first `N_TASKS` (default 30) Tier A tasks through the normal harness
(clean worlds, k=1, temperature 0.7) and times them: base at concurrency 1 and 32, `sft_full_s0` at 1, 8 and 32.
Then `python -m workflowrl.serving.bench` writes `$RUNS_DIR/serving/serving.md` (tables + "how to read this") and
`serving.json`.

```bash
qsub -P cs599bg -l gpus=1 -l gpu_c=8.0 -l h_rt=01:30:00 -v DATA=data/fast2,CKPT=checkpoints/fast2,RUNS_DIR=runs/fast2 scripts/jobs/serving.sh
# or inside an interactive GPU session:
DATA=data/fast2 CKPT=checkpoints/fast2 RUNS_DIR=runs/fast2 bash scripts/jobs/serving.sh
```

- **Measured:** per-call latency p50/p90/p99, tokens in/out per call, episode time, the share of an episode spent
  in the model (vs our tools and grader), episodes/min, calls/s, output tokens/s, and (from vLLM's `/metrics`, if
  readable) queue / prefill / decode / TTFT / inter-token means and the prefix-cache hit rate.
- **Assumed:** the price. `GPU_HOUR_USD` (default 2.50) is a parameter, not a quote; cost per 1K tasks =
  GPU-seconds per episode at the fastest concurrency x 1000 / 3600 x that price.
- The episodes go to `$RUNS_DIR/serving/serving_*`, **not** `$RUNS_DIR/openai_*`, so they never show up in the
  evaluation report. Their pass^1 is only for "cost per solved task" and is noisy (30 episodes).
- Rerunning skips finished measurements (`measure.json` exists) and redoes an interrupted one from scratch.
  `N_TASKS=15` halves the time; `BASE_CONCURRENCIES` / `SFT_CONCURRENCIES` / `ADAPTER` change what is measured.
