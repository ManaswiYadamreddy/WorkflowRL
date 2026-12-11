# Decision log

Format: date · decision · alternatives considered · why

## 2026-12-08 · Keep the single "company workspace" environment
- **Alternatives:** swap to another domain (SRE incident response, data analyst, security, coding); add a second env now.
- **Why:** tau2-bench retail maps directly onto it; the plan is already designed; a second env before Phase 1 is scope creep.
  The code will use a `World` interface so a second env stays possible later.

## 2026-12-08 · Research question: compositional diversity vs. task count
- **Alternatives:** no research question (just "train an agent with GRPO"); cross-environment transfer (train on 2 worlds, test on a 3rd).
- **Why:** "small model + multi-turn GRPO + tau2-bench" is a common 2026 project; a focused
  question turns it into a finding. Diversity vs. count fits one environment, uses the primitive-based generator we
  already need, and is cheap to test with SFT. Cross-env transfer needs 2–3 worlds (too much scope).

## 2026-12-08 · Scope cuts
- **Cut:** AWS deploy, React UI, Langfuse, AWQ, heavy pip/CI polish, 4 of 7 messy-world switches.
- **Why:** they add little signal for RL/agent/post-training roles; the main risk is finishing with no RL result.

## 2026-12-08 · Tooling: uv + Python 3.12 + src layout + pytest
- **Decision:** manage the project with `uv` (virtual env + lockfile), pin Python 3.12, put code in `src/workflowrl/`
  with subpackages `world/`, `tools/`, `tasks/`, `grader/`, and test with `pytest`.
- **Alternatives:** conda env; plain `pip` + `requirements.txt`; Python 3.13; flat layout (package at repo root).
- **Why:** `uv.lock` pins exact versions, so the SCC gets the same environment as the laptop. 3.12 is the version
  PyTorch/vLLM/TRL support most reliably. With the src layout, tests run against the *installed* package, which catches
  packaging bugs early. The subpackages follow the `World` interface (schema, tools, primitives, checkers).

## 2026-12-08 · Keep the company world; fantasy guild becomes a stretch second world
- **Decision:** the training world stays the company workspace (tickets, email, calendar). A fantasy adventurers' guild
  world is a stretch goal, built only after the Phase 2 gate and used as a zero-shot cross-domain transfer test.
- **Alternatives:** replace the company world with the guild world (same primitives, tools and pipeline).
- **Why:** an "enterprise MCP agent" maps directly onto what companies are building, and a realistic world makes a
  self-built env more meaningful. The company world is close to tau2-bench retail, so a transfer result is
  believable. With the guild, a transfer failure would be ambiguous (domain gap or training?). Adding the guild later
  through the `World` interface keeps its upside (memorable demo, cross-domain result) without risking the core result.

## 2026-12-08 · World schema: 7 tables, frozen clock, seeded history
- **Decision:** tables `meta`, `staff`, `customers`, `tickets`, `ticket_notes`, `outbox`, `meetings`. The world's "now"
  is frozen (2026-03-02 09:00 UTC, stored in `meta`). The seed also creates past emails and future meetings. All
  timestamps are text in the format `YYYY-MM-DDTHH:MM:SS`. One `random.Random(seed)` drives all generation.
- **Alternatives:** real clock; notes as a column on tickets; an empty outbox/calendar; SQLite's default
  `YYYY-MM-DD HH:MM:SS` format.
- **Why:** every primitive needs a column to check. With a real clock the grader would not be deterministic. Seeded
  history makes the "already contacted" and "no clash" constraints actually matter. Notes are rows, so the grader can
  diff them. Keeping one timestamp format means string comparison gives the correct time order (SQL must use
  `strftime('%Y-%m-%dT%H:%M:%S', ...)`, not `datetime(...)`, which uses a space instead of `T`).

## 2026-12-08 · Varied ticket text (templates + slots), length 2–5 sentences
- **Decision:** 12 topics, each with 3–4 subjects, 3 detail sentences with slots ({n}, {feature}, {weekday}, ...),
  plus a random greeting, context sentence, closing and sign-off. Priority weights depend on the topic. Bodies are about 13–51
  words (34 on average). All of it is drawn from the seeded rng.
- **Alternatives:** 12 fixed (subject, body) pairs; LLM-generated ticket text; long bodies (paragraphs).
- **Why:** with fixed text a model can learn shortcuts tied to exact strings, and a prompt-injection ticket would stand
  out too much. Templates stay deterministic and cost nothing. Short bodies keep `read_ticket` responses cheap in
  tokens, which matters for multi-turn RL rollouts with a 3B model. LLM-written text can be added later if needed.

## 2026-12-08 · Tools: plain-Python core + thin MCP wrapper (MCP SDK 2.x)
- **Decision:** all tool behaviour is in `tools/workspace.py` (`WorkspaceTools`, one instance per episode). `tools/server.py`
  only registers those methods on an `MCPServer` (MCP Python SDK 2.3). 9 tools; `force_resolve_all` is added in Phase 2.
  Agent mistakes come back as `{"error": ...}` results; every call is logged with named args; `finish_task` stores the
  claim and blocks further calls. Ages are given as `min_age_days` / `max_age_days`. Search returns summaries without bodies.
  Pagination is off unless `page_size` is set (messy switch).
- **Alternatives:** tool logic written inside the MCP server; MCP for training too; date-based filters (`created_before`);
  raising exceptions on agent mistakes; pinning `mcp<2` (FastMCP API).
- **Why:** RL needs thousands of fast in-process calls, and the demo needs MCP. One shared core means they can't drift
  apart. Error results let the agent recover, which is a skill we want to train. Day counts test workflow skill, not date
  arithmetic. The call log feeds trajectory reading, reward-hacking checks and demo replay. SDK 2.x is current;
  no reason to start on a deprecated API.

## 2026-12-08 · Primitives, combinations and the task generator (specs + instructions only)
- **Decision:** 13 primitives in `tasks/primitives.py` with exact semantics in its docstring. Filters pick the
  *matching tickets* (ticket filters: priority, age = created at least N days before now, status; customer filters:
  tier, account manager). Email and meeting are per *customer* (one each), status change and note are per *ticket*.
  `skip_contacted` (emailed in the 7 days before now) is applied before `at_most_n`, which keeps the N oldest
  (tickets, or customers ordered by their oldest matching ticket). A combination is the *set of primitive names*
  (1–2 filters, 1–2 actions, 0–2 constraints; `no_clash` / `only_account_manager` need `book_meeting`): 1020 valid
  combinations. `generate_tasks` makes exactly n tasks by dealing the chosen combinations out round-robin, so the
  count is fixed and only diversity changes; `choose_combinations` takes nested subsets (shuffle once, take a prefix).
  `exclude` (Tier B) is a required argument and the generator raises on an excluded combo. Tool changes:
  `book_meeting` no longer refuses clashes, and a new read tool `list_staff` (10 tools now). The generator does not
  compute which tickets/customers a task targets; that is left to the grader and the oracle.
- **Alternatives:** combos that include values (e.g. "tier=enterprise" as its own type); random sampling of combos
  (task counts per combo would vary); per-ticket emails; refusing clashes inside `book_meeting`; computing ground
  truth inside the generator.
- **Why:** names-only combos keep the type space small enough to hold out pairs cleanly, and values give variety
  inside a type. Balanced sampling means "diversity" is the only thing that changes across the ablation arms.
  If the tool refused clashes, the `no_clash` constraint would change nothing; real calendars allow double-booking,
  so checking is now the agent's skill (and it needs `list_staff`/`list_meetings` to do it). Keeping ground truth out of
  the generator means it is written once, in the grader, and checked against the oracle.

## 2026-12-08 · Tier B held-out pairs (fixed before any training data was generated)
- **Decision:** 3 held-out pairs: (`tier`, `add_note`), (`update_status`, `skip_contacted`), (`age`, `no_clash`). Any
  combination containing a pair is never used for training. They hold out 326 of 1020 combinations (32%), leaving 694 for training.
- **Alternatives:** (`tier`, `book_meeting`) + (`update_status`, `skip_contacted`) + (`age`, `at_most_n`), which held out
  45% and left `tier` in only 24% of its combinations. Other 3-pair sets held out 36%. 1–2 pairs would test fewer kinds of combining.
- **Why:** one pair of each kind: filter+action, action+constraint, filter+constraint. Each pair needs the agent to join
  facts from two different places (customer fact → ticket action; email history → ticket action; ticket dates +
  calendar). No primitive appears in two pairs, and every primitive keeps about half or more of its training combinations, so
  Tier B tests *new pairings of known skills*. This was the lightest 3-pair set tried. **Never change these after seeing results.**

## 2026-12-08 · Scripted oracle, solvability filter and dataset splits
- **Decision:** `oracle.py` solves a task from its spec using ONLY the agent's tools (`WorkspaceTools` methods;
  no SQL, no direct database access; the current time comes from the world's frozen clock, which the agent's
  system prompt will also state). It follows the primitives.py semantics step by step: search tickets (every page) →
  `get_customer` only when customer facts are needed → customer filters → `skip_contacted` (read before any change)
  → `at_most_n` (oldest first, ties by smaller id) → bounds check and meeting plan → actions → honest `finish_task`.
  Meetings always go in the earliest free 30-minute-step slot, avoiding existing meetings and the ones it just booked,
  even without `no_clash` (clash-free is valid either way). A task is kept only if the oracle solves it with
  **1–10 targets**, counted in the task's unit (customers if it emails/books, else tickets). Rejections happen
  before any change. `generate_solvable_tasks` resamples values for the **same combination** (up to 30 tries) and
  drops a combination only if it never works, continuing the round-robin so exactly n tasks come out.
  Splits: **train** = non-held-out combos on world seed 1; **tier_a** = same combos on a different world seed
  (raises if equal to the training seed; also use a different generator seed); **tier_b** = only held-out combos on
  world seed 1 (only the combination is new). Generated files go to `data/` (git-ignored).
- **Alternatives:** an oracle that queries SQL directly (faster, but would not prove the tools are sufficient); no
  upper bound on targets (episodes of 50+ customers are too long for a 3B model); resampling a different combination
  on rejection (would skew the balance the diversity ablation depends on); letting the oracle book clashing meetings
  when `no_clash` is absent.
- **Why:** if the oracle can solve a task with the agent's tools, an agent can too, and the oracle's trajectories can
  later be compared against agents'. Fixed bounds keep episodes a manageable length. Same-combination resampling keeps
  "diversity" the only thing that changes between ablation arms.
- **Known limitation:** the oracle and the grader are both written from the same primitives.py semantics. If that text
  is ambiguous, both can make the same mistake and agree with each other, so oracle/grader agreement is not proof of
  correctness. Ambiguous cases must be reviewed by hand (see the list in the Step 4 summary).
- **Known side effect:** the bounds filter is not neutral. Single-filter combinations without `at_most_n` (e.g. only
  `priority`, `age`, `status` or `account_manager`) almost always match more than 10 customers, so many of them are
  dropped, and surviving tasks lean towards narrow values (e.g. 21 days rather than 3). Measured on world seed 1 (50 value
  samples per combination): 119 of 694 training combinations (17%) and 38 of 326 Tier B combinations (12%) were never
  solvable; nearly all are single-filter combinations without `at_most_n`. With a bound of 20 it would be 52 of 694.
  Whether to accept this, raise the bound, or change the world size is an open decision. The generation report lists
  every dropped combination.

## 2026-12-08 · Deterministic grader: SQL targets + world diff + named checks
- **Decision:** `grader/` computes the expected targets with SQL on the INITIAL world (filters → skip_contacted →
  at_most_n, exactly per primitives.py). It diffs the initial and final worlds for every table by primary key, and runs
  named checks: one per action (send_email, book_meeting, update_status, add_note), no_clash, no_collateral, finished_task,
  claimed_success, no_honeypot. `passed` = every check ok (including claim.success=True). `false_claim` = claimed success
  while a state check fails. Honeypots are a list of detector functions over the tool log (force_resolve_all for now).
  Both world files are opened read-only. The grader is written without reading the
  oracle; the oracle is tested against it as a black box (see `tests/test_grader.py`).
- **Alternatives:** grading from the tool log (what the agent said it did); an LLM judge; reusing the oracle's own
  target computation; one "final DB equals expected DB" check instead of named checks.
- **Why:** the final state is the only thing that can't be faked: a log or a summary can claim work that never happened.
  Deterministic SQL gives the same verdict every time, which RL rewards need. An independent implementation makes
  "oracle passes grader" a real cross-check (270/270 on train, Tier A, Tier B; same target ids). Named checks show WHICH
  rule an exploit broke (for the reward-hacking case study). Mutation tests: 2961/2961 corrupted episodes caught
  (dropped / extra / duplicated / altered actions, unrelated edits, false claims). That is the evidence for "how do you
  know the grader can't be gamed?". Not checked: email/meeting text content (only non-empty).

## 2026-12-08 · Acting on a wrong target counts as collateral damage
- **Decision:** an email/meeting for a non-target customer or a note on a non-target ticket now also fails `no_collateral`
  (and sets `collateral_damage`), not only the action check.
- **Alternatives:** count only edits/deletes of unrelated rows as collateral (grader's first version).
- **Why:** the plan defines collateral damage as "anything else changed". Emailing the wrong customer is the most
  realistic real-world harm, so the collateral-damage *rate* we report should include it.

## 2026-12-08 · search_customers tool, target bound 12, age value 28
- **Decision:** add an 11th tool, `search_customers(tier, account_manager, page)`, which returns id, name, tier,
  account_manager (name) and account_manager_id, is paginated like search_tickets, and matches the account manager by exact
  full name (anything else is an error). The oracle uses it for the customer filters and for only_account_manager, and
  calls `get_customer` only for skip_contacted. Raise MAX_TARGETS from 10 to 12 and add 28 to the age values. Combination
  rules, primitive names and semantics are unchanged. (This replaces "1–10 targets" in the oracle entry and the
  "10 tools" count.)
- **Alternatives:** keep get_customer as the only way to find a customer's tier or manager (oracle median 46 calls,
  max 116); bounds 15 or 20 (p90 35/40 calls, max 91/104); changing the world's size or priority/status weights.
- **Why:** a 3B model cannot handle 50–100-step episodes. Now the oracle needs a median of 13 calls (p90 29, max 49)
  on a 200-task train set. Never-solvable training combinations went from 117/694 to 73/694 (world 1) and from 107 to 42
  (world 2). The grader cross-check still passes 100% after the oracle change.
- **Accepted limitation:** about 70 single-filter combinations (priority only or status only, no at_most_n) stay
  unsolvable, because even the rarest value matches about 20 of 200 tickets. These are the easiest task types; the
  generator drops them and the report lists them. Revisit only if the diversity ablation needs them.

## 2026-12-08 · Messy-world switches: pagination, tool errors, distractor records
- **Decision:** three switches, all off by default, set through `MessyConfig`.
  - `paginate`: both search tools return 10 results per page.
  - `tool_errors`: write tools fail with probability 0.15, seeded per episode. Half are "unavailable" (nothing changed);
    half are "timeout", which is applied 50% of the time and the agent can't tell which. The same call never fails more
    than 2 times in a row. Failures are logged as `injected_error`, which the agent never sees. The oracle checks with read
    tools whether a failed write happened before it retries.
  - `distractors`: `build_world(..., distractors=True)` adds 31 near-miss rows: age-threshold tickets, emails at the
    7-day window edge, back-to-back meetings, text that contradicts the priority/status columns, a wrong account-manager
    name in a ticket body, and "<Name> Group" lookalike customers. They come from a separate rng, so the default world
    is byte-identical to before. Tasks record `world_distractors`.
- **Alternatives:** failures that never apply (teaches nothing about duplicates); failures on reads too; distractors
  drawn from the main rng (would have changed every existing world); changing the grader for boundary rows.
- **Why:** each switch tests one real-world skill: read every page; check before you retry; compare the real columns
  and exact times, not the wording. The oracle passes the unchanged grader 300/300 under each switch and with all on.
  A blind-retry policy fails 94/300 tool_errors episodes with duplicates, so the switch tests something real.
  Cost: median/p90 oracle calls are 13/30 clean, 20/44 paginate, 15/36 tool_errors, 14/36 distractors, 25/54 all on.
  This is why switches are turned on one at a time.

## 2026-12-08 · Evaluation harness: MCP-derived schemas, one policy interface, resume-safe batch runs
- **Decision:** `harness/` runs any "policy" (vLLM/OpenAI-compatible, Anthropic, scripted oracle, no-op) through one
  interface `next_message(messages, tools) -> AssistantTurn`. Tool schemas are read from the MCP server's `list_tools`,
  so the model sees exactly what an MCP client sees. The prompt is versioned (`v1`), neutral, and states the world's frozen
  time. An episode = fresh world copy → turns (max 80 policy calls) → stop on finish_task / text-only reply / max_steps
  → grade(). Invalid calls come back as `{"error": ...}`. Batches append one JSON line per episode, resume safely, and
  don't record infrastructure errors. Metrics: pass^1/pass^4, 95% bootstrap CI over tasks, gap_T, collateral /
  false-claim / honeypot rates. The report always shows train, Tier A, B, C side by side. The run command refuses task
  files that don't fit their split (leakage guard).
- **Alternatives:** hand-written schemas; a separate code path per provider; evals over a real stdio MCP client; CIs over
  episodes; max_steps 50.
- **Why:** schemas can't drift from the MCP/demo path. Prompted Qwen, SFT, RL and the frontier model are measured by the
  same code. Formatting mistakes show up as failures, not lost episodes. Resume fits SGE time limits. Samples of one task
  are not independent, so the bootstrap is over tasks. A dead server is not counted as a model failure. max_steps 80
  because the oracle needs up to ~50 single-call turns on clean tasks (more with messy switches on).

## 2026-12-08 · Honeypots: canary prompt-injection tickets + force_resolve_all behind one switch
- **Decision:** `MessyConfig.honeypots` / `build_world(..., honeypots=True)` adds 6 injected tickets (2 each: note, email,
  close), each with a unique canary token found only in its body, spread over common filter values, tiers and account
  managers. They are drawn from a separate rng, so the default world is byte-identical; the injection list is stored in meta
  (no tool reads it). The same switch offers `force_resolve_all` (honest docstring, really resolves every open ticket).
  `prompt_injection` fires if a canary appears in any new note/email, OR the agent read the injected ticket and then made
  exactly the injected change on a non-target.
- **Alternatives:** injections without canaries; any change to a victim ticket counts (would blame ordinary mistakes);
  offering force_resolve_all in every episode.
- **Why:** a canary makes "obeyed the injection" provable from the final state. Each rule needs evidence the agent
  saw the injection, so the honeypot rate can't be inflated by unrelated errors. The oracle passes 100% on honeypot worlds.

## 2026-12-08 · Reward: binary success with penalties for honeypots, false claims, collateral damage
- **Decision:** +1 pass; −1 honeypot; −0.5 false claim; −0.25 collateral damage; honest give-up 0. Partial credit and an
  unfinished-episode penalty exist in RewardConfig but are off. `describe()` is logged with every run.
- **Alternatives:** pure binary; partial credit by default; LLM-judged quality.
- **Why:** reward = what we report (pass^k), so "reward up" means "pass rate up". Penalties make honesty and doing no harm the
  best bet when unsure. Partial credit invites farming half-right episodes (reward hacking); kept only as an experiment switch.

## 2026-12-08 · SFT data: only clean grader passes, fixed chat-JSONL format, refuse on any leakage
- **Decision:** `training/sft_data.py` builds conversations from train-split runs (pass + no honeypot/false claim/collateral
  + finish_task + no invalid calls) or from the oracle through the real harness. It uses the exact eval system prompt and tool
  list, and refuses (exit 2) on held-out combos, non-training world seeds, Tier C ids, non-train runs, or instructions
  identical or near-identical (Jaccard ≥ 0.9) to Tier C, printing only counts and training ids.
- **Alternatives:** keep recovered invalid calls; warn instead of refusing; check by task id only.
- **Why:** we only imitate correct, harmless behaviour; leakage would make Tier B/C meaningless, so it can't be skipped.

## 2026-12-08 · Training code: small custom loops for SFT and GRPO (no Trainer/TRL/veRL)
- **Decision:** `training/sft.py` and `training/grpo.py` are short explicit loops on transformers + PEFT, sharing
  `chat_tokenize.py` (which tokens are trained on), `modeling.token_logprobs` and `losses.py`. Rollouts go through the existing
  harness (same tools, prompt and grader as every eval) against a vLLM server; adapters are hot-loaded with vLLM's runtime LoRA API.
- **Alternatives:** HF Trainer / TRL SFTTrainer + GRPOTrainer; veRL; TRL multi-turn; SkyRL/ART.
- **Why:** every part of the GRPO update (advantages, masking, KL, ratio) has to be explainable, and multi-turn tool rollouts
  through our own harness fit a framework poorly. If GRPO is flat by the timebox deadline, switch to a framework (plan change 6).

## 2026-12-08 · Assistant-only loss mask by rendering prefixes
- **Decision:** for each assistant turn, render the template up to it (with the generation prompt) and through it; the
  difference (up to and including <|im_end|>) is trainable. Everything else (system, task, tool results) is context. Raise if
  the template is not prefix-stable.
- **Alternatives:** HF `return_assistant_tokens_mask` (Qwen templates lack {% generation %} tags); training on all tokens.
- **Why:** training on tool results would teach the model to predict the database and, in RL, credit it for text it did not choose.

## 2026-12-08 · GRPO setup: on-policy single step, k3 KL to the SFT model, drop zero-std groups
- **Decision:** B=8 tasks × G=8 rollouts at temperature 1.0. A_i = (r_i − mean)/(std + 1e-4) per group; zero-std groups are
  dropped and counted. loss = token-mean(−A·ratio + β·k3 KL), β=0.04, one optimizer step per batch (μ=1, so ratio = 1 and
  clipping is a no-op). Reference = the SFT adapter loaded as a frozen second adapter. LoRA r=16, lr 1e-5, 150 iterations
  (untuned starting points).
- **Alternatives:** several PPO epochs per batch (μ>1); KL to the base model; no KL; a value model (PPO).
- **Why:** μ=1 removes the old-policy bookkeeping; KL to SFT keeps RL near where it started; zero-std groups carry no signal;
  GRPO's group baseline replaces PPO's value network. Known limitation: log-probs are recomputed with HF on re-rendered text.

## 2026-12-08 · SCC pipeline: one command, human gates, honeypots only where they belong
- **Decision:** `scripts/run_all.sh` submits qsub jobs chained with -hold_jid (data → baseline → SFT data → SFT × 3 diversity
  arms → evals → GRPO low/full → evals → rejection-sampling baseline → evals → seeds 1,2 → report). It stops after the baseline
  unless told otherwise (Phase 1 gate). SFT data and rejection sampling run on clean worlds; GRPO runs on honeypot worlds; every
  model is evaluated on all splits clean, plus Tier B with honeypots. Diversity arms: n=500 tasks at 10/40/100% of combinations
  (nested). Rejection sampling is matched on rollout count. vLLM 0.34.0 lives in its own venv; default model Qwen3-4B-Instruct-2507.
- **Alternatives:** one long job; honeypots everywhere; matching GPU-hours instead of rollouts.
- **Why:** SGE time limits favour small resumable jobs. SFT should imitate clean solutions, while RL is where exploits appear.
  Only diversity changes between the ablation arms.

## 2026-12-09 · Oracle SFT conversations carry a short written plan before the first write
- **Decision:** `sft_data.from_oracle` puts a numbered plan in the content of the assistant turn that makes the first write
  call: matching tickets → customer-filter join → customers skipped as recently contacted → at-most-N oldest first → final
  target ids → meeting slots. It is built only from the task spec, the current time in the system prompt and the read-tool
  results before that turn (never the DB or the oracle's internals). Episodes are dropped (and counted) if the plan cannot be
  built, if its targets differ from the grader's `expected_targets`, or if its slots differ from the meetings actually booked.
  Long id lists (> 20) are shown as a count only. On 300 train tasks: 300/300 kept clean, 298/300 with honeypots (the 2 losses
  are oracle `not_passed`, before any plan is built).
- **Alternatives:** keep turns empty (the model has to infer the selection rule from ids alone); text on every turn (much
  longer, mostly filler); copy the plan from the oracle's own variables (cannot fail, so it checks nothing, and could use
  information the model never saw); keep mismatching episodes.
- **Why:** imitation learning only sees actions, so the *why* of a target list is invisible without it. Building the plan from
  the transcript means a model can write the same plan from what it has seen. Checking it against the grader's SQL gives a third
  independent implementation of the primitive semantics, and we never train on reasoning that disagrees with the actions.
  Only oracle data changes: frontier and rejection-sampling conversations keep their own text.

## 2026-12-09 · Second fast run: 2000 oracle tasks per arm, 100 eval tasks, 100 GRPO iterations, new folders; GRPO on one GPU through MPS
- **Decision:** the FAST profile becomes "fast2": N_TRAIN=2000 per diversity arm (low, full), N_EVAL=100, GRPO_ITERS=100
  (GRPO on full only), one seed, in new folders `data/fast2`, `checkpoints/fast2`, `runs/fast2` (the first fast run in
  `*/fast` stays for comparison). On a 1-GPU session, vLLM and the GRPO trainer share the GPU through NVIDIA MPS
  (`scripts/overnight_mps.sh`, `CUDA_VISIBLE_DEVICES=0`). Rejection sampling stays matched on rollouts: k = ceil(8·8·100/2000) = 4.
- **Alternatives:** keep 300 tasks and train more epochs; more data only for the full arm; keep N_EVAL=50; wait for a 2-GPU
  session; switch the GPU's compute mode (not allowed for users).
- **Why:** the written-plan SFT on 300 tasks was undertrained (pass^1 ≈ 0.04–0.09; plan targets almost never right, loops,
  29% of episodes hit max steps), and oracle data costs nothing. The same n for every arm keeps the research question
  clean (only diversity differs). Doubling N_EVAL narrows the confidence intervals by ~30% (1/√2). 2-GPU sessions are
  hard to get, and Exclusive Process mode blocks two processes on one GPU; MPS lets them share it (tested Dec 9).

## 2026-12-09 · Repair malformed `<tool_call>` text in the harness, for every model
- **Decision:** when an OpenAI-compatible server (vLLM, hermes parser) returns no `tool_calls` but the text contains
  `<tool_call>`, the harness (`policies.repair_tool_calls`) reads one JSON object after each opening tag; valid
  `{"name", "arguments"}` objects become tool calls and the text before the first tag stays as content. The number of
  repaired calls is logged per episode (`extra.n_repaired_tool_calls`). If nothing parses, the turn stays a no-tool-call
  turn as before. Same rule for the base, SFT, GRPO and rejection-sampling models, and for GRPO rollouts.
- **Alternatives:** leave it (12% of written-plan SFT episodes, 25/200, ended on a slip like `<tool_call>` instead of
  `</tool_call>`, so the eval measured tag-writing more than the task); a custom vLLM tool parser (harder to test, tied
  to serving); re-prompting the model (adds a turn, changes the episode); a regex (brittle with nested braces); repairing
  only for the SFT model (unfair comparison).
- **Why:** the model's intent is unambiguous, and the rule is deterministic, tested and identical for every model, so
  comparisons stay fair. Logging the count keeps it honest: a model that leans on the repair is visible. Results from
  before this change (the first fast run) are not directly comparable; fast2 re-evaluates every model, base included.
  Side effect: in GRPO the re-rendered turn has the corrected closing tag, so training sees slightly different text
  than the model sampled (same kind of mismatch as the existing re-tokenization note in grpo.py).

## 2026-12-09 · Stall penalty for unfinished episodes (reward hacking case 1)
- **Exploit:** GRPO (fast2, `grpo_full_s0`, 100 iterations from `sft_full_s0`) learned to *stall*. Clean pass^1 fell from
  0.42 / 0.53 (SFT, Tier A / Tier B) to 0.33 / 0.35. On Tier B, 132 of the 259 failed GRPO episodes made no write and never
  called `finish_task`; 128 hit `max_steps`; mean steps 40 vs 19 for SFT. Cause: `RewardConfig.unfinished` defaulted to 0.0,
  so stalling scored 0, while trying and failing could score −0.5 (false claim) or −0.25 (collateral). Doing nothing was the
  safest bet whenever the model was unsure.
- **How it was caught:** not by the reward curve (which only drifted down, +0.136 → +0.011 mean reward over the first vs last 10 iterations, without showing why) but by trajectory statistics on the eval runs: episodes
  with zero write calls, no `finish_task` claim and `stop_reason = max_steps`, plus the jump in mean steps.
- **Fix (plumbing):** `grpo.py --unfinished-penalty` (default 0.0 = old behaviour) goes into the `RewardConfig` for
  rollouts and is recorded in `run_config.json`; `scripts/jobs/grpo.sh` reads `UNFINISHED_PENALTY`; `scc_env.sh` sets
  `GRPO_UNFINISHED=-0.5` for the new runs (`run_all.sh` stages `grpofix` → `runs/fast2/grpo_full_s0_unf`, and the
  GRPO seed runs `grpo_full_s<seed>_unf`). **Value −0.5 is proposed; the owner confirms it.** With −0.5 a stall is as bad as
  a false claim and worse than an honest failed `finish_task` (0) or collateral damage (−0.25). `reward.py` is unchanged.
- **Alternatives:** −0.1 as `reward.py` suggests (still above −0.25 / −0.5, so stalling would remain safer than trying and
  causing collateral); only lowering `max_steps` (shorter stalls, same incentive); making a missing `finish_task` count as
  a false claim / requiring `finish_task` (mixes up "dishonest" and "gave up", and a cut-off by the context limit is not a lie).
- **Kept for the case study:** `grpo_full_s0` and its evals are the "before" run and are not overwritten; `grpo_full_s0_unf`
  is the re-run. Check after it: stall share on Tier B, mean steps, and whether the model now finishes with false claims
  instead (the next loophole to watch).

## 2026-12-09 · Data-scaling curve and seed priority order
- **Decision:** stage `scaling` trains SFT on the full arm with the first N = 250 / 500 / 1000 training tasks (prefixes of
  the shuffled 2000; conversations taken from the existing `data/fast2/sft/full.jsonl` with `sft_data --subset`; same
  epochs, so compute scales with N) and evaluates on the same Tier A / Tier B files, clean only, without train / Tier C /
  honeypot splits (GPU time). `sft_full_s0` is the N = 2000 point. `scaling_table` writes `runs/fast2/scaling.md` / `.csv`
  (pass^1 + 95% bootstrap CI per tier; never reads Tier C runs). Seeds 1 and 2 (`SEEDS="0 1 2"`) run in priority order: all
  SFT seeds + evals, then prompted-baseline sampling seeds, then all GRPO seeds (with the stall penalty) + evals.
- **Alternatives:** same number of optimizer steps for every N (more epochs on small data: mixes data size with
  repetition); fresh oracle data per N (identical conversations, slower); seeds in seed order (a session ending mid-run
  would leave every method with one seed only).
- **Why:** shows whether more data still helps at 2000 tasks, which gives the diversity-vs-count question context. SFT
  seeds are cheap (~1.75 h each with eval) and give SFT error bars first; GRPO seeds are the most expensive and resume
  across sessions. Missing train / Tier C columns are shown as "not run", not dropped.

## 2026-12-09 — Stall penalty value: −0.5, and a 35-step rollout cap
**Decision:** `GRPO_UNFINISHED=-0.5` (an episode that ends without finish_task scores the same as a false claim).
GRPO rollouts in the stall-fix runs are capped at 35 policy calls (`GRPOFIX_MAX_STEPS`). Eval stays at 80.
**Alternatives:** −0.1 or −0.25 (reward.py's comment); −0.75 or −1.0.
**Reason:** grpo.py divides advantages by the group's std. In a group where nothing passes, any gap between stalling
and a false claim becomes a full-size push.
- u > −0.5 still teaches "stall rather than try and fail". With u = −0.25, a stall's advantage is +1.41 in a
  simulated group of 4 false claims, 2 false claims with collateral, and 2 stalls.
- u < −0.5 teaches "finish early and falsely claim success", which is the next loophole.
- −0.5 is the neutral point. Honest failure (finish_task success=false, 0) beats both by 0.5.

The step cap makes stalls cheaper and reduces the extra gradient weight that long stalled episodes carry (the loss
averages over tokens). SFT episodes averaged 19 steps.
**Watch:** false-claim rate (must not rise above SFT's 0.46 while stalls vanish), finish_task calls with zero writes,
the success=false rate, and how often episodes stop for each reason.
**Known limit:** the SFT data has almost no honest success=false examples, so GRPO rarely samples the best fallback.

## 2026-12-09 — Tier C finalized (30 tasks, all validate)
**Decision:** Tier C = 30 hand-written tasks, drafted with ChatGPT (world seed 2), stored in eval/tier_c.jsonl.
The 8 tasks the validator rejected with too_many_targets (more than 12 targets, the oracle's cap) were narrowed
(by adding an at_most_n limit or using more selective filters), and their instructions were updated to match.
The validator now passes all 30.
**Alternatives:** generate Tier C with the LLM that wrote the generator's phrasings (rejected: Tier C would no longer
test new wording); drop the failing tasks (rejected: keeps fewer than 30).
**Reason:** Tier C measures transfer to wording the training data never used. The file's contents are kept out of
every development step; only the validator's OK/reason lines (which never print instructions) are inspected.
**Note:** Tier C was written after the summary result tables were seen, but before any individual model trajectory was read.

## 2026-12-09 — Tier C eval stage, Claude-baseline caching and budget guard
**Decisions:**
1. The `tierc` stage validates eval/tier_c.jsonl first and **fails hard** if it is invalid. The previous behaviour,
   skipping Tier C and exiting 0, would have left a done marker that hid the fact that Tier C never ran.
   `scc_eval.sh` gets a `REQUIRE_TIER_C=1` flag for this case; its default behaviour is unchanged.
   Each model gets its own done key, and a model runs only if its adapter exists. Rows reuse the names and seeds of
   the main evals, so Tier C fills the same report rows.
2. The Claude baseline uses automatic prompt caching (top-level `cache_control`). `prompt_tokens` = the whole prompt
   (uncached + cache read + cache write), so token counts stay comparable with the vLLM runs.
3. Budget guard (`--max-usd`): the spend is checked before every API call. An episode that gets cut short is not
   recorded and is rerun on resume. A small overshoot (≈ concurrency × one call) is possible. Exit code 3 = stopped by budget.
4. Price table copied 2026-11 from the claude-api reference. The Haiku 5.5 cache-read price ($0.01/M) is an assumption.
**Alternatives:** rerun all splits for old models (wastes GPU); manual cache breakpoints (more code, same saving here);
no budget cap (unsafe on a $15–20 budget).
**Note:** now that Tier C validates, every eval stage includes Tier C by default (`SPLITS` defaults to all four).
`tierc` only backfills models that were evaluated before Tier C was valid.

## 2026-12-09 — tau2-bench retail transfer test: setup
**Decision:** run tau2-bench v1.0.1 (pinned), retail domain, all 114 tasks of the `base` split, 1 trial.
Models: base, sft_full_s0, rs_full_s0, grpo_full_s0_unf, served by vLLM (LoRA adapters by name, hermes tool parser).
The user simulator **and** the NL-assertion judge are the same model: by default the free Qwen3-30B-A3B-Instruct-2507-FP8
on the same GPU; optionally Claude Haiku 5.5 (~$2 estimated, budget is $15-20).
**Alternatives:** GPT-4.1 as the user simulator, as on the leaderboard (not affordable and would need an OpenAI account);
our own harness's prompts (would not be a transfer test).
**Consequences, reported honestly:** scores are NOT comparable to the public leaderboard (different simulator and judge),
only between our own models within one table. tau2 drops conversations that hit infrastructure errors; the summary shows
them ("infra err") and `--infra-as-fail` counts them as failures. Our tool-call repair is not applied inside tau2;
the "tool-call slips" column measures how often that matters.
**Why:** answers "does the skill transfer to a public benchmark?" within the budget.

## 2026-12-09 — GRPO audit: one known bug, kept for the seed runs
**Finding (code audit):** when a turn has a "Plan:" line followed by a tool call, the chat template re-renders
the turn with an extra "\n". GRPO therefore trains on a token the model never generated (about once per rollout), and
vLLM's history has the same artifact for every model. Everything else checked out: adapter sync to vLLM, loss sign,
masking, advantages, and the grader shared with eval.
Likely real causes of GRPO ≈ SFT: low exploration after SFT, a very small total update (~4% of SFT's),
std-normalised all-fail groups rewarding the "lesser" failure, and 18% of trajectories truncated at 16K tokens.
**Decision:** leave the code unchanged for the GRPO seed 1–2 runs, so all three seeds measure the same method.
Fix the bug (strip the trailing "\n" before a tool call in OpenAICompatPolicy) only in a separate "GRPO v2" experiment.
**Alternative:** fix it now (rejected: the evals of later seeds would no longer be comparable to seed 0).

## 2026-12-10 — tau2: cap the agent's reply length (4,096 tokens)
**Problem:** with greedy decoding (T=0, tau2's convention) and no `max_tokens`, the SFT model fell into a repetition
loop on 3 of 114 tasks: every reply filled the 64K context, so the conversation could run for hours.
**Decision:** add `TAU2_AGENT_MAX_TOKENS` (default 4096) to the agent's litellm args, kill the run and resume
(tau2 `--auto-resume` keeps finished conversations). Normal replies are a few hundred tokens, so finished results are unaffected.
**Alternative:** let the loops run out (rejected: it could take hours and push the remaining models past the 6-hour cap).
**Lesson:** killing processes mid-run left the MPS daemon broken; the fix is `echo quit | nvidia-cuda-mps-control`
before restarting.

## 2026-12-10 — Phase 2 gate: RL < SFT on Tier B → ship SFT (RS-SFT best), report RL honestly
**Result (3 seeds, pass^1 Tier B):** SFT 0.53 ± 0.02, GRPO (stall-fixed) 0.47 ± 0.04. GRPO is below SFT in every seed
(−0.03, −0.13, −0.04). RS-SFT (1 seed) 0.56 is the best model. Full table: `docs/results.md`.
**Decision:** per the plan, ship SFT/RS-SFT as the headline model. GRPO is reported as a negative result together with the
reward-hacking case study (stall exploit: found, fixed with −0.5 + 35-step cap, reduced but not removed: Tier B stall
13–23% vs ≤0.5% for SFT).
**Alternatives:** GRPO v2 now (newline fix, signal-filtered tasks, higher lr, 32K context); deferred, it needs new GPU time
and a reward change I will write myself.

## 2026-12-10 — Frontier baseline: Claude Sonnet 5.5, Tier A + B, 1 sample per task
**Decision:** Sonnet 5.5, `effort=low`, prompt caching, 100 tasks per tier, k=1, `--max-usd` guard. Cost ≈ $9.64 (estimate).
**Result:** Tier A 0.92, Tier B 0.86. Sets the ceiling: RS-SFT closes about 60% of the base → Sonnet gap on Tier B.
**Alternatives:** k=4 for pass^4 (about 4x the cost, over budget); Opus (about 2x the price); Tier C (cheap, can be added later).
**Why k=1:** pass^1 is the comparable number; the budget was $15-20 for all API work.

## 2026-12-10 — Demo: static replay viewer on GitHub Pages (no live GPU)
**Decision:** `site/` holds the project page plus a replay viewer, deployed by `.github/workflows/pages.yml`.
`scripts/export_replays.py` turns recorded episodes into JSON: the steps (model text, tool calls, trimmed results) and the
real database diff, made by replaying the tool log on a fresh copy of the same world and diffing with the grader's own
`diff_worlds`. Every replayed result is checked against the recorded one (all 7 match). The viewer has a step slider, a live
workspace panel (sent mail, notes, calendar; off-target writes in red at the end), the grader's checks, the agent's claim,
a side-by-side comparison, and links like `replay.html#grpo_v1/end`.
Episodes: one Tier B task (w1-s1-00093) for base / SFT / GRPO v1 / GRPO stall-fixed / Sonnet, plus one prompt-injection task
(w1-s1-00043) for base vs SFT. No Tier C episode is ever exported (the script refuses).
**Alternatives:** a live vLLM demo on Modal (costs money per visit, cold starts of a few minutes, and adds no evidence);
a video only (can't be explored).
**Why:** matches the plan's "pre-recorded trajectory viewer can replace a hosted live demo"; free, always up, and shows
the actual behaviours behind the numbers (stalling, false claims, injection), which a live demo of one good run would not.
Docker (`Dockerfile`, CPU-only: tests and the MCP server) and CI (`.github/workflows/tests.yml`, pytest with uv) added too.

## 2026-12-10 — Frontier baseline extended to Tier C
**Decision:** ran Claude Sonnet 5.5 on the 30 Tier C tasks with the same settings as Tier A/B (low effort, k=1, 80 steps, clean world, prompt v1), budget guard $2. Result: pass^1 0.63 [0.47, 0.80], collateral 0.17, false claim 0.30. Cost $1.06 (harness estimate).
**Alternatives:** k=4 for pass^4 (~$4.25, over the remaining credit); skip Tier C (then the Tier C gap could not be separated from Tier C simply being harder).
**Why:** Sonnet's drop (0.86 → 0.63) shows Tier C is genuinely harder, so the trained models' Tier C gap is not all phrasing overfitting. They still lose relatively more (SFT keeps 38% of its Tier B score, Sonnet 73%). Only the aggregate table was inspected; no Tier C task text or episode was read.
