# Frontier (Claude) baseline: caching, cost, budget

The frontier baseline runs a Claude model through the Anthropic Messages API on our tasks
(`--policy anthropic`, `AnthropicPolicy` in `src/workflowrl/harness/policies.py`). It costs real money, so:

- **Prompt caching.** Every request sends `cache_control={"type": "ephemeral"}` (automatic caching: the API
  caches the request up to its last block). Step n+1 of an episode resends step n's whole prompt plus the new
  tool result, so from the 2nd step on most of the prompt is a cache *read* (~1/20 of the input price)
  instead of full-price input. Writes cost 1.25x input (5-minute cache). A prompt shorter than the model's
  minimum cacheable length is silently not cached: check `cache_read_input_tokens` in `episodes.jsonl`.
- **Cost tracking.** `src/workflowrl/harness/api_cost.py` has the price table (USD per 1M tokens, copied
  2026-11; the Haiku cache-read price is an assumption) and `cost_usd(usage, model)`. Each episode's log line
  shows its cost and the running total; the run ends with the total and $ per finished episode.
  These are estimates from token counts; the Console's bill is the truth.
- **Budget.** `--max-usd X` stops the run once X dollars are spent *in this invocation*: no new API call is
  made, finished episodes are kept, episodes cut short are not recorded (a rerun resumes them), exit code 3.
  Calls already in flight finish, so the total can go over X by about `concurrency` x one call.

## Credentials (never on the command line)

On your laptop: `ant auth login` (browser sign-in; the SDK picks it up), or put the key in the repo's key file
`~/.config/workflowrl/anthropic_key` (`chmod 600`) and load it into the environment the way the SCC jobs do
(`scripts/jobs/sft_data.sh`):
```bash
export ANTHROPIC_API_KEY=$(cat ~/.config/workflowrl/anthropic_key)
```
Do not type the key itself into a command (shell history, `ps`, `qsub -v` all show it).

## Pilot: 5 Tier B episodes with Claude Sonnet 5.5 at low effort, capped at $1

```bash
uv run --with anthropic python -m workflowrl.harness.run --tasks data/fast2/tier_b.jsonl --split tier_b \
    --policy anthropic --model claude-sonnet-5-5 --effort low --k 1 --limit 5 --concurrency 1 --max-usd 1 \
    --run-name pilot_sonnet55_tier_b
```
(`data/fast2/tier_b.jsonl` comes from the data stage; copy it from the SCC or regenerate it locally.)

It prints, at the end, e.g.
`API cost of this invocation: $C over N calls, 5 finished episodes ($c per finished episode)`.

**Extrapolate** to 100 tasks x 1 sample: `cost ~= 100 x c` (= 20 x C). Five episodes are a small sample
(tasks differ in difficulty and length), so budget about 1.5x that, and set `--max-usd` to it for the full run:
```bash
uv run --with anthropic python -m workflowrl.harness.run --tasks data/fast2/tier_b.jsonl --split tier_b \
    --policy anthropic --model claude-sonnet-5-5 --effort low --k 1 --concurrency 4 --max-usd <1.5 x 100 x c> \
    --run-name pilot_sonnet55_tier_b
```
Using the same `--run-name` resumes the pilot (its 5 episodes are not paid for again). For pass^4, `--k 4`
costs about 4x. Also check in the pilot's `episodes.jsonl` that `usage.cache_read_input_tokens` is well above
zero; if it is zero, caching is not happening and the estimate is for an uncached run.
