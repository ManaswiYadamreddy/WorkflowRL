#!/bin/bash
# One-time setup on the SCC LOGIN node (scc1), from the repo root:
#     bash scripts/scc_setup.sh
# Safe to run again (each step skips what is already done). Takes ~15-30 min (downloads ~20 GB).
#
# What it does:
#   1. prints where things go (all caches under $CACHE_DIR on /projectnb, not $HOME)
#   2. installs uv into ~/.local/bin (if missing)
#   3. creates the project environment with the training extra (torch, transformers, peft, openai, anthropic)
#   4. creates a SEPARATE venv for vLLM (vLLM pins its own torch version)
#   5. downloads the base model (and the smoke-test model) into $HF_HOME
#   6. runs the CPU test suite and a tiny data generation + validation
# Settings (paths, model, versions) come from scripts/scc_env.sh.
set -euo pipefail
source scripts/scc_env.sh

step () { echo; echo "=== $* ==="; }

step "1. Paths"
echo "Repo: $(pwd)   Caches: $CACHE_DIR   (needs ~25 GB: models, torch + vLLM environments)"

step "2. uv"
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin (alternative: pip install --user uv)
fi
uv --version

step "3. Project environment (uv sync --extra train)"
# uv downloads its own Python 3.12 into $UV_PYTHON_INSTALL_DIR (the SCC's python3 modules are only 3.8/3.9).
uv python install 3.12
uv sync --frozen --extra train
$UVR python -c "import torch, transformers, peft; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__)"

step "4. vLLM $VLLM_VERSION in its own venv: $VLLM_VENV"
if [ ! -x "$VLLM_VENV/bin/vllm" ]; then
    uv venv --python 3.12 "$VLLM_VENV"
    BACKEND=(); [ -n "$TORCH_BACKEND" ] && BACKEND=(--torch-backend "$TORCH_BACKEND")
    uv pip install --python "$VLLM_VENV/bin/python" "vllm==$VLLM_VERSION" "${BACKEND[@]}"
fi
"$VLLM_VENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, 'cuda build', torch.version.cuda)"

step "5. Models into $HF_HOME"
for m in "$BASE_MODEL" "$SMOKE_MODEL"; do
    # `hf` is huggingface_hub's CLI (the newer name of huggingface-cli); it ships with transformers.
    $UVR hf download "$m" > /dev/null && echo "have $m"
done
du -sh "$HF_HOME" || true

step "6. Tests (CPU) and a tiny data check"
$UVR pytest -q
mkdir -p data/setup_check
$UVR python -m workflowrl.tasks.generator --split train --n 5 --seed 0 --out data/setup_check/train.jsonl
$UVR python -m workflowrl.harness.validate_tasks data/setup_check/train.jsonl
if [ -f "$TIER_C" ]; then $UVR python -m workflowrl.harness.validate_tasks "$TIER_C"; else echo "(no $TIER_C yet)"; fi

step "Done"
echo "Next: check the GPU driver supports the CUDA build printed above (on a GPU node: nvidia-smi)."
echo "Then: scripts/run_all.sh --smoke --through all   (tests the whole chain with a 0.5B model)"
