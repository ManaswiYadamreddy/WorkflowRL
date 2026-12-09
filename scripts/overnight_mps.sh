#!/bin/bash
# Run the whole FAST pipeline unattended on ONE GPU, inside an interactive (OnDemand desktop) session.
#
# Usage (in the desktop session's terminal, from the repo root):
#     mkdir -p logs
#     nohup scripts/overnight_mps.sh > logs/overnight.log 2>&1 &
#     tail -f logs/overnight.log          # watch it (Ctrl-C stops only the tail, not the run)
# Extra arguments are passed on to run_all.sh, e.g.
#     nohup scripts/overnight_mps.sh --stages sft,sfteval,report > logs/overnight.log 2>&1 &
#
# RESUMING: just run the same command again (also in a new session). Every finished step leaves a marker in
# $RUNS_DIR/.done/ and is skipped; an unfinished eval continues from its episodes.jsonl and GRPO continues from
# its last saved iteration. (--redo ignores the markers, but evals still resume from old episodes: see
# docs/running_on_scc.md.)
#
# Why MPS? SCC GPUs are in "Exclusive Process" mode: only ONE process may use the GPU at a time. GRPO needs
# TWO on the same GPU (the vLLM server that generates rollouts + the trainer). NVIDIA MPS (Multi-Process
# Service) is a small daemon that owns the GPU; our processes talk to the daemon, so the GPU sees one process.
#
# Never start GPU work over ssh: SCC kills GPU processes that are not inside a batch/interactive job.
set -uo pipefail

# ---------- a. go to the repo root ----------
cd "$(dirname "$0")/.." || exit 1
unset SGE_O_WORKDIR    # interactive sessions set it to an unrelated folder; job scripts would cd there
echo "overnight_mps.sh started $(date '+%Y-%m-%d %H:%M:%S') in $(pwd)  (args: $*)"

# ---------- b. NVIDIA MPS: reuse a running daemon or start one ----------
if [ -z "${TMPDIR:-}" ]; then
    echo "ERROR: TMPDIR is not set. Run this inside the interactive GPU session (it sets TMPDIR)."; exit 1
fi
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe   # where processes find the daemon
export CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log     # the daemon's logs (look here if something fails)
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_up () { echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; }
if mps_up; then
    echo "MPS daemon already running in $CUDA_MPS_PIPE_DIRECTORY: reusing it"
else
    # Started with the session's own CUDA_VISIBLE_DEVICES (e.g. 2 = the node's GPU index), so the daemon
    # serves exactly this session's GPU.
    echo "Starting the MPS daemon (session CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
    nvidia-cuda-mps-control -d || { echo "ERROR: could not start nvidia-cuda-mps-control"; exit 1; }
    sleep 2
    mps_up || { echo "ERROR: MPS daemon does not answer; see $CUDA_MPS_LOG_DIRECTORY"; exit 1; }
fi
# Inside MPS the GPU is renumbered from 0. Keeping the session's value (e.g. 2) fails with
# "not a valid GPU ID in the MPS visible set". With 0, run_all.sh sees 1 GPU and sets GRPO_GPUS=1.
export CUDA_VISIBLE_DEVICES=0
# To stop the daemon by hand (not needed: it ends with the session):
#     echo quit | nvidia-cuda-mps-control      (with the same CUDA_MPS_PIPE_DIRECTORY exported)

# ---------- c. sanity check: can two CUDA processes share the GPU? ----------
echo "Sanity check: two CUDA processes at once..."
(
    source scripts/scc_env.sh
    ready=$TMPDIR/mps_check_ready.$$
    rm -f "$ready"
    # process 1: grabs the GPU, says it is ready, then holds it for up to 5 minutes
    $UVR python -c "import torch, time; torch.zeros(1, device='cuda'); open('$ready', 'w').close(); time.sleep(300)" &
    holder=$!
    for _ in $(seq 1 120); do [ -f "$ready" ] && break; kill -0 "$holder" 2>/dev/null || break; sleep 1; done
    if [ ! -f "$ready" ]; then echo "first CUDA process failed to start"; kill "$holder" 2>/dev/null; exit 1; fi
    # process 2: must ALSO get the GPU while process 1 still holds it
    $UVR python -c "import torch; torch.zeros(1, device='cuda'); print('second CUDA process OK')"
    status=$?
    kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null; rm -f "$ready"
    exit $status
)
if [ $? -ne 0 ]; then
    echo "ERROR: two processes cannot share the GPU (MPS not working). GRPO would fail; not starting the run."
    echo "       Check: nvidia-smi, the daemon logs in $CUDA_MPS_LOG_DIRECTORY, and that CUDA_VISIBLE_DEVICES=0."
    exit 1
fi
echo "Sanity check passed."

# ---------- d. the pipeline ----------
start=$(date '+%Y-%m-%d %H:%M:%S')
echo "=== run_all.sh --local --fast --through all $*   started $start ==="
scripts/run_all.sh --local --fast --through all "$@"
status=$?
echo "=== started $start, ended $(date '+%Y-%m-%d %H:%M:%S'), exit status $status ==="
[ $status -eq 0 ] && echo "All done. Report: runs/fast2/report_all.md (or \$RUNS_DIR/report_all.md)" \
                  || echo "A step failed (see its logs/wrl_<step>.local.log). Rerun the same command to resume."
# e. The MPS daemon is left running on purpose (harmless; it ends with the session).
exit $status
