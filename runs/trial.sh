#!/bin/bash

# Smoke-test version of speedrun.sh — designed for a single H100 on vast.ai.
# Goal: exercise the whole pipeline (tokenizer -> pretrain -> SFT -> report) in
# ~20–30 min and ~$1–3, to validate the setup before paying for an 8xH100 run.
#
# Launch with:
#   tmux new -s trial
#   bash runs/trial.sh 2>&1 | tee runs/trial.log
#   # detach with Ctrl-b d, reattach with `tmux attach -t trial`

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

# -----------------------------------------------------------------------------
# Python venv setup with uv
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

WANDB_RUN="${WANDB_RUN:-dummy}"

python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Tokenizer — only need a few shards since we're not aiming for quality
# 4 shards == ~1B chars, enough to train a tokenizer that won't OOM or break.
python -m nanochat.dataset -n 4
# Kick off ~6 more shards in background for the (tiny) pretraining run.
python -m nanochat.dataset -n 10 &
DATASET_DOWNLOAD_PID=$!
python -m scripts.tok_train
python -m scripts.tok_eval

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# -----------------------------------------------------------------------------
# Base model — depth=6 is a ~14M-param toy. With --num-iterations=200 this
# finishes in a few minutes on 1xH100. We disable the slow CORE eval and
# intermediate sampling since they don't tell us anything at this scale.
#
# --nproc_per_node=1 because we're on a single H100. fp8 still works on H100.
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=6 \
    --num-iterations=200 \
    --device-batch-size=16 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --eval-every=100 \
    --fp8 \
    --run="$WANDB_RUN" \
    --model-tag="trial"

torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- \
    --device-batch-size=16

# -----------------------------------------------------------------------------
# SFT — keep the conversation-token training step so we exercise that path too.
curl -L -o "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --device-batch-size=16 \
    --run="$WANDB_RUN"
torchrun --standalone --nproc_per_node=1 -m scripts.chat_eval -- -i sft

# -----------------------------------------------------------------------------
python -m nanochat.report generate

echo
echo "=== Trial complete ==="
echo "Report: $NANOCHAT_BASE_DIR/report/report.md (also copied to repo root)"
echo "Try: python -m scripts.chat_cli -p 'Why is the sky blue?'"
