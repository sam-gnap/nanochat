#!/bin/bash

# d12 "dress rehearsal" — a 12-layer model on a single H100.
# Karpathy's recommended iteration scale: big enough that SFT teaches it real
# behavior, small enough to finish in ~1 hr and cost ~$2-3 on vast.ai.
#
# Use this to validate your end-to-end workflow (including SFT on custom data,
# if you swap that in) before committing to a full 8xH100 d24 speedrun.
#
# Launch:
#   bash runs/d12.sh 2>&1 | tee runs/d12.log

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
# Tokenizer (same as speedrun — 8 shards is the standard for the BPE)
python -m nanochat.dataset -n 8
# Kick off ~25 more shards in background while tokenizer trains.
# d12 at default Chinchilla ratio (12 tokens/param) needs ~1B training tokens,
# which is ~20 shards. 25 gives buffer for the val shard + bestfit packing.
python -m nanochat.dataset -n 25 &
DATASET_DOWNLOAD_PID=$!
python -m scripts.tok_train
python -m scripts.tok_eval

echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# -----------------------------------------------------------------------------
# Base model — depth=12. Don't override --num-iterations; let it auto-compute
# from --target-param-data-ratio (default 12, ~Chinchilla compute-optimal).
# This is the difference between a "smoke test" model and a "real" model:
# the trial used --num-iterations=200 just to prove the pipeline worked.
#
# --eval-every=250 (default) gives you a meaningful val_bpb curve.
# Still skipping CORE metric and sampling since both are slow and a d12 won't
# move the CORE needle anyway (CORE is for GPT-2-scale models).
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=12 \
    --device-batch-size=16 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --fp8 \
    --run="$WANDB_RUN" \
    --model-tag="d12"

torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- \
    --device-batch-size=16

# -----------------------------------------------------------------------------
# SFT — same default mixture as speedrun. If you want to inject your own data,
# edit scripts/chat_sft.py:166-174 to add a CustomJSON(filepath=...) entry.
curl -L -o "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" \
    https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl

torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --device-batch-size=16 \
    --run="$WANDB_RUN"
torchrun --standalone --nproc_per_node=1 -m scripts.chat_eval -- -i sft

# -----------------------------------------------------------------------------
python -m nanochat.report generate

echo
echo "=== d12 run complete ==="
echo "Report: $NANOCHAT_BASE_DIR/report/report.md (also copied to repo root)"
echo "Chat:   python -m scripts.chat_cli -p 'Why is the sky blue?'"
echo "Web UI: python -m scripts.chat_web"
