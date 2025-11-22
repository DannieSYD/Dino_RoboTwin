#!/usr/bin/env bash
set -euo pipefail

# This script launches a 100-episode DP evaluation in tmux and monitors it
# Usage: bash script/auto_eval_100.sh
# Optional env overrides: GPU_ID, EPISODES, EXPERT_DATA_NUM, SEED, CHECKPOINT_NUM

TASK_NAME=${TASK_NAME:-beat_block_hammer}
TASK_CONFIG=${TASK_CONFIG:-aloha-agilex_clean_50}
CKPT_SETTING=${CKPT_SETTING:-aloha-agilex_clean_50}
EXPERT_DATA_NUM=${EXPERT_DATA_NUM:-50}
SEED=${SEED:-0}
CHECKPOINT_NUM=${CHECKPOINT_NUM:-final}
GPU_ID=${GPU_ID:-0}
EPISODES=${EPISODES:-100}

# Kill any previous dp_eval_* sessions (optional cleanup)
tmux ls 2>/dev/null | awk '/dp_eval_/ {print $1}' | sed 's/://g' | xargs -r -n1 tmux kill-session -t || true

# Run the watch script (does tmux launch + monitoring + auto-retry + report)
TASK_NAME="$TASK_NAME" \
TASK_CONFIG="$TASK_CONFIG" \
CKPT_SETTING="$CKPT_SETTING" \
EXPERT_DATA_NUM="$EXPERT_DATA_NUM" \
SEED="$SEED" \
CHECKPOINT_NUM="$CHECKPOINT_NUM" \
GPU_ID="$GPU_ID" \
EPISODES="$EPISODES" \
bash script/tmux_eval_watch.sh

