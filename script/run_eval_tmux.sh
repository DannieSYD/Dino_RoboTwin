#!/usr/bin/env bash
set -euo pipefail

# Usage: bash script/run_eval_tmux.sh [SESSION_NAME]
# Runs DP evaluation in a tmux session and logs to ./logs.

SESSION_NAME=${1:-dp_eval_$(date +%s)}
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${SESSION_NAME}.log"

# Default args (match trained ckpt layout)
TASK_NAME=${TASK_NAME:-beat_block_hammer}
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
CKPT_SETTING=${CKPT_SETTING:-aloha-agilex_clean_50}
EXPERT_DATA_NUM=${EXPERT_DATA_NUM:-50}
SEED=${SEED:-0}
CHECKPOINT_NUM=${CHECKPOINT_NUM:-final}

echo "SESSION_NAME=$SESSION_NAME" > "$LOG_DIR/.last_eval_session"
echo "LOG_FILE=$LOG_FILE" >> "$LOG_DIR/.last_eval_session"

tmux new-session -d -s "$SESSION_NAME"
CMD="bash -lc 'source \"$(conda info --base)/etc/profile.d/conda.sh\" && conda activate robotwin && export CUDA_VISIBLE_DEVICES=0 && python script/eval_policy.py --config policy/DP/deploy_policy.yml --overrides --task_name ${TASK_NAME} --task_config ${TASK_CONFIG} --ckpt_setting ${CKPT_SETTING} --expert_data_num ${EXPERT_DATA_NUM} --seed ${SEED} --checkpoint_num ${CHECKPOINT_NUM} --policy_name DP --instruction_type unseen > \"$PWD/${LOG_FILE#./}\" 2>&1'"
tmux send-keys -t "$SESSION_NAME" "$CMD" C-m

echo "Launched tmux session: $SESSION_NAME"
echo "Logging to: $LOG_FILE"

