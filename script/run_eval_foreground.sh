#!/usr/bin/env bash
set -euo pipefail

# Foreground evaluation runner (no tmux) with live logging (+video)
# Usage examples:
#   bash script/run_eval_foreground.sh --episodes 1  --gpu 0
#   bash script/run_eval_foreground.sh --episodes 100 --gpu 0 --task_config "aloha-agilex_clean_50"

# ---- defaults ----
TASK_NAME="beat_block_hammer"
TASK_CONFIG="aloha-agilex_clean_50"
CKPT_SETTING="aloha-agilex_clean_50"
EXPERT_DATA_NUM=50
SEED=0
CHECKPOINT_NUM="final"
GPU_ID=0
EPISODES=100
VIDEO=1            # 1: on, 0: off
SAFE_NO_PCD=1      # 1: disable point cloud downsample/crop to avoid pytorch3d

# ---- parse args ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --ckpt_setting) CKPT_SETTING="$2"; shift 2;;
    --expert) EXPERT_DATA_NUM="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --ckpt_num|--checkpoint_num) CHECKPOINT_NUM="$2"; shift 2;;
    --gpu) GPU_ID="$2"; shift 2;;
    --episodes) EPISODES="$2"; shift 2;;
    --video) VIDEO="$2"; shift 2;;
    --safe-no-pcd) SAFE_NO_PCD="$2"; shift 2;;
    -h|--help)
      echo "Usage: $0 [--episodes N] [--gpu ID] [--task_config NAME] [--ckpt_setting NAME] [--video 0|1]"; exit 0;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

mkdir -p logs reports

# ---- ensure eval config ----
CFG="task_config/${TASK_CONFIG}.yml"
if [[ -f "$CFG" ]]; then
  if [[ "$VIDEO" == "1" ]]; then
    sed -i -E 's/^eval_video_log:.*/eval_video_log: true/' "$CFG" || true
  else
    sed -i -E 's/^eval_video_log:.*/eval_video_log: false/' "$CFG" || true
  fi
  if [[ "$SAFE_NO_PCD" == "1" ]]; then
    sed -i -E 's/^pcd_down_sample_num:.*/pcd_down_sample_num: 0/' "$CFG" || true
    sed -i -E 's/^pcd_crop:.*/pcd_crop: false/' "$CFG" || true
  fi
else
  echo "[WARN] $CFG not found; proceeding with defaults" >&2
fi

# ---- checkpoint path check ----
CKPT="policy/DP/checkpoints/${TASK_NAME}-${CKPT_SETTING}-${EXPERT_DATA_NUM}-${SEED}/${CHECKPOINT_NUM}.ckpt"
if [[ ! -f "$CKPT" ]]; then
  echo "[FATAL] checkpoint not found: $CKPT" >&2
  exit 1
fi

# ---- conda env ----
if ! command -v conda >/dev/null 2>&1; then
  echo "[FATAL] conda not found in PATH" >&2; exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate robotwin

# ---- run evaluation (foreground, live log) ----
STAMP=$(date +%Y%m%d_%H%M%S)
LOG="logs/full_eval_live_${TASK_NAME}_${TASK_CONFIG}_${STAMP}.log"
echo "[RUN] GPU=$GPU_ID episodes=$EPISODES log=$LOG"
export CUDA_VISIBLE_DEVICES="$GPU_ID" EVAL_TEST_NUM="$EPISODES" PYTHONUNBUFFERED=1
set -o pipefail
python -u script/eval_policy.py \
  --config policy/DP/deploy_policy.yml \
  --overrides \
  --task_name "$TASK_NAME" \
  --task_config "$TASK_CONFIG" \
  --ckpt_setting "$CKPT_SETTING" \
  --expert_data_num "$EXPERT_DATA_NUM" \
  --seed "$SEED" \
  --checkpoint_num "$CHECKPOINT_NUM" \
  --policy_name DP \
  --instruction_type unseen \
  2>&1 | tee "$LOG"

RC=${PIPESTATUS[0]}
echo "[DONE] eval return code=$RC"

# ---- summarize result ----
RES=$(find eval_result/${TASK_NAME}/DP/${TASK_CONFIG} -type f -name '_result.txt' 2>/dev/null | sort | tail -n1 || true)
if [[ -n "$RES" ]]; then
  echo "[RESULT_FILE] $RES"
  tail -n 50 "$RES" || true
  # generate report
  if command -v python >/dev/null 2>&1; then
    python script/generate_success_report.py --task_name "$TASK_NAME" --policy_name DP --task_config "$TASK_CONFIG" --ckpt_setting "$CKPT_SETTING" || true
  fi
else
  echo "[WARN] _result.txt not found yet; check log: $LOG"
fi

echo "[LOG_FILE] $LOG"
exit "$RC"

