#!/usr/bin/env bash
set -euo pipefail

# Parameters (override via env)
TASK_NAME=${TASK_NAME:-beat_block_hammer}
TASK_CONFIG=${TASK_CONFIG:-aloha-agilex_clean_50}
CKPT_SETTING=${CKPT_SETTING:-aloha-agilex_clean_50}
EXPERT_DATA_NUM=${EXPERT_DATA_NUM:-50}
SEED=${SEED:-0}
CHECKPOINT_NUM=${CHECKPOINT_NUM:-final}
GPU_ID=${GPU_ID:-0}
EPISODES=${EPISODES:-100}

MAX_RESTARTS=${MAX_RESTARTS:-3}
STALL_LIMIT=${STALL_LIMIT:-2}
CHECK_INTERVAL=${CHECK_INTERVAL:-60}

mkdir -p logs reports

# Ensure eval is video-on and avoids pytorch3d requirement unless user installed it
if [ -f "task_config/${TASK_CONFIG}.yml" ]; then
  sed -i -E 's/^eval_video_log:.*/eval_video_log: true/' "task_config/${TASK_CONFIG}.yml" || true
  sed -i -E 's/^pcd_down_sample_num:.*/pcd_down_sample_num: 0/' "task_config/${TASK_CONFIG}.yml" || true
  sed -i -E 's/^pcd_crop:.*/pcd_crop: false/' "task_config/${TASK_CONFIG}.yml" || true
fi

CKPT="policy/DP/checkpoints/${TASK_NAME}-${CKPT_SETTING}-${EXPERT_DATA_NUM}-${SEED}/${CHECKPOINT_NUM}.ckpt"
if [ ! -f "$CKPT" ]; then
  echo "[FATAL] checkpoint not found: $CKPT" >&2
  exit 1
fi

SUMMARY="reports/auto_eval_summary_${TASK_NAME}_${TASK_CONFIG}_$(date +%Y%m%d_%H%M%S).txt"
echo "[AUTO-EVAL] task=${TASK_NAME} config=${TASK_CONFIG} ckpt_setting=${CKPT_SETTING} episodes=${EPISODES}" | tee "$SUMMARY"

restart=0
while [ $restart -le $MAX_RESTARTS ]; do
  stamp=$(date +%s)
  session="dp_eval_${stamp}"
  log="logs/eval_${TASK_NAME}_${TASK_CONFIG}_${stamp}.log"
  echo "[RUN] start session=$session log=$log (try ${restart}/${MAX_RESTARTS})" | tee -a "$SUMMARY"

  out=$(bash script/run_eval_tmux.sh "$session" "$log")
  echo "$out" | tee -a "$SUMMARY"

  stall=0
  last_size=0
  for i in $(seq 1 10); do
    sleep "$CHECK_INTERVAL"
    if ! tmux has-session -t "$session" 2>/dev/null; then
      echo "[INFO] tmux session ended early." | tee -a "$SUMMARY"
      break
    fi

    cur_size=$(stat -c%s "$log" 2>/dev/null || echo 0)
    if [ "$cur_size" -le "$last_size" ]; then
      stall=$((stall+1))
      echo "[MON] ${i}/10 no growth (size=$cur_size) stall=$stall" | tee -a "$SUMMARY"
    else
      echo "[MON] ${i}/10 growth (size=$cur_size)" | tee -a "$SUMMARY"
      stall=0
    fi
    last_size=$cur_size
    tail -n 8 "$log" || true

    if grep -Ei "Traceback|Error:|Exception:|Segmentation fault|Killed|CUDA error" "$log" >/dev/null 2>&1; then
      echo "[ERR] fatal pattern detected -> kill & retry" | tee -a "$SUMMARY"
      tmux kill-session -t "$session" || true
      restart=$((restart+1))
      continue 2
    fi

    if [ "$stall" -ge "$STALL_LIMIT" ]; then
      echo "[ERR] stalled -> kill & retry" | tee -a "$SUMMARY"
      tmux kill-session -t "$session" || true
      restart=$((restart+1))
      continue 2
    fi

    if grep -Ei "Success rate" "$log" >/dev/null 2>&1 ; then
      echo "[OK] success-rate detected in log" | tee -a "$SUMMARY"
      tmux kill-session -t "$session" || true
      break 2
    fi

    res=$(find eval_result/${TASK_NAME}/DP/${TASK_CONFIG} -type f -name "_result.txt" 2>/dev/null | sort | tail -n1 || true)
    if [ -n "$res" ]; then
      echo "[OK] result file: $res" | tee -a "$SUMMARY"
      tail -n 10 "$res" | tee -a "$SUMMARY"
      tmux kill-session -t "$session" || true
      break 2
    fi
  done
done

res=$(find eval_result/${TASK_NAME}/DP/${TASK_CONFIG} -type f -name "_result.txt" 2>/dev/null | sort | tail -n1 || true)
if [ -z "$res" ]; then
  echo "[FAIL] no result produced after ${MAX_RESTARTS} retries." | tee -a "$SUMMARY"
  exit 2
fi

echo "[DONE] result file: $res" | tee -a "$SUMMARY"
echo "===== RESULT =====" | tee -a "$SUMMARY"
tail -n 20 "$res" | tee -a "$SUMMARY"

python script/generate_success_report.py \
  --task_name "$TASK_NAME" \
  --policy_name DP \
  --task_config "$TASK_CONFIG" \
  --ckpt_setting "$CKPT_SETTING" | tee -a "$SUMMARY" || true

echo "[DONE] report generated under reports/" | tee -a "$SUMMARY"
echo "[HINT] See videos under eval_result/${TASK_NAME}/DP/${TASK_CONFIG}/${CKPT_SETTING}/*/video/" | tee -a "$SUMMARY"
echo "[SUMMARY_FILE] $SUMMARY" | tee -a "$SUMMARY"
