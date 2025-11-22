RoboTwin 2.0 — DP Baseline Evaluation (100 episodes + videos)
=============================================================

This guide shows a clean, repeatable way to evaluate the DP baseline using your trained checkpoint, produce a 100‑episode success rate, and export videos. It includes both foreground (no tmux) and background (tmux + auto‑monitoring) workflows.

0) Prerequisites (once)
- Activate conda env:
  - `source "$(conda info --base)/etc/profile.d/conda.sh"`
  - `conda activate robotwin`
- FFmpeg + libiconv (video):
  - `conda install -y -c conda-forge ffmpeg libiconv`
- Optional: curobo / pytorch3d (not required to run).

1) Assets (once)
- Download + fix paths: `bash script/_download_assets.sh`

2) Task config for evaluation
- Create (if absent): `bash task_config/create_task_config.sh aloha-agilex_clean_50`
- In `task_config/aloha-agilex_clean_50.yml`:
  - `eval_video_log: true` (export videos)
  - `pcd_down_sample_num: 0` and `pcd_crop: false` (avoid pytorch3d; enable later if installed)

3) Checkpoint placement
- Pattern: `policy/DP/checkpoints/{task}-{ckpt_setting}-{expert}-{seed}/{checkpoint_num}.ckpt`
- Example used here:
  - `policy/DP/checkpoints/beat_block_hammer-aloha-agilex_clean_50-50-0/final.ckpt`

4) Foreground evaluation (no tmux, live log)
- Smoke (1 ep): `bash script/run_eval_foreground.sh --episodes 1 --gpu 0`
- Full (100 ep + video): `bash script/run_eval_foreground.sh --episodes 100 --gpu 0`
- Outputs:
  - Success rate: `eval_result/beat_block_hammer/DP/aloha-agilex_clean_50/aloha-agilex_clean_50/<ts>/_result.txt`
  - Videos: same folder under `video/`
  - Report: `reports/success_DP_beat_block_hammer_aloha-agilex_clean_50_*.md`

5) Background evaluation (tmux + auto monitor + auto retry)
- One command: `bash script/auto_eval_100.sh`
- Behavior: launches evaluation in tmux (100 ep), monitors every 60s, retries on stall/error (max 3). On success prints result file and generates report.

6) Included scripts
- `script/run_eval_foreground.sh` — Foreground evaluation (no tmux), real‑time logs.
- `script/auto_eval_100.sh` — One‑shot background launcher (tmux + monitor + retry + report).
- `script/run_eval_tmux.sh` — Launch a single tmux evaluation run.
- `script/tmux_eval_watch.sh` — Monitor and auto‑retry, then generate report.
- `script/generate_success_report.py` — Convert _result.txt into a concise Markdown report.

7) Troubleshooting
- ffmpeg/libiconv errors → `conda install -y -c conda-forge ffmpeg libiconv`.
- No progress/log seems stuck → foreground path uses `python -u` (unbuffered) so logs stream in real time.
- pytorch3d missing → keep `pcd_down_sample_num: 0`, `pcd_crop: false`.
- curobo missing → code falls back to Mplib planner automatically.
- Wrong ckpt path → must match the 4‑tuple pattern in Section 3.
- Quoting pitfalls → keep `aloha-agilex_clean_50` as one token (quote it if editing commands).

8) Quick commands
- 1 ep: `bash script/run_eval_foreground.sh --episodes 1 --gpu 0`
- 100 ep: `bash script/run_eval_foreground.sh --episodes 100 --gpu 0`
- Background auto: `bash script/auto_eval_100.sh`

