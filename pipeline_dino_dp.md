# Data collection
```
bash collect_data.sh ${task_name} ${task_config} ${gpu_id}
# Clean Data Example: bash collect_data.sh beat_block_hammer demo_clean 0
# Radomized Data Example: bash collect_data.sh beat_block_hammer demo_randomized 0
```
# Deploy DP
```
cd policy/DP
pip install zarr==2.12.0 wandb ipdb gpustat dm_control omegaconf hydra-core==1.2.0 dill==0.3.5.1 einops==0.4.1 diffusers==0.11.1 numba==0.56.4 moviepy imageio av matplotlib termcolor sympy
pip install -e .

bash process_data.sh beat_block_hammer demo_clean 50
bash train.sh beat_block_hammer demo_clean 50 0 14 0
bash eval.sh beat_block_hammer demo_clean demo_clean 50 0 0
```

# Deploy DP with DINOv3
```
cd policy/DP

# Option 1: Use modified train.sh script (recommended)
bash train_dinov3_example.sh beat_block_hammer demo_clean 50 0 14 0

# Option 2: Direct python command with DINOv3 config
python train.py --config-name=robot_dp_14_dinov3.yaml \
                task.name=beat_block_hammer \
                task.dataset.zarr_path="data/beat_block_hammer-demo_clean-50.zarr" \
                training.seed=0 \
                training.device="cuda:0" \
                exp_name=beat_block_hammer-robot_dp_dinov3-train \
                logging.mode=online \
                setting=demo_clean \
                expert_data_num=50 \
                head_camera_type=D435

# Option 3: Override config in original train.sh
bash train.sh beat_block_hammer demo_clean 50 0 14 0
# Then manually override config-name in the generated command, or modify train.sh
```



