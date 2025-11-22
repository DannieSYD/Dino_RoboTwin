# How to Push to Your Own GitHub Repository

## Step 1: Create a New Repository on GitHub

1. Go to https://github.com/new
2. Choose a repository name (e.g., `RoboTwin-DINOv3` or `RoboTwin-Modified`)
3. Set it to **Public** or **Private** (your choice)
4. **DO NOT** initialize with README, .gitignore, or license (we already have these)
5. Click "Create repository"

## Step 2: Change the Remote URL

After creating your repo, GitHub will show you the repository URL. Use one of these methods:

### Method A: Change the existing remote (Recommended)
```bash
cd /data1/dannie/projects/RoboTwin

# Replace YOUR_USERNAME and YOUR_REPO_NAME with your actual values
git remote set-url origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Verify the change
git remote -v
```

### Method B: Add a new remote (if you want to keep both)
```bash
cd /data1/dannie/projects/RoboTwin

# Add your new remote
git remote add myorigin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Push to your remote
git push -u myorigin main
```

## Step 3: Stage and Commit Your Changes

```bash
cd /data1/dannie/projects/RoboTwin

# Check what files have changed
git status

# Add all your new files and modifications
git add policy/DP/diffusion_policy/model/vision/dinov3_encoder.py
git add policy/DP/diffusion_policy/model/vision/model_getter.py
git add policy/DP/diffusion_policy/model/vision/multi_image_obs_encoder.py
git add policy/DP/diffusion_policy/config/robot_dp_*_dinov3.yaml
git add policy/DP/train_dinov3_example.sh
git add policy/DP/DINOV3_README.md
git add policy/DP/MEMORY_TIPS.md

# Or add everything at once (if you want to commit all changes)
# git add .

# Commit your changes
git commit -m "Add DINOv3 encoder support for DP policy

- Added DINOv3 (DINOv2) encoder with convolutional projection
- Updated MultiImageObsEncoder to handle feature grids
- Added config files for DINOv3 training
- Reduced default batch size to avoid OOM
- Added documentation and memory optimization tips"
```

## Step 4: Push to Your Repository

```bash
# Push to your repository
git push -u origin main

# If you used Method B (new remote), use:
# git push -u myorigin main
```

## Step 5: Update README (Optional but Recommended)

Add a note in your README about the modifications:

```markdown
## Modifications

This repository includes modifications to the original RoboTwin project:

- **DINOv3 Encoder Integration**: Added support for DINOv2 vision encoder with convolutional projection layer
- **Memory Optimizations**: Reduced default batch sizes and added gradient accumulation support
- See `policy/DP/DINOV3_README.md` for details

## Acknowledgments

This project is based on [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) by Tianxing Chen et al.
Original paper: [RoboTwin 2.0](https://arxiv.org/abs/2506.18088)
```

## Troubleshooting

### If you get "remote origin already exists" error:
```bash
# Remove the old remote
git remote remove origin

# Add your new remote
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### If you need to authenticate:
```bash
# Use GitHub CLI (if installed)
gh auth login

# Or use personal access token
# When prompted for password, use a GitHub Personal Access Token
# Create one at: https://github.com/settings/tokens
```

### If you want to keep the original remote for reference:
```bash
# Rename the original remote
git remote rename origin upstream

# Add your new remote
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

## Quick One-Liner (After Creating Repo)

```bash
cd /data1/dannie/projects/RoboTwin && \
git remote set-url origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git && \
git add . && \
git commit -m "Add DINOv3 encoder support" && \
git push -u origin main
```

