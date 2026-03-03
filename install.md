# Unified Video Action Model — Installation & Reproduction Guide

## 1. Clone Repository

```bash
git clone https://github.com/purpleplanetteam/unified-video-action.git
cd unified-video-action
```

---

## 2. Environment Setup

Choose **one** of the two options below.

---

### Option A — Conda (from `environment.yml`) [Recommended]

Recreates the exact environment used for training and evaluation runs.

**Requirements:** Conda (Miniconda or Anaconda) with `mamba`, CUDA 12.1

```bash
# Install mamba for faster dependency resolution (if not already installed)
conda install mamba -c conda-forge

# Create and activate the environment
mamba env create -f environment.yml
conda activate uva
```

Install the package in editable mode (required after environment creation):

```bash
pip install -e .
```

---

### Option B — Manual pip Install

**Requirements:** Python 3.9, CUDA 12.1

```bash
# Create a fresh conda environment
conda create -n uva python=3.9 -y
conda activate uva

# Install PyTorch with CUDA 12.1
conda install pytorch=2.1.0 torchvision=0.16.0 pytorch-cuda=12.1 -c pytorch -c nvidia

# Install core conda dependencies
conda install scipy=1.11 numba=0.60.0 numpy=1.26.4 pandas=2.1 \
    ipykernel=6.23 matplotlib=3.7 av=10.0 pyyaml=6.0 tqdm=4.65 \
    zarr=2.16 numcodecs=0.11 hydra-core=1.2.0 dill=0.3.7 \
    einops=0.6.1 diffusers=0.18.2 gym=0.21.0 timm=0.9.7 \
    cython=0.29 accelerate=1.0.1 boto3=1.33 aiohttp=3.9 \
    aiofiles=23.2 lz4=4.3.3 deepspeed=0.16.3 -c conda-forge

# Install pip-only dependencies
pip install \
    gdown==5.2.0 \
    imagecodecs==2024.12.30 \
    kornia==0.8.0 \
    kornia-rs==0.1.8 \
    opencv-python==4.11.0.86 \
    pygame==2.6.1 \
    pymunk==6.11.1 \
    scikit-image==0.24.0 \
    scipy==1.13.1 \
    shapely==2.0.7 \
    tensorboard==2.19.0 \
    transformers==4.28.0 \
    huggingface_hub==0.25.2 \
    wandb==0.18.3

# Install the package
pip install -e .
```

---

## 3. MuJoCo Setup

MuJoCo 210 is required for simulation environments (PushT, Libero10).

```bash
# Download MuJoCo 210
mkdir -p ~/.mujoco
wget https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
tar -xzf mujoco210-linux-x86_64.tar.gz -C ~/.mujoco

# Add to your shell profile
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mujoco210/bin:/usr/lib/nvidia' >> ~/.bashrc
source ~/.bashrc
```

For headless rendering (server/evaluation without a display):

```bash
# osmesa (headless software rendering)
sudo apt-get install -y libosmesa6-dev
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

---

## 4. Download Pretrained Models

Download the base VAE and MAR image generation models used as initialization for UVA training:

```bash
python unified_video_action/utils/download.py
```

This will populate the `pretrained_models/` folder.

---

## 5. Download Datasets

Place all downloaded datasets in the `data/` folder.

### Simulation Datasets

| Dataset | Source | Download |
|---|---|---|
| PushT | Diffusion Policy | `wget https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip && unzip pusht.zip -d data/` |
| PushT-M | This repo | `gdown 14VqUC_LL411o9F_qdjVZlgiRBjZknw01 -O data/pusht_multitask.zip && unzip data/pusht_multitask.zip -d data/` |
| Libero10 (hdf5) | LIBERO | `gdown 1_6Kc7e-s30MblbX8YjpxSofe9ZRPk3xv -O data/libero_10.zip && unzip data/libero_10.zip -d data/libero_10/` |
| Libero10 (converted) | This repo | `gdown 1cPU2RVAvtukyapcWly8zP1y-dlOEF2ko -O data/libero_10_converted.zip && unzip data/libero_10_converted.zip -d data/libero_10/` |

### Real-World UMI Datasets

```bash
# Download and process UMI multitask datasets
python process_dataset/download_dataset.py
```

For multi-node SLURM systems, see `scripts/training/train_uva_umi_multi_node.sh`.

---

## 6. Download Pretrained Checkpoints (for evaluation)

```bash
# PushT checkpoint
gdown 1OduHcxfc2hqUYSccMQNf9g-vAt-q2UhF -O checkpoints/pusht.ckpt

# PushT-M (multitask) checkpoint
gdown 1ZppZJyQdEdjhu8TIt4ddyaWy_mSdjoAZ -O checkpoints/pusht_multitask.ckpt

# Libero10 checkpoint
gdown 11c2VrmaRp48yw__5A5xpcu8EPzkexHSi -O checkpoints/libero10.ckpt

# UMI Multitask checkpoint (real-robot)
gdown 1rUWtpXReULf8h42P80Go7GeTiZs3irFS -O checkpoints/umi_multitask.ckpt
```

---

## 7. Running Evaluation (Simulation)

Set the OpenGL backend for headless rendering:

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LD_LIBRARY_PATH=~/.mujoco/mujoco210/bin:/usr/lib/nvidia:$LD_LIBRARY_PATH
```

**Evaluate on PushT:**

```bash
CUDA_VISIBLE_DEVICES=0 python eval_sim.py \
    --checkpoint checkpoints/pusht.ckpt \
    --output_dir checkpoints/pusht_results
```

**Evaluate on PushT-M (multitask):**

```bash
CUDA_VISIBLE_DEVICES=0 python eval_sim.py \
    --checkpoint checkpoints/pusht_multitask.ckpt \
    --output_dir checkpoints/pusht_multitask_results
```

**Evaluate on Libero10:**

```bash
CUDA_VISIBLE_DEVICES=0 python eval_sim.py \
    --checkpoint checkpoints/libero10.ckpt \
    --output_dir checkpoints/libero10_results \
    task.env_runner.dataset_path=data/libero_10/libero_10 \
    task.dataset.dataset_path=data/libero_10/libero_10
```

---

## 8. Training

UVA uses a **two-stage training** approach: first train the video generation model, then fine-tune on joint video + action prediction.

### Stage 1 — Train Video Generation Model

**PushT:**

```bash
accelerate launch --num_processes=8 train.py \
    --config-dir=. \
    --config-name=uva_pusht.yaml \
    model.policy.action_model_params.predict_action=False \
    model.policy.selected_training_mode=video_model \
    model.policy.optimizer.learning_rate=1e-4 \
    logging.project=uva \
    hydra.run.dir=checkpoints/uva_pusht_video_model
```

**UMI Multitask (real-robot):**

```bash
accelerate launch --num_processes=8 train.py \
    --config-dir=. \
    --config-name=uva_umi_multi.yaml \
    model.policy.action_model_params.predict_action=False \
    model.policy.selected_training_mode=video_model \
    model.policy.different_history_freq=True \
    model.policy.optimizer.learning_rate=1e-4 \
    task.dataset.dataset_root_dir=${dataset_path} \
    logging.project=uva \
    hydra.run.dir=checkpoints/uva_umi_multitask_video
```

### Stage 2 — Train Joint Video + Action Model

**PushT** (uses Stage 1 checkpoint as pretrained weights):

```bash
accelerate launch --num_processes=8 train.py \
    --config-dir=. \
    --config-name=uva_pusht.yaml \
    model.policy.autoregressive_model_params.pretrained_model_path=checkpoints/uva_pusht_video_model/checkpoints/latest.ckpt \
    model.policy.action_model_params.predict_action=True \
    model.policy.optimizer.learning_rate=1e-4 \
    logging.project=uva \
    hydra.run.dir=checkpoints/uva_pusht_video_action_model
```

**UMI Multitask (real-robot):**

```bash
accelerate launch --num_processes=8 train.py \
    --config-dir=. \
    --config-name=uva_umi_multi.yaml \
    model.policy.autoregressive_model_params.pretrained_model_path=checkpoints/uva_umi_multitask_video/checkpoints/latest.ckpt \
    model.policy.action_model_params.predict_action=True \
    model.policy.use_proprioception=True \
    model.policy.predict_proprioception=True \
    model.policy.shift_action=False \
    model.policy.different_history_freq=True \
    model.policy.optimizer.learning_rate=1e-4 \
    task.dataset.dataset_root_dir=${dataset_path} \
    task.dataset.used_episode_indices_file=${indices_file} \
    logging.project=uva \
    hydra.run.dir=checkpoints/uva_umi_multitask_video_action
```

> **Note:** At least 4 GPUs are recommended for training. The full UMI video + action training on 8 H100 GPUs takes ~2 days per stage.

---

## 9. Real Robot Deployment

**Hardware setup:**
- ARX X5 robot arm — follow [arx5-sdk](https://github.com/real-stanford/arx5-sdk) setup instructions
- UMI hardware (camera, gripper) — see [umi-on-legs assembly guide](https://github.com/real-stanford/umi-on-legs)

**Serve the UVA policy:**

```bash
sh scripts/eval/eval_real.sh
```

Edit `eval_real.sh` to configure checkpoint path and TCP port. The rest of deployment follows the [umi-arx](https://github.com/real-stanford/umi-arx) codebase (checkout `uva` branch).

---

## 10. VS Code Debugging

The `.vscode/launch.json` contains 10 debug configurations for single-GPU runs:

| Config | Description |
|---|---|
| `Eval: Libero10` | Evaluate Libero10 checkpoint (osmesa headless) |
| `Eval: PushT` | Evaluate PushT checkpoint (osmesa headless) |
| `Eval: PushT Multitask` | Evaluate PushT-M checkpoint (osmesa headless) |
| `Train PushT Video Model` | Stage 1 training on PushT (video generation) |
| `Train PushT Video + Action` | Stage 2 training on PushT (joint video + action) |
| `Train PushT Multitask Video Model` | Stage 1 training on PushT-M |
| `Train PushT Multitask Video + Action` | Stage 2 training on PushT-M |
| `Train UMI Video Model` | Stage 1 training on UMI multitask |
| `Train UMI Video + Action Model` | Stage 2 training on UMI multitask |
| `Train Libero10 Video Model` | Stage 1 training on Libero10 |
| `Train Libero10 Video + Action Model` | Stage 2 training on Libero10 |

All configs use the `uva` conda environment.

**Before using:** Verify the Python interpreter path (`/home/zahed/miniconda3/envs/uva/bin/python`) matches your local installation. Update the `python` field in `launch.json` if your conda is in a different location.

Open the project in VS Code, select a config from the **Run and Debug** panel (Ctrl+Shift+D), and press **F5**.

---

## Hardware Requirements

Tested on:

- **GPU** — NVIDIA H100 / A100 (CUDA 12.1)
- **RAM** — 64 GB+ (500 GB+ for UMI dataset processing in shared memory)
- **OS** — Ubuntu 20.04 / 22.04
- **CUDA** — 12.1
- **Python** — 3.9

---

## Troubleshooting

**`mamba` not found**
- Install mamba: `conda install mamba -c conda-forge`
- Or use `conda env create` instead (slower)

**MuJoCo rendering errors**
- For headless servers: `export MUJOCO_GL=osmesa && export PYOPENGL_PLATFORM=osmesa`
- Ensure osmesa is installed: `sudo apt-get install -y libosmesa6-dev`
- Check `LD_LIBRARY_PATH` includes `~/.mujoco/mujoco210/bin`

**`ModuleNotFoundError: unified_video_action`**
- Run `pip install -e .` from the project root with the `uva` env active

**`gdown` download fails**
- The checkpoints are on Google Drive; ensure public access is not blocked
- Use: `pip install gdown && gdown <file_id> -O <output_path>`

**Out of GPU memory**
- Reduce `dataloader.batch_size` in the training command
- Enable gradient checkpointing: `model.policy.autoregressive_model_params.grad_checkpointing=True`
- Use a single GPU: `--num_processes=1`

**WandB not needed**
- Disable WandB: `export WANDB_DISABLED=true` or add `WANDB_DISABLED=true` to the env block in `launch.json`
