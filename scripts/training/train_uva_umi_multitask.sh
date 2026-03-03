#!/bin/sh

# --- 1. Environment Optimizations ---
# Disable WandB if you don't want cloud logging (set to 'false' to enable)
export WANDB_DISABLED=true
# Fixes memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
# Fixes huggingface tokenizer warnings/deadlocks
export TOKENIZERS_PARALLELISM=false

# --- 2. Path Definitions ---
# Using variables prevents typos
ROOT_DIR="/home/zahed/zahed/unified_video_action"
DATASET_DIR="/home/zahed/zahed/unified_video_action/data/umi_multitask/zarr"
DATASET_JSON="/home/zahed/zahed/unified_video_action/mini_sample.json"

accelerate launch --num_processes=1 --mixed_precision=bf16 train.py \
  --config-dir=. \
  --config-name=uva_umi_multi.yaml \
  model.policy.action_model_params.predict_action=False \
  model.policy.selected_training_mode=video_model \
  model.policy.different_history_freq=True \
  model.policy.optimizer.learning_rate=1e-4 \
  model.policy.autoregressive_model_params.grad_checkpointing=True \
  task.dataset.dataset_root_dir=/home/zahed/zahed/unified_video_action/data/umi_multitask/zarr \
  task.dataset.used_episode_indices_file=/home/zahed/zahed/unified_video_action/mini_sample.json \
  model.policy.autoregressive_model_params.diffloss_d=3 \
  model.policy.autoregressive_model_params.diffloss_w=512 \
  dataloader.batch_size=1 \
  dataloader.num_workers=0 \
  dataloader.pin_memory=False \
  logging.project=uva_umi_video \
  hydra.run.dir=checkpoints/uva_umi_multitask_video

# Check if Stage 1 succeeded before running Stage 2
if [ $? -ne 0 ]; then
    echo "Stage 1 Failed. Exiting."
    exit 1
fi

accelerate launch --num_processes=1 --mixed_precision=bf16 train.py \
  --config-dir=. \
  --config-name=uva_umi_multi.yaml \
  model.policy.autoregressive_model_params.pretrained_model_path="checkpoints/uva_umi_multitask_video/checkpoints/latest.ckpt" \
  model.policy.selected_training_mode=policy_model \
  model.policy.action_model_params.predict_action=True \
  model.policy.use_proprioception=True \
  model.policy.predict_proprioception=True \
  model.policy.shift_action=False \
  model.policy.different_history_freq=True \
  model.policy.optimizer.learning_rate=1e-4 \
  model.policy.autoregressive_model_params.grad_checkpointing=True \
  model.policy.autoregressive_model_params.diffloss_d=3 \
  model.policy.autoregressive_model_params.diffloss_w=512 \
  task.dataset.dataset_root_dir=${DATASET_DIR} \
  task.dataset.used_episode_indices_file=${DATASET_JSON} \
  dataloader.batch_size=2 \
  dataloader.num_workers=4 \
  dataloader.pin_memory=True \
  logging.project=uva_umi_action \
  hydra.run.dir="checkpoints/uva_umi_multitask_video_action"
