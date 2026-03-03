#!/bin/sh
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Absolute paths
ROOT_DIR="/home/zahed/zahed/unified_video_action"
dataset_path="$ROOT_DIR/data/libero_10"
task_name='libero_10'

## STAGE 1: Train video generation model
accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
    --config-dir=. \
    --config-name=uva_libero10.yaml \
    model.policy.action_model_params.predict_action=False \
    model.policy.selected_training_mode=video_model \
    model.policy.optimizer.learning_rate=1e-4 \
    task.dataset.dataset_path=${dataset_path} \
    dataloader.batch_size=8 \
    dataloader.num_workers=4 \
    dataloader.pin_memory=True \
    logging.project=uva_libero10_video \
    hydra.run.dir="checkpoints/libero10_video"

## STAGE 2: Train joint video and action model
# accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
#     --config-dir=. \
#     --config-name=uva_libero10.yaml \
#     model.policy.autoregressive_model_params.pretrained_model_path="checkpoints/libero10_video/checkpoints/latest.ckpt" \
#     model.policy.action_model_params.predict_action=True \
#     model.policy.optimizer.learning_rate=1e-4 \
#     task.dataset.dataset_path=${dataset_path} \
#     dataloader.batch_size=4 \
#     dataloader.num_workers=4 \
#     dataloader.pin_memory=True \
#     logging.project=uva_libero10_action \
#     hydra.run.dir="checkpoints/libero10_video_action"