#!/bin/sh
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Absolute paths
ROOT_DIR="/home/zahed/zahed/unified_video_action"
dataset_path="/home/zahed/zahed/unified_video_action/data/pusht/pusht_cchi_v7_replay.zarr"
task_name='pusht'

## STAGE 1: Train video generation model
accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
    --config-dir=. \
    --config-name=uva_pusht.yaml \
    model.policy.action_model_params.predict_action=False \
    model.policy.selected_training_mode=video_model \
    model.policy.optimizer.learning_rate=1e-4 \
    task.dataset.dataset_path=${dataset_path} \
    dataloader.batch_size=8 \
    dataloader.num_workers=2 \
    dataloader.pin_memory=True \
    logging.project=uva_pusht_video \
    hydra.run.dir="checkpoints/uva_pusht_video_model"

## STAGE 2: Train joint video and action model
# accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
#     --config-dir=. \
#     --config-name=uva_pusht.yaml \
#     model.policy.autoregressive_model_params.pretrained_model_path="checkpoints/uva_pusht_video_model/checkpoints/latest.ckpt" \
#     model.policy.action_model_params.predict_action=True \
#     model.policy.optimizer.learning_rate=1e-4 \
#     task.dataset.dataset_path=${dataset_path} \
#     dataloader.batch_size=8 \
#     dataloader.num_workers=6 \
#     dataloader.pin_memory=True \
#     logging.project=uva_pusht_action \
#     hydra.run.dir="checkpoints/uva_pusht_video_action_model"