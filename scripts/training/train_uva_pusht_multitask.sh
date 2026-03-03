#!/bin/sh
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Absolute path to avoid Hydra resolution errors
ROOT_DIR="/home/zahed/zahed/unified_video_action"
DATA_PATH="$ROOT_DIR/data/pusht_multitask/pusht_multitask"
task_name='pusht_multitask'

## STAGE 1: Train video generation model
accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
    --config-dir=. \
    --config-name=uva_pusht.yaml \
    model.policy.action_model_params.predict_action=False \
    model.policy.selected_training_mode=video_model \
    task.dataset.dataset_path=$DATA_PATH \
    task.dataset.dataset_type=multitask \
    task.env_runner.fix_goal=False \
    dataloader.batch_size=8 \
    dataloader.num_workers=4 \
    dataloader.pin_memory=True \
    logging.project=uva_${task_name}_video \
    hydra.run.dir="checkpoints/pusht_multitask_video"


## STAGE 2: Train joint video and action model
# accelerate launch --num_processes=1 --mixed_precision=fp16 train.py \
#     --config-dir=. \
#     --config-name=uva_pusht.yaml \
#     model.policy.autoregressive_model_params.pretrained_model_path="checkpoints/pusht_multitask_video/checkpoints/latest.ckpt" \
#     model.policy.action_model_params.predict_action=True \
#     task.dataset.dataset_path=$DATA_PATH \
#     task.dataset.dataset_type=multitask \
#     task.env_runner.fix_goal=False \
#     dataloader.batch_size=4 \
#     dataloader.num_workers=4 \
#     dataloader.pin_memory=True \
#     logging.project=uva_${task_name}_action \
#     hydra.run.dir="checkpoints/pusht_multitask_video_action"