#!/usr/bin/env bash
set -euo pipefail

# Manuscript configuration: 7-channel RGB + four directional high-pass depth priors.
# The model is trained from scratch for 200 epochs without accessing the test split.
cd "$(dirname "$0")"

: "${DATA_DIR:?Set DATA_DIR to the prepared dataset root.}"
EXPERIMENT_DIR="${EXPERIMENT_DIR:-./experiments}"
GPU_ID="${GPU_ID:-0}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python train_joint_direct.py \
    --dir_data "$DATA_DIR" \
    --data_name DEM \
    --split_json data_json/dem_data.json \
    --gpus 0 \
    --loss "5.0*L1+2.0*L2+0.2*DDIM+3.0*Slope+1.0*LatentL1" \
    --lr 0.001 \
    --batch_size 4 \
    --epochs 200 \
    --patch_height 256 \
    --patch_width 256 \
    --max_depth 1 \
    --save sidf_sr \
    --experiment_dir "$EXPERIMENT_DIR" \
    --model_name Diffusion_DCbase_ \
    --backbone_module swin \
    --backbone_name swin_large_naive_l4w722422k_dynamic \
    --input_mode rgb_depth4_highpass \
    --head_specify DDIMDepthEstimate_Swin_ADDHAHI \
    --fusion_mode 1 \
    --skip_source residual \
    --split_backbone_training \
    --from_scratch \
    --no_multiprocessing \
    --num_threads 4 \
    --warmup_epochs 2
