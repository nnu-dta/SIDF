#!/usr/bin/env bash
set -euo pipefail

# Evaluate the fixed final 200-epoch checkpoint on the independent test split.
cd "$(dirname "$0")"

: "${DATA_DIR:?Set DATA_DIR to the prepared dataset root.}"
: "${CKPT:?Set CKPT to the fixed final checkpoint (for example, model_00200.pt).}"
OUT_DIR="${OUT_DIR:-./test_results/sidf_sr}"
GPU_ID="${GPU_ID:-0}"

CUDA_VISIBLE_DEVICES="$GPU_ID" python test_joint_direct.py \
    --dir_data "$DATA_DIR" \
    --data_name DEM \
    --split_json data_json/dem_data.json \
    --gpus 0 \
    --patch_height 256 \
    --patch_width 256 \
    --max_depth 1 \
    --pretrain "$CKPT" \
    --model_name Diffusion_DCbase_ \
    --backbone_module swin \
    --backbone_name swin_large_naive_l4w722422k_dynamic \
    --input_mode rgb_depth4_highpass \
    --head_specify DDIMDepthEstimate_Swin_ADDHAHI \
    --fusion_mode 1 \
    --skip_source residual \
    --inference_steps 20 \
    --num_train_timesteps 1000 \
    --num_threads 4 \
    --no_multiprocessing \
    --output_dir "$OUT_DIR"
