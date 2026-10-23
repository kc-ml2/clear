#!/usr/bin/env bash
# CLEAR — Stage 1: train the physics-guided dual-branch latent separator.
#
#   bash scripts/train_stage1.sh <TRAIN_DATA_ROOT> [OUTPUT_DIR]
#
# TRAIN_DATA_ROOT must contain the four training subsets:
#   <TRAIN_DATA_ROOT>/real      <TRAIN_DATA_ROOT>/nature
#   <TRAIN_DATA_ROOT>/DRR       <TRAIN_DATA_ROOT>/Syn
# each with a 'blended' and a 'transmission_layer' folder.
set -euo pipefail

TRAIN_DATA_ROOT=${1:?"usage: train_stage1.sh <TRAIN_DATA_ROOT> [OUTPUT_DIR]"}
OUTPUT_DIR=${2:-"./outputs/training/stage1"}
CONFIG=${CONFIG:-"configs/stage1_clear.yaml"}

python train_stage1.py \
  --config "${CONFIG}" \
  --train_data_root "${TRAIN_DATA_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --base_ckpt_dir "./models" \
  --job_name_prefix "clear_" \
  --add_datetime_prefix
