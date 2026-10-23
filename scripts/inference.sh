#!/usr/bin/env bash
# CLEAR — inference on a folder of images.
#
#   bash scripts/inference.sh <STAGE1_CKPT> <STAGE2_CKPT> <DATA_DIR> [OUTPUT_DIR]
#
# DATA_DIR must contain a 'blended' folder with the input images.
set -euo pipefail

STAGE1_CKPT=${1:?"usage: inference.sh <STAGE1_CKPT> <STAGE2_CKPT> <DATA_DIR> [OUTPUT_DIR]"}
STAGE2_CKPT=${2:?"usage: inference.sh <STAGE1_CKPT> <STAGE2_CKPT> <DATA_DIR> [OUTPUT_DIR]"}
DATA_DIR=${3:?"usage: inference.sh <STAGE1_CKPT> <STAGE2_CKPT> <DATA_DIR> [OUTPUT_DIR]"}
OUTPUT_DIR=${4:-"./outputs/inference"}
CONFIG=${CONFIG:-"configs/stage1_clear.yaml"}

python inference.py \
  --config "${CONFIG}" \
  --checkpoint "${STAGE1_CKPT}" \
  --stage2_checkpoint "${STAGE2_CKPT}" \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --base_ckpt_dir "./models" \
  --inference_resolution 768 \
  --seed 2024
