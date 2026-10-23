#!/usr/bin/env bash
# CLEAR — generate the Stage-2 training pairs (Stage-1 output + ground truth).
#
#   bash scripts/make_stage2_pairs.sh <STAGE1_CKPT> <TRAIN_DATA_ROOT> [OUTPUT_DIR]
set -euo pipefail

STAGE1_CKPT=${1:?"usage: make_stage2_pairs.sh <STAGE1_CKPT> <TRAIN_DATA_ROOT> [OUTPUT_DIR]"}
TRAIN_DATA_ROOT=${2:?"usage: make_stage2_pairs.sh <STAGE1_CKPT> <TRAIN_DATA_ROOT> [OUTPUT_DIR]"}
OUTPUT_DIR=${3:-"./outputs/stage2_pairs"}
CONFIG=${CONFIG:-"configs/stage1_clear.yaml"}

python make_stage2_pairs.py \
  --config "${CONFIG}" \
  --checkpoint "${STAGE1_CKPT}" \
  --train_data_root "${TRAIN_DATA_ROOT}" \
  --output_dir "${OUTPUT_DIR}" \
  --base_ckpt_dir "./models"
