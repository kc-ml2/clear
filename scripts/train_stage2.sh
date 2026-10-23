#!/usr/bin/env bash
# CLEAR — Stage 2: train the HFAM cross-latent decoder on the generated pairs.
#
#   bash scripts/train_stage2.sh <STAGE2_DATA_DIR> [OUTPUT_DIR]
#
# STAGE2_DATA_DIR is the folder produced by scripts/make_stage2_pairs.sh.
set -euo pipefail

DATA_DIR=${1:?"usage: train_stage2.sh <STAGE2_DATA_DIR> [OUTPUT_DIR]"}
OUTPUT_DIR=${2:-"./outputs/training/stage2"}
CONFIG=${CONFIG:-"configs/stage1_clear.yaml"}
FIELD=${FIELD:-"clear g1"}

python train_stage2.py \
  --field ${FIELD} \
  --data_dir "${DATA_DIR}" \
  --config "${CONFIG}" \
  --output_dir "${OUTPUT_DIR}" \
  --base_ckpt_dir "./models" \
  --preserve_encoder
