#!/usr/bin/env bash
# CLEAR — evaluate PSNR / SSIM / LPIPS between a prediction folder and its
# ground truth.
#
#   bash scripts/evaluate.sh <PRED_DIR> <GT_DIR> [OUTPUT_JSON]
set -euo pipefail

PRED_DIR=${1:?"usage: evaluate.sh <PRED_DIR> <GT_DIR> [OUTPUT_JSON]"}
GT_DIR=${2:?"usage: evaluate.sh <PRED_DIR> <GT_DIR> [OUTPUT_JSON]"}
OUTPUT_JSON=${3:-""}

python evaluate.py --pred_dir "${PRED_DIR}" --gt_dir "${GT_DIR}" ${OUTPUT_JSON:+--output "${OUTPUT_JSON}"}
