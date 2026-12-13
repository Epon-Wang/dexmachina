#!/usr/bin/env bash
# Evaluate one checkpoint of a Stage 2 run and compute DexMachina's ADD-AUC (dexmachina/eval/eval.md).
#
# Usage:  bash brace_force/scripts/stage2_eval.sh <checkpoint.pth> <gpu> [num_envs]
# Writes <run>/<checkpoint>_eval/eval_ep0.npy, add.npy and add_stats.json next to the checkpoint's run.
# Run with the dexmachina conda env active.
set -euo pipefail
CKPT=$(realpath "${1:?path to a .pth checkpoint}")
GPU=${2:?GPU index}
NUM_ENVS=${3:-20}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN_DIR=$(dirname "$(dirname "$CKPT")")
EVAL_DIR=$RUN_DIR/$(basename "$CKPT" .pth)_eval
export WANDB_MODE=${WANDB_MODE:-offline}
export CUDA_VISIBLE_DEVICES=$GPU
cd "$REPO"
python -m dexmachina.rl.eval_rl_games --checkpoint "$CKPT" --num_envs "$NUM_ENVS"
# compute_add looks for a wandb config.yaml to find the object; offline runs have none, so take the
# object name from the run folder ("<hand>-<exp>_<object><start>-<end>-...")
OBJ=$(basename "$RUN_DIR" | sed -E 's/^[^_]*_([a-z]+)[0-9]+-.*/\1/')
python -m dexmachina.eval.compute_add --input "$EVAL_DIR/eval_ep0.npy" --obj_name "$OBJ" --overwrite
cat "$EVAL_DIR/add_stats.json"
