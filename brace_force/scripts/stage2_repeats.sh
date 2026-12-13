#!/usr/bin/env bash
# How repeatable is one checkpoint's evaluation?
#
# DexMachina's evaluation rolls a deterministic policy in identical environments, so "20 environments"
# is one trajectory repeated (plus one environment whose hands are parked away from the object). The
# outcome can still change with tiny numerical differences. This script re-runs the evaluation with
# different environment counts, which changes the batch numerics, and keeps each rollout.
#
# Usage:  bash brace_force/scripts/stage2_repeats.sh <checkpoint.pth> <gpu> [counts, default "1 2 3 5 10"]
# Writes <run>/<checkpoint>_eval/repeats/n<count>/{eval_ep0.npy,add.npy,add_stats.json}.
set -euo pipefail
CKPT=$(realpath "${1:?path to a .pth checkpoint}")
GPU=${2:?GPU index}
COUNTS=${3:-"1 2 3 5 10"}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN_DIR=$(dirname "$(dirname "$CKPT")")
EVAL_DIR=$RUN_DIR/$(basename "$CKPT" .pth)_eval
OBJ=$(basename "$RUN_DIR" | sed -E 's/^[^_]*_([a-z]+)[0-9]+-.*/\1/')
mkdir -p "$EVAL_DIR/repeats"
cd "$REPO"
[ -f "$EVAL_DIR/eval_ep0.npy" ] && cp "$EVAL_DIR/eval_ep0.npy" "$EVAL_DIR/eval_ep0.npy.keep"
for n in $COUNTS; do
    out=$EVAL_DIR/repeats/n$n
    [ -f "$out/add_stats.json" ] && continue
    mkdir -p "$out"
    WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$GPU python -m dexmachina.rl.eval_rl_games --checkpoint "$CKPT" --num_envs "$n" > /dev/null 2>&1
    mv "$EVAL_DIR/eval_ep0.npy" "$out/eval_ep0.npy"
    python -m dexmachina.eval.compute_add --input "$out/eval_ep0.npy" --obj_name "$OBJ" --overwrite > /dev/null 2>&1
done
[ -f "$EVAL_DIR/eval_ep0.npy.keep" ] && mv "$EVAL_DIR/eval_ep0.npy.keep" "$EVAL_DIR/eval_ep0.npy"
echo "repeats in $EVAL_DIR/repeats"
