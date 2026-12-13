#!/usr/bin/env bash
# Everything Stage 2 does with one finished training run: evaluate the saved checkpoints, repeat the
# evaluation of the final and the best-reward checkpoint, record a rollout of each, put it next to the
# human demonstration, and score the static-object reference of the clip.
#
# Usage:  bash brace_force/scripts/stage2_postprocess.sh <run folder> <gpu>
#         <run folder> = brace_force/results/stage2/logs/rl_games/umi_hand/umi-s2base_<clip>...
# Steps already done are skipped. Run with the dexmachina conda env active.
set -euo pipefail
RUN=$(realpath "${1:?run folder}")
GPU=${2:?GPU index}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
HAND=$(basename "$(dirname "$RUN")")                       # umi_hand
# checkpoints are named last_<hand>_ep_<epoch>_rew_<reward>.pth; the final one has the highest epoch
FINAL=$RUN/nn/$(ls "$RUN/nn" | grep -E "^last_${HAND}_ep_[0-9]+_rew_[0-9]" | sort -t_ -k5 -n | tail -1)
BEST=$RUN/nn/$HAND.pth
cd "$REPO"
for ckpt in $(ls "$RUN"/nn/last_${HAND}_ep_*_rew_[0-9]*.pth) "$BEST"; do
    [ -f "$RUN/$(basename "$ckpt" .pth)_eval/add_stats.json" ] || bash "$HERE/stage2_eval.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    echo "evaluated $(basename "$ckpt"): $(python -c "import json,sys; print(round(json.load(open(sys.argv[1]))['auc']['overall'], 3))" "$RUN/$(basename "$ckpt" .pth)_eval/add_stats.json")"
done
for ckpt in "$FINAL" "$BEST"; do
    eval_dir=$RUN/$(basename "$ckpt" .pth)_eval
    bash "$HERE/stage2_repeats.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    [ -f "$eval_dir/video.mp4" ] || bash "$HERE/stage2_video.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_compare_video --eval-dir "$eval_dir" > /dev/null 2>&1
    echo "repeats, video and comparison done for $(basename "$ckpt")"
done
CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_static_reference "$RUN/$(basename "$FINAL" .pth)_eval/eval_ep0.npy" > /dev/null 2>&1
echo "static reference done"
