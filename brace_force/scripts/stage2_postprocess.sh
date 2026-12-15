#!/usr/bin/env bash
# Everything done with one finished training run: evaluate the saved checkpoints, repeat the evaluation
# of the final and the best-reward checkpoint, record a rollout of the best-reward checkpoint
# (DexMachina's camera and a close camera), put it next to the human demonstration, and score the
# static-object reference of the clip. Only the best-reward checkpoint gets videos.
#
# Usage:  bash brace_force/scripts/stage2_postprocess.sh <run folder> <gpu>
#         <run folder> = brace_force/results/<stage>/logs/rl_games/umi_hand/<run>
# Results go next to the checkpoints and to brace_force/results/<stage>/{videos,reference}.
# Steps already done are skipped. Run with the dexmachina conda env active.
set -euo pipefail
RUN=$(realpath "${1:?run folder}")
GPU=${2:?GPU index}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
ROOT=$(dirname "$(dirname "$(dirname "$(dirname "$RUN")")")")        # brace_force/results/<stage>
HAND=$(basename "$(dirname "$RUN")")                                   # umi_hand
# checkpoints are last_<hand>_ep_<epoch>_rew_<reward>.pth; the one saved when training stops is named
# ..._rew__<reward>_.pth. Keep one file per epoch, the regular name when both exist.
CKPTS=$(ls "$RUN/nn" | grep -E "^last_${HAND}_ep_[0-9]+_rew_" | sort -t_ -k5,5n -k7 | awk -F_ '!seen[$5]++' | sed "s|^|$RUN/nn/|")
FINAL=$(echo "$CKPTS" | tail -1)
BEST=$RUN/nn/$HAND.pth
cd "$REPO"
for ckpt in $CKPTS "$BEST"; do
    [ -f "$RUN/$(basename "$ckpt" .pth)_eval/add_stats.json" ] || bash "$HERE/stage2_eval.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    echo "evaluated $(basename "$ckpt"): $(python -c "import json,sys; print(round(json.load(open(sys.argv[1]))['auc']['overall'], 3))" "$RUN/$(basename "$ckpt" .pth)_eval/add_stats.json")"
done
for ckpt in "$FINAL" "$BEST"; do
    bash "$HERE/stage2_repeats.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    echo "repeats done for $(basename "$ckpt")"
done
for ckpt in "$BEST"; do
    eval_dir=$RUN/$(basename "$ckpt" .pth)_eval
    [ -f "$eval_dir/video.mp4" ] || bash "$HERE/stage2_video.sh" "$ckpt" "$GPU" > /dev/null 2>&1
    [ -f "$eval_dir/video_close.mp4" ] || CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_policy_video --checkpoint "$ckpt" > /dev/null 2>&1
    CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_compare_video --eval-dir "$eval_dir" --out "$ROOT/videos" > /dev/null 2>&1
    CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_compare_video --eval-dir "$eval_dir" --out "$ROOT/videos" --close-up > /dev/null 2>&1
    echo "videos and comparisons done for $(basename "$ckpt")"
done
CUDA_VISIBLE_DEVICES=$GPU python -m brace_force.scripts.stage2_static_reference "$RUN/$(basename "$FINAL" .pth)_eval/eval_ep0.npy" --root "$ROOT" > /dev/null 2>&1
echo "static reference done"
