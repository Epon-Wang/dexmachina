#!/usr/bin/env bash
# Record a video of one evaluation rollout of a checkpoint (one environment, virtual controller off)
# without disturbing the multi-environment evaluation files already in the checkpoint's _eval folder.
#
# Usage:  bash brace_force/scripts/stage2_video.sh <checkpoint.pth> <gpu>
# Writes <run>/<checkpoint>_eval/video.mp4, video_rollout.npy (object states of that rollout) and a
# contact sheet video_frames.png (8 frames).
set -euo pipefail
CKPT=$(realpath "${1:?path to a .pth checkpoint}")
GPU=${2:?GPU index}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
EVAL_DIR=$(dirname "$(dirname "$CKPT")")/$(basename "$CKPT" .pth)_eval
mkdir -p "$EVAL_DIR"
[ -f "$EVAL_DIR/eval_ep0.npy" ] && cp "$EVAL_DIR/eval_ep0.npy" "$EVAL_DIR/eval_ep0.npy.keep"
cd "$REPO"
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$GPU python -m dexmachina.rl.eval_rl_games --checkpoint "$CKPT" --num_envs 1 -rv
# keep the object states of the recorded rollout next to the video: rollouts are not repeatable, so
# numbers shown with the video must come from this one
mv "$EVAL_DIR/eval_ep0.npy" "$EVAL_DIR/video_rollout.npy"
[ -f "$EVAL_DIR/eval_ep0.npy.keep" ] && mv "$EVAL_DIR/eval_ep0.npy.keep" "$EVAL_DIR/eval_ep0.npy"
python - "$EVAL_DIR" "${FRAMES:-}" <<'PY'
import sys, cv2, numpy as np
d = sys.argv[1]
cap = cv2.VideoCapture(f"{d}/video.mp4"); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = [int(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] else np.linspace(0, n - 1, 8).astype(int)
frames = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(i, n - 1))); ok, f = cap.read()
    if ok:
        cv2.putText(f, f"frame {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2); frames.append(f)
half = (len(frames) + 1) // 2
rows = [np.hstack(frames[:half]), np.hstack(frames[half:] + [np.zeros_like(frames[0])] * (half - len(frames[half:])))]
cv2.imwrite(f"{d}/video_frames.png", np.vstack(rows)); print(f"{d}/video_frames.png")
PY
