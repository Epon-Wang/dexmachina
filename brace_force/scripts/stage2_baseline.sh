#!/usr/bin/env bash
# Stage 2 baseline of the BRACE gripper track (handoff Section 9).
#
# UMI gripper (brace_force/umi_asset.py), thumb-index reference with the gripper oriented by the hand's
# frame (brace_force/hand_frame.py, reference name "handframe"), DexMachina's task reward +
# virtual-object-controller curriculum, imitation on the gripper keypoints, no BC reward, no contact
# reward. Everything else is the configuration of examples/train_rl.sh.
#
# Differences from examples/train_rl.sh, all on purpose:
#   --hand umi_hand             the gripper; its hand cfg also sets the contact impedance of the scene to 0.99
#   -bc 0 -con 0                no BC and no contact reward; no --use_retarget_contact
#   -imw 0.0                    imitation on keypoints only (no wrist-pose term)
#   no --group_collisions       the gripper needs no self-collision groups
#   --save_freq 1000            keep intermediate checkpoints
#
# Usage:  bash brace_force/scripts/stage2_baseline.sh <clip> <gpu> [extra train args]
#         e.g. bash brace_force/scripts/stage2_baseline.sh laptop-30-230 4
# Environment: NUM_ENVS (4096), EPOCHS (5000), EXP (s2base), STAGE (stage2: the results folder), WANDB_MODE (online: logs to the wandb project
#              "dexmachina" of the logged-in account; set WANDB_MODE=offline to keep the record local).
# Outputs go to brace_force/results/stage2/{logs,wandb}; run with the dexmachina conda env active.
set -euo pipefail
CLIP=${1:?clip, e.g. laptop-30-230}
GPU=${2:?GPU index}
shift 2
NUM_ENVS=${NUM_ENVS:-4096}
EPOCHS=${EPOCHS:-5000}
EXP=${EXP:-s2base}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$REPO/brace_force/results/${STAGE:-stage2}
mkdir -p "$OUT"
cd "$OUT"
export WANDB_MODE=${WANDB_MODE:-online}
export CUDA_VISIBLE_DEVICES=$GPU
exec python "$REPO/dexmachina/rl/train_rl_games.py" -B "$NUM_ENVS" -obf -obt --max_epochs "$EPOCHS" \
    --actuate_object --retarget_name handframe --horizon 16 -imw 0.0 --gain_mode all --curr_schedule uniform \
    --wait_epochs 100 --learning_rate 0.0003 --contact_beta 10 --upper_ratios 0.9 0.9 1 \
    --lower_ratios 0.8 0.8 1 --save_freq 1000 --fixed_mode uniform --uniform_mode slow \
    --action_penalty 0.01 --dialback_ep_len 80 --skip_grad --deque_len 30 --task_rew_betas 10 1 5 \
    --aux_reset_thres 0 0 0 --curr_rew_thres 0.6 0.01 0.01 0.01 -am hybrid --hybrid_scales 0.1 1.0 \
    --kp_init 80 --kv_init 5 --clip "$CLIP" -imi 0.3 -bc 0 -con 0 -ert 0.6 -exp "$EXP" \
    --hand umi_hand "$@"
