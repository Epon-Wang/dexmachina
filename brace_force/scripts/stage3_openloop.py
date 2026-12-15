"""Open-loop check of a gripper reference in DexMachina's simulator: no policy, no virtual controller.

The two grippers follow their reference wrist trajectories exactly as the residual action's base does
(zero residual), the fingers are commanded closed, and the object is left to physics. It answers one
question before any training: do the reference's contacts carry the object, and for how long?

    python -m brace_force.scripts.stage3_openloop --clip mixer-30-230 --retarget-name brace

The environment is built as in training (arguments of ``stage2_baseline.sh``), then changed as
DexMachina's evaluation does: one environment, no early reset, no randomization, object not actuated.
Writes ``results/stage3/openloop_<clip>_<name><tag>.json`` and, with ``--video``, an mp4.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

TRAIN_ARGS = ("-B 1 -obf -obt --actuate_object -imw 0.0 --gain_mode all --curr_schedule uniform --wait_epochs 100 "
              "--contact_beta 10 --upper_ratios 0.9 0.9 1 --lower_ratios 0.8 0.8 1 --fixed_mode uniform --uniform_mode slow "
              "--action_penalty 0.01 --dialback_ep_len 80 --skip_grad --deque_len 30 --task_rew_betas 10 1 5 "
              "--aux_reset_thres 0 0 0 --curr_rew_thres 0.6 0.01 0.01 0.01 -am hybrid --hybrid_scales 0.1 1.0 "
              "--kp_init 80 --kv_init 5 -imi 0.3 -bc 0 -con 0 -ert 0.6 --hand umi_hand")
THRESHOLDS = np.arange(1, 10) * 0.01


def rollout(clip, retarget_name, finger_action, video=None, close_up=False):
    import torch

    from dexmachina.envs.base_env import BaseEnv
    from dexmachina.envs.constructors import get_all_env_cfg, get_common_argparser, parse_clip_string

    args = get_common_argparser().parse_args(TRAIN_ARGS.split() + ["--clip", clip, "--retarget_name", retarget_name])
    obj_name, start, end, _, _ = parse_clip_string(args.clip)
    args.arctic_object, args.frame_start, args.frame_end = obj_name, start, end
    kwargs = get_all_env_cfg(args, device="cuda:0")
    kwargs["env_cfg"].update(use_rl_games=True, early_reset_threshold=0.0, is_eval=True, num_envs=1, rand_init_ratio=0.0)
    kwargs["rand_cfg"]["randomize"] = False
    for cfg in kwargs["object_cfgs"].values():
        cfg["actuated"] = False
    kwargs.pop("curriculum_cfg")
    if video:
        kwargs["env_cfg"]["scene_kwargs"]["use_visualizer"] = True
        kwargs["env_cfg"]["record_video"] = True
        kwargs["env_cfg"]["camera_kwargs"]["front"] = dict(res=(512, 512), fov=40, pos=(0.5, -1.5, 1.2), lookat=(0.0, -1.58, 2.0))
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="warning")
    env = BaseEnv(**kwargs)
    if video and close_up:                 # the close camera of the policy videos (stage2_policy_video.py)
        from brace_force.scripts.stage2_policy_video import CLOSE_CAMERA

        env._set_camera(pos=np.array(CLOSE_CAMERA["pos"]), lookat=np.array(CLOSE_CAMERA["lookat"]), fov=CLOSE_CAMERA["fov"], name="front")
    env.reset()
    if video:
        env.start_recording()
        env.max_video_frames = int(env.max_episode_length)
    obj = env.objects[env.object_names[0]]
    actions = torch.zeros((1, env.action_dim), device="cuda:0")

    def set_finger_actions():
        """Zero wrist residual; fingers at a fixed absolute action, or at the reference's own finger values."""
        for side, robot in env.robots.items():
            offset = env.action_idxs_to_robot[side][0]
            t = int(min(env.episode_length_buf[0].item(), robot.residual_num_frames - 1))
            for dof in robot.finger_dof_idxs:
                value = finger_action
                if finger_action is None:
                    lo, hi = robot.dof_limits[dof, 0], robot.dof_limits[dof, 1]
                    value = float((2 * (robot.residual_qpos[t, dof] - lo) / (hi - lo) - 1).clamp(-1, 1))
                actions[0, offset + robot.action_from_idxs[dof]] = value
    demo = kwargs["demo_data"]
    arti = np.asarray(demo["obj_arti"]).reshape(len(demo["obj_pos"]), -1)[:, :1]
    demo_state = np.concatenate([np.asarray(demo["obj_pos"]), np.asarray(demo["obj_quat"]), arti], axis=1)
    states, fingers = [], []
    for _ in range(int(env.max_episode_length)):
        with torch.inference_mode():
            set_finger_actions()
            env.step(actions)
            states.append(torch.cat([obj.root_pos, obj.root_quat, obj.dof_pos], dim=-1)[0].cpu().numpy())
            fingers.append({side: robot.entity.get_dofs_position()[0, robot.finger_dof_idxs].cpu().numpy() for side, robot in env.robots.items()})
    frames = env.get_recorded_frames() if video else None
    return np.array(states), demo_state[:len(states)], fingers, frames


def summarize(states, demo):
    n = len(states) - 1                               # the last recorded step is the environment's reset
    position = np.linalg.norm(states[:n, :3] - demo[:n, :3], axis=1)
    dot = np.abs(np.sum(states[:n, 3:7] * demo[:n, 3:7], axis=1)).clip(0, 1)
    rotation = np.degrees(2 * np.arccos(dot))
    joint = np.abs(states[:n, 7] - demo[:n, 7])
    far = np.flatnonzero(position > 0.10)
    return {"frames": int(n),
            "first_frame_with_base_error_above_10cm": int(far[0]) if len(far) else None,
            "base_position_error_cm": {"mean": float(100 * position.mean()), "max": float(100 * position.max()),
                                       "at_frames_0_50_100_150_last": [float(100 * position[min(t, n - 1)]) for t in (0, 50, 100, 150, n - 1)]},
            "base_rotation_error_deg": {"mean": float(rotation.mean()), "max": float(rotation.max())},
            "joint_angle_error_rad": {"mean": float(joint.mean()), "max": float(joint.max())},
            "base_position_accuracy_auc_1_to_9cm": float(np.trapz([np.mean(position < t) for t in THRESHOLDS], x=np.linspace(0, 1, 9))),
            "lowest_object_height_m": float(states[:n, 2].min()), "lowest_demo_height_m": float(demo[:n, 2].min())}


def compose_with_demo(stem, clip, name):
    """``<stem>_demo_vs_openloop.mp4`` / ``.png``: the human demonstration next to the recorded open-loop rollout."""
    import cv2
    from moviepy.editor import ImageSequenceClip

    from brace_force.arctic_data import load_sequence, parse_clip
    from brace_force.scripts.stage2_compare_video import compose, read_video, render_demo
    from brace_force.scripts.stage2_policy_video import CLOSE_CAMERA

    data = np.load(str(stem) + ".npz")
    obj, start, end, subject, use_clip = parse_clip(clip)
    demo_frames = render_demo(load_sequence(obj, subject, use_clip), start, end, CLOSE_CAMERA)
    label = f"'{name}' with physics, no policy, no assistance"
    sheet = compose(demo_frames, read_video(str(stem) + ".mp4"), clip, label, data["obj_state"], data["demo_state"],
                    title="open-loop replay")
    ImageSequenceClip(sheet, fps=30).write_videofile(str(stem) + "_demo_vs_openloop.mp4", codec="libx264", logger=None)
    picks = np.linspace(0, len(sheet) - 1, 8).round().astype(int)
    grid = np.concatenate([np.concatenate([sheet[i] for i in picks[:4]], axis=1),
                           np.concatenate([sheet[i] for i in picks[4:]], axis=1)], axis=0)
    cv2.imwrite(str(stem) + "_demo_vs_openloop.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(str(stem) + "_demo_vs_openloop.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--retarget-name", default="brace")
    parser.add_argument("--finger-action", type=float, default=1.0, help="absolute finger action in [-1, 1]; 1 = closed as far as the target range goes")
    parser.add_argument("--reference-fingers", action="store_true", help="fingers follow the reference's own joint values instead")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--close-up", action="store_true", help="record with the close camera, next to the human demonstration")
    parser.add_argument("--compose-only", action="store_true", help="only put an existing close-up recording next to the demonstration")
    parser.add_argument("--tag", default="", help="appended to the output name, e.g. to tell hand cfg settings apart")
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1] / "results" / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"openloop_{args.clip}_{args.retarget_name}{args.tag}"
    if args.compose_only:
        compose_with_demo(stem, args.clip, args.retarget_name)
        raise SystemExit
    finger_action = None if args.reference_fingers else args.finger_action
    states, demo, fingers, frames = rollout(args.clip, args.retarget_name, finger_action, video=args.video, close_up=args.close_up)
    report = {"clip": args.clip, "reference": args.retarget_name, "finger_action": "reference" if finger_action is None else finger_action,
              "contact_impedance": os.environ.get("UMI_CONTACT_IMPEDANCE", "0.99"),
              "finger_overtravel_m": float(os.environ.get("UMI_FINGER_OVERTRAVEL", "0.0")),
              "finger_joints_at_frame_50_m": {side: [float(v) for v in values] for side, values in fingers[min(50, len(fingers) - 1)].items()},
              **summarize(states, demo)}
    json.dump(report, open(str(stem) + ".json", "w"), indent=1)
    np.savez_compressed(str(stem) + ".npz", obj_state=states, demo_state=demo)
    print(json.dumps(report, indent=1))
    if frames is not None and len(frames):
        from moviepy.editor import ImageSequenceClip

        ImageSequenceClip([np.asarray(f)[..., :3] for f in frames], fps=30).write_videofile(str(stem) + ".mp4", codec="libx264", logger=None)
        print(str(stem) + ".mp4")
        if args.close_up:                   # composed in a new process: the simulator cannot be initialised twice
            import subprocess
            import sys

            subprocess.run([sys.executable, "-m", "brace_force.scripts.stage3_openloop", "--clip", args.clip,
                            "--retarget-name", args.retarget_name, "--tag", args.tag, "--compose-only"], check=True)
