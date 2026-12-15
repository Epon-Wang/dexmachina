"""Did the policy establish the planned grasp? One evaluation rollout, gripper keypoints against the plan.

Rolls a checkpoint out the way DexMachina's evaluation does (one environment, virtual object controller
off, deterministic actions) and records, every frame, the gripper keypoints, the finger joints and the
pose of both object parts. Each gripper's reference keypoints (``anchor_part`` / ``anchor_pose`` in its
reference file) are moved with the part they belong to, so the distance says how far the fingers are
from their planned place on the part, whatever the object does.

    python -m brace_force.scripts.stage3_grasp_check --checkpoint <run>/nn/umi_hand.pth --reference bracea

Writes ``<run>/<checkpoint>_eval/grasp_check.json``.
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from brace_force.umi_asset import CLOSED_JOINT, HAND_NAME
from brace_force.urdf_params import ASSETS_DIR

def rollout(checkpoint):
    import torch
    import yaml
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    from dexmachina.asset_utils import get_rl_config_path
    from dexmachina.envs.base_env import BaseEnv
    from dexmachina.rl.rl_games_wrapper import RlGamesGpuEnv, RlGamesVecEnvWrapper

    checkpoint = Path(checkpoint).resolve()
    with open(checkpoint.parents[1] / "params" / "env.pkl", "rb") as f:
        kwargs = pickle.load(f)
    kwargs["env_cfg"].update(early_reset_threshold=0.0, is_eval=True, num_envs=1, rand_init_ratio=0.0, record_video=False)
    kwargs["rand_cfg"]["randomize"] = False
    for cfg in kwargs["object_cfgs"].values():
        cfg["actuated"] = False
    kwargs.pop("curriculum_cfg")
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="warning")
    uenv = BaseEnv(**kwargs)
    with open(get_rl_config_path("rl_games_ppo_cfg"), encoding="utf-8") as f:
        agent_cfg = yaml.full_load(f)
    env = RlGamesVecEnvWrapper(uenv, agent_cfg["params"]["config"]["device"],
                               agent_cfg["params"]["env"].get("clip_observations", math.inf),
                               agent_cfg["params"]["env"].get("clip_actions", math.inf))
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: RlGamesGpuEnv(config_name, num_actors, **kw))
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
    agent_cfg["params"]["config"]["num_actors"] = uenv.num_envs
    runner = Runner()
    runner.load(agent_cfg)
    agent = runner.create_player()
    agent.restore(str(checkpoint))
    agent.reset()
    obs = env.reset()
    obs = obs["obs"] if isinstance(obs, dict) else obs
    agent.get_batch_size(obs, 1)
    obj = uenv.objects[uenv.object_names[0]]
    log = {"t": [], "kpts": {"left": [], "right": []}, "fingers": {"left": [], "right": []}, "parts": {"bottom": [], "top": []}}
    for _ in range(int(uenv.max_episode_length) - 1):
        with torch.inference_mode():
            obs, _, _, _ = env.step(agent.get_action(obs, is_deterministic=True))
            obs = obs["obs"] if isinstance(obs, dict) else obs
            log["t"].append(int(uenv.episode_length_buf[0]))
            for side, robot in uenv.robots.items():
                log["kpts"][side].append(robot.kpt_pos[0].cpu().numpy().copy())
                log["fingers"][side].append(robot.entity.get_dofs_position()[0, robot.finger_dof_idxs].cpu().numpy().copy())
            for part in ("bottom", "top"):
                log["parts"][part].append(obj.get_part_pose(part)[0].cpu().numpy().copy())
    return kwargs, log


def to_matrix(pose):
    return Rotation.from_quat(np.r_[pose[4:], pose[3]]).as_matrix()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference", default="bracea", help="the reference whose planned grasps are checked")
    parser.add_argument("--window", nargs=2, type=int, default=[20, 60], help="clip frames over which to judge the grasp")
    args = parser.parse_args()
    import torch

    kwargs, log = rollout(args.checkpoint)
    from brace_force.arctic_data import parse_clip
    from brace_force.scripts.stage2_static_reference import clip_of_run

    clip, obj = clip_of_run(Path(args.checkpoint).resolve().parents[1].name)
    start = parse_clip(clip)[1]
    ref = torch.load(ASSETS_DIR / "retargeted" / HAND_NAME / "s01" / f"{obj}_use_01_vector_{args.reference}.pt",
                     weights_only=False, map_location="cpu")["retarget_data"]
    report = {"checkpoint": str(args.checkpoint), "reference": args.reference, "window_clip_frames": args.window, "sides": {}}
    for side in ("left", "right"):
        r = ref[side]
        if r.get("anchor_part") is None:
            continue
        part = r["anchor_part"]
        distances, gaps = [], []
        for i, t in enumerate(log["t"]):
            if not (args.window[0] <= t < args.window[1]):
                continue
            seq_t = start + t
            ref_k = r["kpt_pos"][seq_t].numpy()[:2]                       # the two finger points
            a = r["anchor_pose"][seq_t].numpy()
            now = log["parts"][part][i]
            local = (ref_k - a[:3]) @ to_matrix(a)                        # planned finger points in the part frame
            planned = local @ to_matrix(now).T + now[:3]                  # moved with the part as it is now
            distances.append(np.linalg.norm(log["kpts"][side][i][:2] - planned, axis=1).max())
            gaps.append(1000 * (CLOSED_JOINT - log["fingers"][side][i]).mean())
        distances = np.array(distances)
        report["sides"][side] = {
            "part": part, "frames": int(len(distances)),
            "finger_points_from_plan_mm": {"median": float(1000 * np.median(distances)), "max": float(1000 * distances.max())},
            "frames_within_15mm_of_plan": float(np.mean(distances < 0.015)),
            "finger_travel_left_before_closed_mm_median": float(np.median(gaps)),
        }
    out = Path(args.checkpoint).resolve().parents[1] / (Path(args.checkpoint).stem + "_eval") / "grasp_check.json"
    json.dump(report, open(out, "w"), indent=1)
    print(json.dumps(report, indent=1))
