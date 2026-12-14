"""Record one evaluation rollout of a checkpoint with a camera close to the object.

DexMachina's evaluation records from 1.9 m away, where the object fills a fifth of the picture. This
script rolls the policy out the same way (one environment, virtual object controller off, no early
reset, deterministic actions) and only moves the camera in.

    python -m brace_force.scripts.stage2_policy_video --checkpoint <run>/nn/<checkpoint>.pth

Writes ``<run>/<checkpoint>_eval/video_close.mp4`` and ``video_close_rollout.npy`` (object and
demonstration states of this very rollout). ``stage2_compare_video.py --close-up`` puts it next to the
human demonstration rendered with the same camera.
"""
import argparse
import math
import os
import pickle
from pathlib import Path

import numpy as np

# camera of the close-up videos: 1.1 m from a point just above the support, same viewing direction as the evaluation's
CLOSE_CAMERA = dict(pos=(0.0, -0.98, 1.68), lookat=(0.0, -0.08, 1.08), fov=36, res=(500, 500))


def record(checkpoint, camera=CLOSE_CAMERA):
    import torch
    import yaml
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    from dexmachina.asset_utils import get_rl_config_path
    from dexmachina.envs.base_env import BaseEnv
    from dexmachina.rl.rl_games_wrapper import RlGamesGpuEnv, RlGamesVecEnvWrapper

    checkpoint = Path(checkpoint).resolve()
    run_dir = checkpoint.parents[1]
    with open(run_dir / "params" / "env.pkl", "rb") as f:
        kwargs = pickle.load(f)
    # the changes DexMachina's eval_rl_games.py makes to the saved training environment
    kwargs["env_cfg"].update(early_reset_threshold=0.0, is_eval=True, num_envs=1, rand_init_ratio=0.0, record_video=True)
    kwargs["env_cfg"]["scene_kwargs"]["use_visualizer"] = True
    kwargs["rand_cfg"]["randomize"] = False
    for cfg in kwargs["object_cfgs"].values():
        cfg["actuated"] = False
    kwargs.pop("curriculum_cfg")
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="warning")
    uenv = BaseEnv(**kwargs)
    uenv._set_camera(pos=np.array(camera["pos"]), lookat=np.array(camera["lookat"]), fov=camera["fov"], name="front")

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

    demo = kwargs["demo_data"]
    arti = np.asarray(demo["obj_arti"]).reshape(len(demo["obj_pos"]), -1)[:, :1]
    demo_state = np.concatenate([np.asarray(demo["obj_pos"]), np.asarray(demo["obj_quat"]), arti], axis=1)

    obs = env.reset()
    obs = obs["obs"] if isinstance(obs, dict) else obs
    agent.get_batch_size(obs, 1)
    if agent.is_rnn:
        agent.init_rnn()
    uenv.start_recording()
    uenv.max_video_frames = int(uenv.max_episode_length)
    obj = uenv.objects[uenv.object_names[0]]
    states, demos = [], []
    for _ in range(int(uenv.max_episode_length)):
        with torch.inference_mode():
            step = int(uenv.episode_length_buf.cpu().numpy()[0])
            actions = agent.get_action(obs, is_deterministic=True)
            obs, _, _, _ = env.step(actions)
            obs = obs["obs"] if isinstance(obs, dict) else obs
            states.append(torch.cat([obj.root_pos, obj.root_quat, obj.dof_pos], dim=-1).cpu().numpy())
            demos.append(demo_state[min(step, len(demo_state) - 1)])
    frames = uenv.get_recorded_frames()
    return frames, {"obj_state": np.stack(states), "demo_state": np.stack(demos)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    eval_dir = checkpoint.parents[1] / (checkpoint.stem + "_eval")
    os.makedirs(eval_dir, exist_ok=True)
    frames, data = record(checkpoint)
    np.save(eval_dir / "video_close_rollout.npy", data)
    from moviepy.editor import ImageSequenceClip

    ImageSequenceClip([np.asarray(f)[..., :3] for f in frames], fps=30).write_videofile(str(eval_dir / "video_close.mp4"), codec="libx264", logger=None)
    print(eval_dir / "video_close.mp4")
