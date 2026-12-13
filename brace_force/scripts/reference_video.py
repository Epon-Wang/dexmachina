"""Video of a gripper's retargeted reference next to the human hands it was retargeted from.

One scene, replayed kinematically (no physics): the object on its recorded trajectory, the two human
hands drawn as their 21 recorded joints, and the two grippers at the joint values DexMachina's
retargeting saved for the clip. Shows where the fingers end up relative to the object and to the human
thumb and index tips; it says nothing about whether the motion works with physics.

    python -m brace_force.scripts.reference_video --hand umi_hand --clip laptop-30-230

Needs Genesis and a GPU. Writes ``<out>/<hand>_<clip>_reference.mp4`` and a contact sheet ``.png``.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from brace_force.arctic_data import load_sequence, parse_clip
from brace_force.scripts.stage2_compare_video import CAMERA, FINGERS, HAND_COLORS
from brace_force.support import CARDBOARD_CENTER, CARDBOARD_SIZE
from brace_force.urdf_params import arctic_urdf_path

ASSETS = Path(__file__).resolve().parents[2] / "dexmachina" / "assets"


def render_reference(hand_name, seq, start, end, camera=CAMERA):
    """Frames (end - start, H, W, 3): object, human hand joints and the retargeted grippers."""
    import genesis as gs
    import torch

    from dexmachina.envs.robot import get_default_robot_cfg

    subject = "s01"
    reference = torch.load(ASSETS / "retargeted" / hand_name / subject / f"{seq.obj_name}_use_01_vector_para.pt",
                           weights_only=False, map_location="cpu")["retarget_data"]
    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(show_viewer=False, use_visualizer=True,
                     sim_options=gs.options.SimOptions(dt=1 / 60, substeps=1, gravity=(0, 0, 0)),
                     vis_options=gs.options.VisOptions(show_world_frame=False),
                     rigid_options=gs.options.RigidOptions(enable_collision=False))
    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
    scene.add_entity(gs.morphs.Box(pos=CARDBOARD_CENTER, size=CARDBOARD_SIZE.get(seq.obj_name, CARDBOARD_SIZE["default"]),
                                   fixed=True, collision=False),
                     surface=gs.surfaces.Rough(roughness=0.1, color=(167 / 255, 134 / 255, 103 / 255, 1.0)))
    obj = scene.add_entity(gs.morphs.URDF(file=str(arctic_urdf_path(seq.obj_name)), pos=seq.pos[start], quat=seq.quat[start],
                                          fixed=False, convexify=True, recompute_inertia=False, collision=False))
    hands = {}
    for side in ("left", "right"):
        cfg = get_default_robot_cfg(name=hand_name, side=side)
        hands[side] = scene.add_entity(gs.morphs.URDF(file=str(cfg["urdf_path"]), fixed=True, merge_fixed_links=False,
                                                      collision=False))
    cam = scene.add_camera(pos=camera["pos"], lookat=camera["lookat"], res=camera["res"], fov=camera["fov"], GUI=False)
    scene.build()

    hinge = [obj.n_dofs - 1]
    qpos = {}
    for side, hand in hands.items():          # (frames, dofs) in the entity's dof order
        local = {j.name: j.dof_start - hand.dof_start for j in hand.joints if j.n_dofs == 1}
        values = np.zeros((seq.num_frames, hand.n_dofs))
        for name, series in reference[side]["joint_qpos"].items():
            values[:, local[name]] = np.asarray(series)
        qpos[side] = values
    frames = []
    for t in range(start, end):
        obj.set_pos(torch.tensor(seq.pos[t], dtype=torch.float32))
        obj.set_quat(torch.tensor(seq.quat[t], dtype=torch.float32))
        obj.set_dofs_position(torch.tensor([seq.theta[t]], dtype=torch.float32), hinge, zero_velocity=True)
        obj.zero_all_dofs_velocity()
        scene.clear_debug_objects()
        for side, hand in hands.items():
            hand.set_dofs_position(torch.tensor(qpos[side][t], dtype=torch.float32), zero_velocity=True)
            joints = np.asarray(seq.world_coord[f"joints.{side}"][t], dtype=float)
            scene.draw_debug_spheres(joints, radius=0.007, color=HAND_COLORS[side])
            for finger in FINGERS:
                for a, b in zip(finger[:-1], finger[1:]):
                    scene.draw_debug_line(joints[a], joints[b], radius=0.004, color=HAND_COLORS[side])
        scene.step()
        frames.append(np.asarray(cam.render()[0]).copy())
    return np.array(frames)


def annotate(frames, text_lines):
    import cv2

    out = []
    for i, frame in enumerate(frames):
        canvas = np.zeros((frame.shape[0] + 20 * len(text_lines) + 8, frame.shape[1], 3), dtype=np.uint8)
        canvas[20 * len(text_lines) + 8:] = frame
        for k, text in enumerate(text_lines):
            cv2.putText(canvas, text.format(i=i, n=len(frames)), (8, 18 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255) if k == 0 else (200, 200, 200), 1, cv2.LINE_AA)
        out.append(canvas)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand", default="umi_hand")
    parser.add_argument("--clip", default="laptop-30-230")
    parser.add_argument("--close-up", action="store_true", help="camera closer to the object than the evaluation camera")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "umi" / "videos"))
    args = parser.parse_args()
    obj, start, end, subject, use_clip = parse_clip(args.clip)
    seq = load_sequence(obj, subject, use_clip)
    camera = dict(CAMERA, pos=(0.0, -1.0, 1.55), lookat=(0.0, -0.05, 1.0), res=(640, 640)) if args.close_up else CAMERA
    frames = render_reference(args.hand, seq, start, end, camera)
    frames = annotate(frames, [f"{args.hand} reference, {args.clip}   frame {{i:3d}} / {{n}}",
                               "kinematic replay, no physics; dots: human hand joints (blue left, green right)"])
    os.makedirs(args.out, exist_ok=True)
    stem = Path(args.out) / f"{args.hand}_{args.clip}_reference{'_closeup' if args.close_up else ''}"
    from moviepy.editor import ImageSequenceClip
    import cv2

    ImageSequenceClip(frames, fps=30).write_videofile(str(stem) + ".mp4", codec="libx264", logger=None)
    picks = np.linspace(0, len(frames) - 1, 8).round().astype(int)
    sheet = np.concatenate([np.concatenate([frames[i] for i in picks[:4]], axis=1),
                            np.concatenate([frames[i] for i in picks[4:]], axis=1)], axis=0)
    cv2.imwrite(str(stem) + ".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(stem)
