"""Side-by-side video: the human demonstration next to a policy rollout, same scene and camera.

Left: the ARCTIC demonstration replayed kinematically (object on its recorded trajectory, the two human
hands drawn as their 21 recorded joints with a skeleton; no MANO mesh is available here). Right: the
policy rollout recorded by ``stage2_video.sh`` (``video.mp4`` in the checkpoint's ``_eval`` folder).
Both use the camera of DexMachina's evaluation, and both play at the demonstration's own speed
(30 frames per second of video for 30 FPS mocap; the simulator steps 1/60 s per frame).

    python -m brace_force.scripts.stage2_compare_video --eval-dir <.../checkpoint_eval> [--label "final checkpoint"]

Needs Genesis and a GPU. Writes ``<out>/<clip>_<tag>_demo_vs_policy.mp4`` and a contact sheet ``.png``.
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np

from brace_force.arctic_data import load_sequence, parse_clip
from brace_force.support import CARDBOARD_CENTER, CARDBOARD_SIZE
from brace_force.urdf_params import arctic_urdf_path

# ARCTIC / MANO joint order in the processed files: wrist, index 1-3, middle 1-3, pinky 1-3, ring 1-3,
# thumb 1-3, then the five tips (thumb, index, middle, ring, pinky). Checked on the data.
FINGERS = ((0, 13, 14, 15, 16), (0, 1, 2, 3, 17), (0, 4, 5, 6, 18), (0, 10, 11, 12, 19), (0, 7, 8, 9, 20))
HAND_COLORS = {"left": (0.15, 0.49, 0.88, 1.0), "right": (0.0, 0.72, 0.58, 1.0)}   # blue, green
THUMB_COLOR = (1.0, 0.78, 0.1, 1.0)                                                 # yellow, both hands
PALM = (0, 1, 4, 10, 7, 0)                                                          # wrist, the four knuckles, wrist


def draw_hand(scene, joints, color, radius=0.009):
    """One hand as its 21 joints: fingers in the hand's colour, the thumb in yellow, the palm outlined.

    A bare skeleton seen from above does not show which way the palm faces; the thumb and the palm
    outline do.
    """
    joints = np.asarray(joints, dtype=float)
    scene.draw_debug_spheres(joints, radius=radius, color=color)
    scene.draw_debug_spheres(joints[[13, 14, 15, 16]], radius=1.15 * radius, color=THUMB_COLOR)
    for index, finger in enumerate(FINGERS):
        for a, b in zip(finger[:-1], finger[1:]):
            scene.draw_debug_line(joints[a], joints[b], radius=0.55 * radius, color=THUMB_COLOR if index == 0 else color)
    for a, b in zip(PALM[:-1], PALM[1:]):
        scene.draw_debug_line(joints[a], joints[b], radius=0.55 * radius, color=color)
CAMERA = dict(pos=(0.0, -1.6, 2.2), lookat=(0.0, -0.1, 1.0), fov=30, res=(500, 500))   # as eval_rl_games


def render_demo(seq, start, end, camera=None):
    """Frames (end - start, H, W, 3) of the demonstration, replayed kinematically."""
    import genesis as gs
    import torch

    gs.init(backend=gs.gpu, logging_level="warning")
    # the Genesis fork creates no visualizer (and so no cameras or debug drawing) unless asked to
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
    view = camera or CAMERA
    camera = scene.add_camera(pos=view["pos"], lookat=view["lookat"], res=view["res"], fov=view["fov"], GUI=False)
    scene.build()
    hinge = [obj.n_dofs - 1]
    frames = []
    for t in range(start, end):
        obj.set_pos(torch.tensor(seq.pos[t], dtype=torch.float32))
        obj.set_quat(torch.tensor(seq.quat[t], dtype=torch.float32))
        obj.set_dofs_position(torch.tensor([seq.theta[t]], dtype=torch.float32), hinge, zero_velocity=True)
        obj.zero_all_dofs_velocity()
        scene.clear_debug_objects()
        for side, color in HAND_COLORS.items():
            draw_hand(scene, seq.world_coord[f"joints.{side}"][t], color)
        scene.step()
        frames.append(np.asarray(camera.render()[0]).copy())
    return np.array(frames)


def read_video(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return np.array(frames)


def compose(demo, policy, clip, label, rollout=None, demo_state=None, title="policy rollout"):
    """Stack the two views with a header and, if the rollout data is given, per-frame numbers."""
    import cv2

    n = min(len(demo), len(policy))
    h, w = demo.shape[1:3]
    font, white, gray = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (200, 200, 200)
    out = []
    for i in range(n):
        canvas = np.zeros((h + 78, 2 * w + 6, 3), dtype=np.uint8)
        canvas[78:, :w] = demo[i]
        canvas[78:, w + 6:] = cv2.resize(policy[i], (w, h))
        cv2.putText(canvas, f"{clip}   frame {i:3d} / {n}", (10, 22), font, 0.6, white, 1, cv2.LINE_AA)
        cv2.putText(canvas, "human demonstration (ARCTIC)", (10, 48), font, 0.55, white, 1, cv2.LINE_AA)
        cv2.putText(canvas, "hand joints: blue = left, green = right, thumbs yellow", (10, 68), font, 0.45, gray, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{title}: {label}", (w + 16, 48), font, 0.55, white, 1, cv2.LINE_AA)
        if rollout is not None and i < len(rollout):
            err = 100 * np.linalg.norm(rollout[i, :3] - demo_state[i, :3])
            text = (f"base error {err:5.1f} cm   joint angle {rollout[i, 7]:.2f} rad "
                    f"(demo {demo_state[i, 7]:.2f})")
            cv2.putText(canvas, text, (w + 16, 68), font, 0.45, gray, 1, cv2.LINE_AA)
        out.append(canvas)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True, help="checkpoint _eval folder holding video.mp4")
    parser.add_argument("--label", default=None, help="text describing the policy, e.g. 'umi, final checkpoint'")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "stage2" / "videos"))
    parser.add_argument("--close-up", action="store_true",
                        help="use the close-camera rollout recorded by stage2_policy_video.py (video_close.mp4)")
    args = parser.parse_args()
    eval_dir = Path(args.eval_dir)
    run = eval_dir.parent.name                       # <hand>-<exp>_<obj><start>-<end>-s01-u01_B...
    hand = run.split("-")[0]
    exp = run.split("_")[0].split("-", 1)[1]           # s2base, s3world, ...; part of the names except for s2base
    prefix = "" if exp == "s2base" else f"{exp}_"
    clip = re.sub(r"^([a-z]+)(\d)", r"\1-\2", run.split("_")[1].split("-s0")[0])
    obj, start, end, subject, use_clip = parse_clip(clip)
    seq = load_sequence(obj, subject, use_clip)
    tag = eval_dir.name.replace("_eval", "")
    tag = "best_reward" if tag == f"{hand}_hand" else re.sub(rf"^last_{hand}_hand_(ep_\d+).*", r"\1", tag)
    label = args.label or f"{hand} gripper, {prefix.replace('_', ', ')}{tag.replace('_', ' ')}"

    stem = "video_close" if args.close_up else "video"
    policy = read_video(eval_dir / f"{stem}.mp4")
    rollout = demo_state = None
    rollout_file = eval_dir / f"{stem}_rollout.npy"
    if rollout_file.exists():                        # object states of the very rollout that was recorded
        data = np.load(rollout_file, allow_pickle=True).item()
        rollout, demo_state = np.asarray(data["obj_state"])[:, 0], np.asarray(data["demo_state"])
    camera = None
    if args.close_up:
        from brace_force.scripts.stage2_policy_video import CLOSE_CAMERA as camera
    demo = render_demo(seq, start, end, camera)

    frames = compose(demo, policy, clip, label, rollout, demo_state)
    os.makedirs(args.out, exist_ok=True)
    stem = Path(args.out) / f"{clip}_{prefix}{tag}_demo_vs_policy{'_closeup' if args.close_up else ''}"
    from moviepy.editor import ImageSequenceClip

    ImageSequenceClip(frames, fps=30).write_videofile(str(stem) + ".mp4", codec="libx264", logger=None)
    import cv2

    picks = np.linspace(0, len(frames) - 2, 6).astype(int)
    sheet = np.vstack([np.hstack([frames[i] for i in picks[:3]]), np.hstack([frames[i] for i in picks[3:]])])
    cv2.imwrite(str(stem) + ".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("wrote", str(stem) + ".mp4", "and", str(stem) + ".png")


if __name__ == "__main__":
    main()
