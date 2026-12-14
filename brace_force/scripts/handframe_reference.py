"""Thumb-index gripper reference with the gripper oriented by the hand's own frame.

Same idea as the Stage 2 reference (the gripper stands in for thumb and index finger), different
orientation rule: see ``brace_force/hand_frame.py``. The gripper closes along the palm normal, points
where the hand points and has its upper side towards the thumb; the thumb tip and the index tip give
the pinch point and the opening. It is written in the format of DexMachina's retargeted references:

    dexmachina/assets/retargeted/umi_hand/<subject>/<object>_use_<clip>_vector_<name>.pt

and used with ``--retarget_name <name>``. The object data is copied from ``..._vector_para.pt``.

    python -m brace_force.scripts.handframe_reference --objects laptop ketchup mixer

Unlike ``parallel_retarget.py`` this is purely kinematic: the trajectory is not passed through the
simulator, so the gripper may overlap the object in the reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brace_force.arctic_data import load_sequence
from brace_force.hand_frame import base_positions, gripper_poses_from_hand
from brace_force.umi_asset import BASE_LINK, CLOSED_JOINT, HAND_NAME, forward_kinematics
from brace_force.wrist import wrist_rotation, wrist_trajectory
from brace_force.urdf_params import ASSETS_DIR

RESULTS = Path(__file__).resolve().parents[1] / "results"


def build(obj, name, closing="palm_normal", subject="s01", use_clip="01"):
    import torch

    seq = load_sequence(obj, subject, use_clip)
    source = torch.load(ASSETS_DIR / "retargeted" / HAND_NAME / subject / f"{obj}_use_{use_clip}_vector_para.pt", weights_only=False)
    device = source["retarget_data"]["left"]["wrist_pose"].device
    tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    out = {"demo_data": source["demo_data"], "retarget_data": {}}
    report = {"object": obj, "name": name, "closing": closing}
    for side in ("left", "right"):
        P = "L" if side == "left" else "R"
        R, centre, opening = gripper_poses_from_hand(np.asarray(seq.world_coord[f"joints.{side}"]), closing=closing)
        p = base_positions(R, centre)
        angles = wrist_trajectory(R)
        finger = CLOSED_JOINT - 0.5 * opening
        joints = {f"{P}_forearm_tx_link_joint": p[:, 0], f"{P}_forearm_ty_link_joint": p[:, 1], f"{P}_forearm_tz_link_joint": p[:, 2],
                  f"{P}_forearm_roll_link_joint": angles[:, 0], f"{P}_forearm_pitch_link_joint": angles[:, 1],
                  f"{P}_forearm_yaw_link_joint": angles[:, 2], f"{P}_finger_joint": finger, f"{P}_finger_mimic_joint": finger}
        kpt, names, wrist = forward_kinematics(side, joints)
        qpos = {k: tensor(v) for k, v in joints.items()}
        out["retarget_data"][side] = {"joint_qpos": qpos, "joint_targets": {k: v.clone() for k, v in qpos.items()},
                                      "kpt_pos": tensor(kpt), "kpt_names": names, "wrist_pose": tensor(wrist),
                                      "wrist_link_name": BASE_LINK[side]}
        error = [np.degrees(np.arccos(np.clip((np.trace(wrist_rotation(*a).T @ r) - 1) / 2, -1, 1))) for a, r in zip(angles, R)]
        report[side] = {"largest_wrist_angle_step_per_frame_rad": float(np.abs(np.diff(angles, axis=0)).max()),
                        "wrist_orientation_error_deg": {"median": float(np.median(error)), "max": float(np.max(error))},
                        "opening_mm": {"median": float(1000 * np.median(opening)), "fully_open_share": float(np.mean(opening >= 2 * CLOSED_JOINT - 1e-6))}}
    path = ASSETS_DIR / "retargeted" / HAND_NAME / subject / f"{obj}_use_{use_clip}_vector_{name}.pt"
    torch.save(out, path)
    report["file"] = str(path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objects", nargs="+", default=["laptop", "ketchup", "mixer"])
    parser.add_argument("--name", default="handframe", help="name of the reference, used as --retarget_name in training")
    parser.add_argument("--closing", choices=["palm_normal", "thumb_side"], default="palm_normal",
                        help="which hand axis the gripper closes along (see brace_force/hand_frame.py)")
    args = parser.parse_args()
    out = RESULTS / "umi" / "handframe"
    out.mkdir(parents=True, exist_ok=True)
    for obj in args.objects:
        report = build(obj, args.name, args.closing)
        json.dump(report, open(out / f"reference_{obj}_{args.name}.json", "w"), indent=1)
        print(json.dumps(report, indent=1))
