"""Gripper reference for a clip from the force analysis instead of from the human hands (Stage 3).

For a clip and a role (what gripper A does on the base and gripper B on the lid), it takes the
candidate pair of Stage 1 that is feasible on most frames of the clip, places a UMI gripper on each
candidate (fixed in the part's frame for the whole clip), and writes the result in the format of
DexMachina's retargeted references, under its own name:

    dexmachina/assets/retargeted/umi_hand/<subject>/<object>_use_<clip>_vector_<name>.pt

so that training can use it with ``--retarget_name <name>``. The object data in the file is copied
from the Stage 2 reference (``..._vector_handframe.pt``); only the gripper trajectories differ. Each
gripper with a role also carries the part it is attached to (``anchor_part``: ``bottom`` or ``top``)
and that part's demo pose (``anchor_pose``), for object-frame imitation (``--imi_object_frame``).

    python -m brace_force.scripts.stage3_reference --clip mixer-30-230 --role pinch pinch

What the reference is not: a motion plan. Without ``--approach`` the grippers are attached to the
parts from the first frame to the last: since DexMachina starts the robot at the reference's first
frame, every episode then starts with the grippers already closed on the object. With ``--approach``
each gripper follows the human hand (``hand_frame``) until that hand reaches the object, slides into
its grasp and closes (``plan.with_approach``), so episodes start like the Stage 2 baseline's. There
is no release, and collisions are only screened (points of the gripper inside a part or the support
are counted and reported).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brace_force.arctic_data import load_sequence, parse_clip
from brace_force.articulated import two_body_requirement
from brace_force.pipeline import load_collision_meshes, load_part_meshes
from brace_force.hand_frame import base_positions, gripper_poses_from_hand
from brace_force.plan import (first_contact_frame, gripper_overlap, gripper_points, load_candidates, pinch_pose,
                              poke_pose, pose_series, ranked_pairs, scored_approaches, with_approach, wrist_trajectory)
from brace_force.umi_asset import CLOSED_JOINT
from brace_force.support import CARDBOARD_CENTER, CARDBOARD_SIZE
from brace_force.umi_asset import BASE_LINK, HAND_NAME, forward_kinematics
from brace_force.urdf_params import ASSETS_DIR, load_arctic_object, with_simulated_hinge

RESULTS = Path(__file__).resolve().parents[1] / "results"


def transform(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def obstacles_in_part_frame(part, poses, meshes, support_box, frames):
    """The other part and the support, expressed in ``part``'s frame at the given frames."""
    other = "lid" if part == "base" else "base"
    out = []
    for t in frames:
        to_part = np.linalg.inv(transform(*poses[part](t)))
        out.append(meshes[other].copy().apply_transform(to_part @ transform(*poses[other](t))))
        out.append(support_box.copy().apply_transform(to_part))
    return out


def scored_pokes(interaction, mesh, obstacles, depth=0.003, n_directions=12):
    """Rotations of a poke about its push direction, fewest gripper points inside a solid first: [(pose, inside)]."""
    from brace_force.contacts import tangent_basis
    from brace_force.plan import _count_inside

    t1, t2 = tangent_basis(interaction.pads[0].normal)
    scored = []
    for angle in np.linspace(0.0, np.pi, n_directions, endpoint=False):       # the closed gripper is symmetric
        pose = poke_pose(interaction, np.cos(angle) * t1 + np.sin(angle) * t2)
        points = pose.p + gripper_points(0.0) @ pose.R.T
        scored.append((pose, _count_inside(mesh, points, depth) + sum(_count_inside(o, points, depth) for o in obstacles)))
    return sorted(scored, key=lambda s: s[1])


def placements(interaction, mesh, pad_length, obstacles, keep=4):
    """The ``keep`` best gripper poses for a candidate: [(GraspPose, gripper points inside a solid)]."""
    if interaction.kind == "pinch":
        return [(pinch_pose(interaction, z, pad_length), inside)
                for z, inside, _ in scored_approaches(interaction, mesh, pad_length, obstacles)[:keep]]
    return scored_pokes(interaction, mesh, obstacles)[:keep]


def build(clip, role, name, pad, scenario, geometry="collision", approach=False, shortlist_size=60):
    import torch
    import trimesh

    obj, start, end, subject, use_clip = parse_clip(clip)
    folder = {("surface", "pad"): "", ("surface", "tip"): "tip15", ("collision", "pad"): "collision", ("collision", "tip"): "collision_tip15"}
    root = RESULTS / "stage1" / folder[(geometry, pad)]
    seq_dir = root / f"{subject}_{obj}_use_{use_clip}"
    pad_length = json.load(open(root / "summary_all.json"))["config"]["pad_m"][1]
    result = np.load(seq_dir / f"{scenario}.npz", allow_pickle=True)
    candidates = load_candidates(seq_dir / "candidates.npz")
    kinds = {part: {i: c.kind for i, c in candidates[part].items()} for part in candidates}
    ranked = ranked_pairs(result["frames"], result["pairs"], result["feasible"], result["utilization"], kinds, (start, end), role)
    if not ranked:
        raise SystemExit(f"no candidate pair of role {role} in {seq_dir}")

    seq = load_sequence(obj, subject, use_clip)
    model = with_simulated_hinge(load_arctic_object(obj))
    requirement = two_body_requirement(seq.pos, seq.base_R(), seq.theta, model, 1.0 / 30.0, 9)
    poses = {"base": lambda t: (requirement.base.R[t], requirement.base.origin[t]),
             "lid": lambda t: (requirement.lid.R[t], requirement.lid.origin[t])}
    meshes = load_collision_meshes(obj) if geometry == "collision" else load_part_meshes(obj)
    size = CARDBOARD_SIZE.get(obj, CARDBOARD_SIZE["default"])
    support_box = trimesh.creation.box(extents=size, transform=transform(np.eye(3), CARDBOARD_CENTER))
    sample_frames = np.linspace(start, end - 1, 6).round().astype(int)
    obstacles = {part: obstacles_in_part_frame(part, poses, meshes, support_box, sample_frames) for part in ("base", "lid")}

    # Among the pairs feasible on (nearly) as many frames as the best one, take the pair and the finger
    # directions with the fewest conflicts: gripper inside a part or the support, gripper inside the other gripper.
    shortlist = [r for r in ranked if r[1] >= ranked[0][1] - 0.02][:shortlist_size]
    cache = {}

    def placed(part, index):
        if (part, index) not in cache:
            cache[(part, index)] = placements(candidates[part][index], meshes[part], pad_length, obstacles[part])
        return cache[(part, index)]

    best, best_key, clean = None, None, 0
    for (b, l), share, force in shortlist:
        options_b = placed("base", b) if b else [(None, 0)]
        options_l = placed("lid", l) if l else [(None, 0)]
        pair_best = None
        for pose_b, inside_b in options_b:
            for pose_l, inside_l in options_l:
                overlap = 0
                if pose_b is not None and pose_l is not None:
                    for t in sample_frames:
                        overlap += gripper_overlap(transform(*poses["base"](t)) @ transform(pose_b.R, pose_b.p), pose_b.opening,
                                                   transform(*poses["lid"](t)) @ transform(pose_l.R, pose_l.p), pose_l.opening)
                key = (inside_b + inside_l + overlap, -share, force)
                if pair_best is None or key < pair_best[0]:
                    pair_best = (key, {"base": pose_b, "lid": pose_l}, {"base": inside_b, "lid": inside_l, "grippers": overlap})
        clean += pair_best[0][0] == 0
        if best_key is None or pair_best[0] < best_key:
            best, best_key = ((b, l), share, force, pair_best[1], pair_best[2]), pair_best[0]
    pair, share, force, grasp, conflicts = best
    grasp = {part: pose for part, pose in grasp.items() if pose is not None}

    report = {"clip": clip, "role": list(role), "pad_model": pad, "pad_length_m": pad_length, "scenario": scenario, "geometry": geometry,
              "pairs_of_the_role": len(ranked), "pairs_considered": len(shortlist), "pairs_without_conflict": int(clean),
              "best_feasible_share_of_any_pair": ranked[0][1],
              "pair": {"base": pair[0], "lid": pair[1]}, "feasible_share_in_clip": share, "grip_force_share_p95": force,
              "conflict_points": conflicts, "gripper_points": int(len(gripper_points(0.0))), "frames_checked": [int(t) for t in sample_frames],
              "grippers": {part: {"kind": pose.kind, "opening_mm": 1000 * pose.opening} for part, pose in grasp.items()}}

    # world trajectories of the gripper bases, whole sequence
    world = {}
    for part, pose in grasp.items():
        R = np.einsum("tij,jk->tik", requirement.base.R if part == "base" else requirement.lid.R, pose.R)
        origin = requirement.base.origin if part == "base" else requirement.lid.origin
        p = origin + np.einsum("tij,j->ti", requirement.base.R if part == "base" else requirement.lid.R, pose.p)
        world[part] = (R, p)

    # which gripper takes which part: the assignment that stays closer to the human wrists over the clip
    parts = list(world)
    window = slice(start, end)

    def cost(side_of):
        return sum(np.linalg.norm(world[part][1][window] - np.asarray(seq.world_coord[f"joints.{side}"])[window, 0], axis=1).mean()
                   for part, side in side_of.items())

    options = [dict(zip(parts, sides)) for sides in (("left", "right"), ("right", "left"))][: 2 if len(parts) == 2 else 1]
    if len(parts) == 1:
        options = [{parts[0]: "left"}, {parts[0]: "right"}]
    side_of = min(options, key=cost)
    report["side"] = side_of

    source = torch.load(ASSETS_DIR / "retargeted" / HAND_NAME / subject / f"{obj}_use_{use_clip}_vector_handframe.pt", weights_only=False)
    out = {"demo_data": source["demo_data"], "retarget_data": {}}
    device = source["retarget_data"]["left"]["wrist_pose"].device
    tensor = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)
    for side in ("left", "right"):
        part = next((p for p, s in side_of.items() if s == side), None)
        if part is None:                      # this gripper has no role: keep the Stage 2 reference for it
            out["retarget_data"][side] = source["retarget_data"][side]
            continue
        P = "L" if side == "left" else "R"
        R, p = world[part]
        finger = np.full(len(p), grasp[part].finger_joint)
        if approach:
            human = np.asarray(seq.world_coord[f"joints.{side}"])
            parts_world = [(meshes[q], np.array([transform(*poses[q](t)) for t in range(len(human))])) for q in ("base", "lid")]
            t_contact = first_contact_frame(human, parts_world, start, end, tol=0.01)
            t_contact = start + 16 if t_contact is None else max(t_contact, start + 16)
            R_hand, centre, _ = gripper_poses_from_hand(human)
            R, p, opening = with_approach(R, p, grasp[part].opening, R_hand, base_positions(R_hand, centre), t_contact)
            finger = CLOSED_JOINT - 0.5 * opening
            report["grippers"][part]["approach"] = {"human_contact_clip_frame": int(t_contact - start),
                                                    "follows_the_hand_until_clip_frame": int(t_contact - 16 - start)}
        angles = wrist_trajectory(R)
        joints = {f"{P}_forearm_tx_link_joint": p[:, 0], f"{P}_forearm_ty_link_joint": p[:, 1], f"{P}_forearm_tz_link_joint": p[:, 2],
                  f"{P}_forearm_roll_link_joint": angles[:, 0], f"{P}_forearm_pitch_link_joint": angles[:, 1],
                  f"{P}_forearm_yaw_link_joint": angles[:, 2],
                  f"{P}_finger_joint": finger, f"{P}_finger_mimic_joint": finger}
        kpt, names, wrist = forward_kinematics(side, joints)
        qpos = {k: tensor(v) for k, v in joints.items()}
        out["retarget_data"][side] = {"joint_qpos": qpos, "joint_targets": {k: v.clone() for k, v in qpos.items()},
                                      "kpt_pos": tensor(kpt), "kpt_names": names, "wrist_pose": tensor(wrist),
                                      "wrist_link_name": BASE_LINK[side],
                                      "anchor_part": "bottom" if part == "base" else "top",
                                      "anchor_pose": tensor(pose_series(*(
                                          (requirement.base.R, requirement.base.origin) if part == "base"
                                          else (requirement.lid.R, requirement.lid.origin))))}
        step = np.abs(np.diff(angles[window], axis=0))
        report["grippers"][part].update({
            "side": side, "wrist_angle_range_rad": [float(angles[window].min()), float(angles[window].max())],
            "largest_wrist_angle_step_per_frame_rad": float(step.max()),
            "largest_wrist_translation_step_per_frame_mm": float(1000 * np.linalg.norm(np.diff(p[window], axis=0), axis=1).max())})
    path = ASSETS_DIR / "retargeted" / HAND_NAME / subject / f"{obj}_use_{use_clip}_vector_{name}.pt"
    torch.save(out, path)
    report["file"] = str(path)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", required=True, help="e.g. mixer-30-230")
    parser.add_argument("--role", nargs=2, required=True, metavar=("BASE", "LID"), help="pinch, push or none for each part")
    parser.add_argument("--name", default="brace", help="name of the reference, used as --retarget_name in training")
    parser.add_argument("--pad", choices=["pad", "tip"], default="pad", help="Stage 1 pad model: 40 mm finger pad or 15 mm fingertip")
    parser.add_argument("--scenario", default="strict_support", help="Stage 1 scenario the pair is taken from")
    parser.add_argument("--approach", action="store_true", help="reach the grasp the way the human hand reached the object")
    parser.add_argument("--geometry", choices=["surface", "collision"], default="collision",
                        help="Stage 1 run to take the candidates from: surface meshes, or the simulator's convex pieces (default)")
    args = parser.parse_args()
    report = build(args.clip, tuple(args.role), args.name, args.pad, args.scenario, args.geometry, args.approach)
    print(json.dumps(report, indent=1))
    out = RESULTS / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(out / f"reference_{args.clip}_{args.name}.json", "w"), indent=1)
