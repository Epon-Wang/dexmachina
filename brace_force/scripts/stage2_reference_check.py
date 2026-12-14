"""Is the thumb-index gripper reference load-bearing? (Stage 2 prediction, CPU only.)

For every frame of a clip it takes the retargeted gripper reference that the Stage 2 baseline is
trained from (``assets/retargeted/umi_hand``, ``--retarget-name``), finds the points of the finger contact faces lying
within a tolerance of the object's parts, and asks the Stage 1 feasibility LP whether those contacts, plus the support, can
supply the object's required wrench. The requirement is computed at DexMachina's replay speed (one
demo frame per 1/60 s), because that is the motion the policy is asked to produce.

    python -m brace_force.scripts.stage2_reference_check --clips laptop-30-230 ketchup-30-230 mixer-30-230

Writes ``reference_check.json`` and ``reference_check_<clip>.npz`` in brace_force/results/stage2.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brace_force.allocation import allocate_lp
from brace_force.arctic_data import DEXMACHINA_SIM_FPS, load_sequence, parse_clip
from brace_force.kinematics import quat_wxyz_to_matrix
from brace_force.pipeline import Stage1Config, build_scenario, frame_problem
from brace_force.reference_check import finger_contacts
from brace_force.umi_asset import FINGER_EFFORT, HAND_NAME
from brace_force.urdf_params import ASSETS_DIR, load_arctic_object, with_simulated_hinge

TOLERANCES = (0.005, 0.01, 0.02)     # m: how close a point of a finger face must be to the surface to count


def to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def load_reference(obj, subject, clip, name="handframe"):
    import torch

    path = ASSETS_DIR / "retargeted" / HAND_NAME / subject / f"{obj}_use_{clip}_vector_{name}.pt"
    data = torch.load(path, weights_only=False)["retarget_data"]
    out = {}
    for side in ("left", "right"):
        names = list(data[side]["kpt_names"])
        kpt = to_numpy(data[side]["kpt_pos"])
        out[side] = {"finger_a": kpt[:, names.index(f"{side}_umi_finger_a")],
                     "finger_b": kpt[:, names.index(f"{side}_umi_finger_b")],
                     "wrist": to_numpy(data[side]["wrist_pose"])}
    return out


def pose(R, origin):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, origin
    return T


def analyse(clip, fps, stride, name="handframe"):
    obj, start, end, subject, use_clip = parse_clip(clip)
    seq = load_sequence(obj, subject, use_clip)
    model = with_simulated_hinge(load_arctic_object(obj))
    scenario = build_scenario(seq, model, "strict", True, Stage1Config(fps=fps, stride=1, n_pinch=0, n_push=0))
    reference = load_reference(obj, subject, use_clip, name)
    frames = np.arange(start, end, stride)
    limits = {f"{g}/finger{i}": FINGER_EFFORT for g in ("L", "R") for i in (0, 1)}

    result = {"frames": frames, "no_gripper_needed": np.zeros(len(frames), dtype=bool)}
    for tol in TOLERANCES:
        result[f"feasible_{tol}"] = np.zeros(len(frames), dtype=bool)
        for side in ("left", "right"):
            for part in ("base", "lid"):
                result[f"touch_{side}_{part}_{tol}"] = np.zeros(len(frames), dtype=bool)
    gap = {side: np.zeros(len(frames)) for side in ("left", "right")}

    for fi, t in enumerate(frames):
        t = int(t)
        support = scenario.support_contacts(t)
        result["no_gripper_needed"][fi] = allocate_lp(frame_problem(scenario, t, support, {})).feasible
        part_pose = {part: pose(*scenario.part_pose(part, t)) for part in ("base", "lid")}
        for tol in TOLERANCES:
            contacts = list(support)
            for side, group in (("left", "L"), ("right", "R")):
                ref = reference[side]
                base_R = quat_wxyz_to_matrix(ref["wrist"][t, 3:])
                centers = {"a": ref["finger_a"][t], "b": ref["finger_b"][t]}
                normals = {"a": -base_R[:, 1], "b": base_R[:, 1]}
                for part in ("base", "lid"):
                    found = finger_contacts(centers, normals, base_R, scenario.meshes[part], part_pose[part],
                                            part, group, tol)
                    result[f"touch_{side}_{part}_{tol}"][fi] = len(found) > 0
                    contacts += found
            result[f"feasible_{tol}"][fi] = allocate_lp(frame_problem(scenario, t, contacts, limits)).feasible
        # how far the fingertip reference points are from the object at all (either part), for context
        for side in ("left", "right"):
            ref = reference[side]
            dists = []
            for part in ("base", "lid"):
                T = part_pose[part]
                local = (np.array([ref["finger_a"][t], ref["finger_b"][t]]) - T[:3, 3]) @ T[:3, :3]
                dists.append(scenario.meshes[part].nearest.on_surface(local)[1])
            gap[side][fi] = float(np.min(dists))
    result["tip_gap_left"], result["tip_gap_right"] = gap["left"], gap["right"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", nargs="+", default=["laptop-30-230", "ketchup-30-230", "mixer-30-230"])
    parser.add_argument("--fps", type=float, default=DEXMACHINA_SIM_FPS)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--retarget-name", default="handframe", help="which reference: handframe (Stage 2), para, or a Stage 3 name")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "stage2"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for clip in args.clips:
        r = analyse(clip, args.fps, args.stride, args.retarget_name)
        np.savez_compressed(out / f"reference_check_{clip}.npz", **r)
        needs = ~r["no_gripper_needed"]
        entry = {"frames": int(len(r["frames"])), "gripper_needed_share": float(needs.mean()),
                 "median_tip_gap_m": {s: float(np.median(r[f"tip_gap_{s}"])) for s in ("left", "right")}}
        for tol in TOLERANCES:
            feasible = r[f"feasible_{tol}"]
            entry[f"tol_{tol}"] = {
                "reference_feasible_share": float(feasible.mean()),
                "reference_feasible_share_where_a_gripper_is_needed": float(feasible[needs].mean()) if needs.any() else None,
                "touch_share": {f"{side}_{part}": float(r[f"touch_{side}_{part}_{tol}"].mean())
                                for side in ("left", "right") for part in ("base", "lid")},
            }
        summary[clip] = entry
        print(clip, json.dumps(entry, indent=1))
    json.dump({"fps": args.fps, "stride": args.stride, "reference": args.retarget_name, "clips": summary}, open(out / "reference_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
