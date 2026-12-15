"""Stage 1 of the BRACE gripper track: offline force analysis of the shipped ARCTIC sequences.

Run from the repository root (CPU only, no simulator):

    python -m brace_force.scripts.run_stage1 --processes 16

For every sequence whose object has a URDF it evaluates three scenarios

    strict_nosupport   demo base trajectory, grippers only
    strict_support     demo base trajectory, support surface available where the object touches it
    relaxed            base resting on the support, only the joint angle follows the demo

and writes, per sequence, ``requirement.npz`` (required wrench timeline), one ``<scenario>.npz`` with
the feasibility of every candidate pair per frame and the detailed timelines of the best pair of every
role type, the candidate geometry, and a ``summary.json``.
"""
import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

# the problems are tiny: one thread per process, so that parallelism comes only from --processes
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

from brace_force.arctic_data import DEXMACHINA_SIM_FPS, list_sequences, load_sequence
from brace_force.articulated import two_body_requirement
from brace_force.candidates import GripperSpec
from brace_force.pipeline import (
    Stage1Config,
    build_scenario,
    evaluate_pairs,
    load_collision_meshes,
    load_part_meshes,
    pair_timelines,
    parameter_vertices,
)
from brace_force.urdf_params import ARCTIC_OBJECTS, load_arctic_object, with_simulated_hinge

SCENARIOS = (("strict_nosupport", "strict", False), ("strict_support", "strict", True),
             ("relaxed", "relaxed", True))
# placeholder parameter set for the robust variant: to be replaced by values agreed with the user
ROBUST_MASS_SCALES = (0.7, 1.3)
ROBUST_HINGE_FRICTIONS = (0.0, 0.3)      # N m
ROBUST_KAPPA = 0.5                        # friction at half its nominal value
DEXMACHINA_EXAMPLE_WINDOW = (30, 230)     # frames of the only clip named in the repository (box-30-230)


def role_of(scenario, base_idx, lid_idx):
    base, lid = scenario.base_candidates[base_idx], scenario.lid_candidates[lid_idx]
    return f"{base.kind if base else 'none'}+{lid.kind if lid else 'none'}"


def best_pair_per_role(scenario, result):
    """For each role type (base interaction + lid interaction), the fixed pair feasible on most frames;
    ties are broken by the lower 95th-percentile utilization."""
    best = {}
    count = result.feasible.sum(axis=1)
    for p, (bi, li) in enumerate(result.pairs):
        util = result.utilization[p][result.feasible[p]]
        key = (int(count[p]), -float(np.percentile(util, 95)) if len(util) else -np.inf)
        role = role_of(scenario, bi, li)
        if role not in best or key > best[role][0]:
            best[role] = (key, p)
    return {role: p for role, (_, p) in best.items()}


_TIMELINE_ARGS = None


def _timeline_worker(p):
    scenario, result, vertices = _TIMELINE_ARGS
    bi, li = result.pairs[p]
    return pair_timelines(scenario, int(bi), int(li), vertices, ROBUST_KAPPA)


def stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
            "max": float(values.max())}


def share(mask):
    return float(np.mean(mask)) if len(mask) else None


def summarize_role(timeline, window_mask):
    feasible = timeline["feasible"]
    kappa = timeline["kappa_req"]
    out = {
        "feasible_share": share(feasible),
        "feasible_share_example_window": share(feasible[window_mask]),
        "blocked_share": share(timeline["blocked"]),
        "utilization_when_feasible": stats(timeline["utilization"][feasible]),
        # kappa_req over the frames where the pads have room: 0 = normals alone, inf = no friction helps
        "kappa_req_share_zero": share(kappa[~timeline["blocked"]] == 0.0),
        "kappa_req_share_inf": share(np.isinf(kappa[~timeline["blocked"]])),
        "kappa_req_finite": stats(kappa[np.isfinite(kappa)]),
        # the same with the pads limited to the gripper's minimum grip-force setting
        "kappa_req_min_grip_finite": stats(timeline["kappa_req_min_grip"][np.isfinite(timeline["kappa_req_min_grip"])]),
        "kappa_req_min_grip_share_above_nominal": share(timeline["kappa_req_min_grip"][~timeline["blocked"]] > 1.0),
        "robust_feasible_share": share(timeline["robust_feasible"]),
        "ls_accepted_share": share(timeline["ls_accepted"]),
        "ls_lp_disagree_share": share(timeline["ls_accepted"] != feasible),
    }
    return out


def run_sequence(subject, obj_name, clip, config, out_root, processes, geometry="surface"):
    global _TIMELINE_ARGS
    seq = load_sequence(obj_name, subject, clip)
    # masses, CoMs and inertias from the URDF; hinge resistance as the simulator applies it
    urdf_model = load_arctic_object(obj_name)
    model = with_simulated_hinge(urdf_model)
    out_dir = Path(out_root) / f"{subject}_{seq.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    # "surface": the fine surface meshes; "collision": the convex pieces the simulator collides with
    meshes = load_collision_meshes(obj_name) if geometry == "collision" else load_part_meshes(obj_name)
    vertices = parameter_vertices(model, ROBUST_MASS_SCALES, ROBUST_HINGE_FRICTIONS)
    weight = sum(link.mass for link in model.links.values()) * 9.81
    summary = {"sequence": seq.name, "subject": subject, "object": obj_name, "num_frames": seq.num_frames,
               "fps": config.fps, "window_frames": config.window, "stride": config.stride,
               "total_weight_N": weight, "grip_force_N": config.spec.grip_force,
               "hinge": {"damping_used": model.hinge.damping, "friction_used": model.hinge.friction,
                         "damping_in_urdf": urdf_model.hinge.damping, "friction_in_urdf": urdf_model.hinge.friction},
               "scenarios": {}}

    # (a) required wrench timeline, at the demo's own timing and at DexMachina's replay speed
    req = two_body_requirement(seq.pos, seq.base_R(), seq.theta, model, 1.0 / config.fps, config.window)
    req_sim = two_body_requirement(seq.pos, seq.base_R(), seq.theta, model, 1.0 / DEXMACHINA_SIM_FPS, config.window)
    lo, hi = req.joint_torque_bounds()
    total = req.total_wrench()
    np.savez_compressed(
        out_dir / "requirement.npz", w_base=req.w_base, w_lid=req.w_lid, com_base=req.base.com,
        com_lid=req.lid.com, hinge_point=req.hinge_point, hinge_axis=req.hinge_axis, theta=req.theta,
        theta_dot=req.theta_dot, total_wrench_about_hinge=total, lid_axial_moment=req.lid_axial_moment(),
        tau_j_lo=lo, tau_j_hi=hi, total_wrench_about_hinge_sim_speed=req_sim.total_wrench(),
        lid_axial_moment_sim_speed=req_sim.lid_axial_moment())
    inertial = np.linalg.norm(total[:, :3] - [0, 0, weight], axis=1) / weight
    inertial_sim = np.linalg.norm(req_sim.total_wrench()[:, :3] - [0, 0, weight], axis=1) / weight
    summary["requirement"] = {
        "inertial_force_over_weight": stats(inertial),
        "inertial_force_over_weight_at_dexmachina_replay_speed": stats(inertial_sim),
        "lid_axial_moment_Nm": stats(np.abs(req.lid_axial_moment())),
        "joint_moving_share": share(np.abs(req.theta_dot) > 0.05),
        "joint_at_stop_share": share(np.isinf(lo) | np.isinf(hi)),
    }

    for name, protocol, support in SCENARIOS:
        t0 = time.time()
        scenario = build_scenario(seq, model, protocol, support, config, meshes)
        result = evaluate_pairs(scenario, processes)
        frames = scenario.frames
        window_mask = (frames >= DEXMACHINA_EXAMPLE_WINDOW[0]) & (frames < DEXMACHINA_EXAMPLE_WINDOW[1])
        roles = best_pair_per_role(scenario, result)
        role_names = sorted(roles)
        _TIMELINE_ARGS = (scenario, result, vertices)
        with multiprocessing.get_context("fork").Pool(min(processes, len(role_names))) as pool:
            timelines = pool.map(_timeline_worker, [roles[r] for r in role_names])

        any_feasible = result.feasible.any(axis=0)
        none_none = int(np.flatnonzero((result.pairs == 0).all(axis=1))[0])
        all_blocked = result.blocked[1:].all(axis=0) if len(result.pairs) > 1 else np.zeros(len(frames), bool)
        infeasible_frames = frames[~any_feasible]
        scen = {
            "analysed_frames": int(len(frames)),
            "n_pairs": int(len(result.pairs)),
            "n_base_candidates": len(scenario.base_candidates) - 1,
            "n_lid_candidates": len(scenario.lid_candidates) - 1,
            "any_pair_feasible_share": share(any_feasible),
            "any_pair_feasible_share_example_window": share(any_feasible[window_mask]),
            "no_gripper_needed_share": share(result.feasible[none_none]),
            "infeasible_frames": infeasible_frames.tolist(),
            "infeasible_because_every_pad_is_blocked_share": share(all_blocked & ~any_feasible),
            "lid_hits_support_share": share(scenario.lid_hits_support),
            "support_contact_share": share(np.array([len(scenario.support_contacts(int(t))) > 0 for t in frames])),
            "roles": {},
            "seconds": None,
        }
        arrays = {"frames": frames, "pairs": result.pairs, "feasible": result.feasible,
                  "utilization": result.utilization, "blocked": result.blocked,
                  "lid_hits_support": scenario.lid_hits_support, "any_pair_feasible": any_feasible}
        for role, timeline in zip(role_names, timelines):
            p = roles[role]
            entry = summarize_role(timeline, window_mask)
            entry["pair"] = [int(v) for v in result.pairs[p]]
            scen["roles"][role] = entry
            for key, value in timeline.items():
                arrays[f"role/{role}/{key}"] = value
        scen["seconds"] = round(time.time() - t0, 1)
        summary["scenarios"][name] = scen
        np.savez_compressed(out_dir / f"{name}.npz", **arrays)
        if name == SCENARIOS[0][0]:
            save_candidates(out_dir / "candidates.npz", scenario)
        print(f"  {seq.name:18s} {name:17s} any-pair {scen['any_pair_feasible_share']:.2f} "
              f"no-gripper {scen['no_gripper_needed_share']:.2f}  {scen['seconds']} s", flush=True)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def save_candidates(path, scenario):
    """Candidate geometry in each part's link frame, for reuse as contact / wrist references."""
    arrays = {}
    for part, candidates in (("base", scenario.base_candidates), ("lid", scenario.lid_candidates)):
        for ci, cand in enumerate(candidates):
            if cand is None:
                continue
            arrays[f"{part}/{ci}/kind"] = np.array(cand.kind)
            arrays[f"{part}/{ci}/width"] = np.array(cand.width)
            for pi, pad in enumerate(cand.pads):
                arrays[f"{part}/{ci}/pad{pi}/points"] = pad.points
                arrays[f"{part}/{ci}/pad{pi}/normal"] = pad.normal
                arrays[f"{part}/{ci}/pad{pi}/center"] = pad.center
    np.savez_compressed(path, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objects", nargs="*", default=list(ARCTIC_OBJECTS))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "stage1"))
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--window", type=int, default=9)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--n-pinch", type=int, default=12)
    parser.add_argument("--n-push", type=int, default=12)
    parser.add_argument("--pad-length", type=float, default=None, help="m, length of the pad along the finger (default: GripperSpec)")
    parser.add_argument("--pad-clearance", type=float, default=None, help="m, free space needed behind a pad (default: GripperSpec)")
    parser.add_argument("--geometry", choices=["surface", "collision"], default="surface",
                        help="part geometry for the contact candidates: the surface meshes, or the simulator's convex pieces")
    args = parser.parse_args()
    spec = GripperSpec()
    if args.pad_length is not None:
        spec.pad_length = args.pad_length
    if args.pad_clearance is not None:
        spec.pad_clearance = args.pad_clearance
    config = Stage1Config(fps=args.fps, window=args.window, stride=args.stride,
                          n_pinch=args.n_pinch, n_push=args.n_push, spec=spec)
    os.makedirs(args.out, exist_ok=True)
    summaries = []
    for subject, obj_name, clip in list_sequences():
        if obj_name not in args.objects:
            continue
        print(f"{subject} {obj_name}_use_{clip}", flush=True)
        summaries.append(run_sequence(subject, obj_name, clip, config, args.out, args.processes, args.geometry))
    with open(Path(args.out) / "summary_all.json", "w") as f:
        json.dump({"config": {"fps": config.fps, "window": config.window, "stride": config.stride,
                              "n_edges": config.n_edges, "n_pinch": config.n_pinch, "n_push": config.n_push,
                              "mu_pad": config.spec.mu, "mu_support": config.mu_support,
                              "grip_force_N": config.spec.grip_force, "min_grip_force_N": config.spec.min_grip_force,
                              "stroke_m": config.spec.stroke, "pad_m": [config.spec.pad_width, config.spec.pad_length],
                              "pad_clearance_m": config.spec.pad_clearance, "finger_reach_m": config.spec.finger_reach,
                              "geometry": args.geometry,
                              "robust_mass_scales": ROBUST_MASS_SCALES,
                              "robust_hinge_frictions_Nm": ROBUST_HINGE_FRICTIONS,
                              "robust_kappa": ROBUST_KAPPA},
                   "sequences": summaries}, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
