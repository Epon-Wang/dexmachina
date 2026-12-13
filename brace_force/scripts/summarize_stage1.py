"""Markdown tables from the Stage 1 results (``run_stage1`` must have been run).

    python -m brace_force.scripts.summarize_stage1

Writes ``tables.md`` in the results folder. Every number comes from ``summary_all.json`` and the
per-sequence ``requirement.npz``; nothing is typed by hand.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brace_force.arctic_data import load_sequence
from brace_force.articulated import two_body_requirement
from brace_force.urdf_params import load_arctic_object, with_simulated_hinge

SCENARIOS = ("strict_nosupport", "strict_support", "relaxed")
ROLES = ("pinch+pinch", "pinch+push", "push+pinch", "push+push", "pinch+none", "push+none",
         "none+pinch", "none+push", "none+none")


def pct(x, digits=0):
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def num(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def best_role(scenario):
    roles = scenario["roles"]
    return max(roles, key=lambda r: (roles[r]["feasible_share"], -(roles[r]["utilization_when_feasible"] or {"p95": 9e9})["p95"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results" / "stage1"))
    args = parser.parse_args()
    root = Path(args.results)
    data = json.load(open(root / "summary_all.json"))
    cfg = data["config"]
    hi, lo = f"{cfg['grip_force_N']:.0f}", f"{cfg['min_grip_force_N']:.0f}"
    lines = ["# Stage 1 tables", "",
             f"Configuration: {cfg['fps']:.0f} FPS, Savitzky-Golay window {cfg['window']} frames, every "
             f"{cfg['stride']}rd frame analysed, {cfg['n_edges']} friction-cone edges, {cfg['n_pinch']} pinch + "
             f"{cfg['n_push']} push candidates per part, pad friction {cfg['mu_pad']}, support friction "
             f"{cfg['mu_support']}, UMI gripper: pad force limit {cfg['grip_force_N']:.0f} N, stroke "
             f"{1000 * cfg['stroke_m']:.1f} mm, pad {1000 * cfg['pad_m'][0]:.1f} x {1000 * cfg['pad_m'][1]:.0f} mm. "
             f"Robust set (placeholder): mass scale of each part in {list(cfg['robust_mass_scales'])}, extra hinge "
             f"Coulomb torque in {list(cfg['robust_hinge_frictions_Nm'])} N m, friction scaled by {cfg['robust_kappa']}.", ""]

    lines += ["## A. Requirement (Q1), whole sequences", "",
              "| Sequence | Frames | Weight (N) | Inertial force / weight, median | p95 | p95 at DexMachina replay speed | "
              "Lid moment about hinge, median (N m) | p95 | Hinge damping torque 0.1·|θ̇|, p95 (N m) | Joint moving | Joint at a stop |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in data["sequences"]:
        r = s["requirement"]
        req = np.load(root / f"{s['subject']}_{s['sequence']}" / "requirement.npz")
        damping = s["hinge"]["damping_used"] * np.percentile(np.abs(req["theta_dot"]), 95)
        lines.append(f"| {s['sequence']} ({s['subject']}) | {s['num_frames']} | {num(s['total_weight_N'], 1)} | "
                     f"{num(r['inertial_force_over_weight']['median'])} | {num(r['inertial_force_over_weight']['p95'])} | "
                     f"{num(r['inertial_force_over_weight_at_dexmachina_replay_speed']['p95'])} | "
                     f"{num(r['lid_axial_moment_Nm']['median'], 3)} | {num(r['lid_axial_moment_Nm']['p95'], 3)} | "
                     f"{num(damping, 3)} | {pct(r['joint_moving_share'])} | {pct(r['joint_at_stop_share'])} |")

    lines += ["", "## B. Feasibility per scenario (share of analysed frames)", "",
              "| Sequence | Scenario | Frames | Object touches support | No gripper needed | Some candidate pair feasible | "
              "Frames with no feasible pair | Lid would hit the support |",
              "|---|---|---|---|---|---|---|---|"]
    for s in data["sequences"]:
        for name in SCENARIOS:
            c = s["scenarios"][name]
            lines.append(f"| {s['sequence']} ({s['subject']}) | {name} | {c['analysed_frames']} | {pct(c['support_contact_share'])} | "
                         f"{pct(c['no_gripper_needed_share'])} | {pct(c['any_pair_feasible_share'])} | "
                         f"{len(c['infeasible_frames'])} | {pct(c['lid_hits_support_share'])} |")

    lines += ["", "## C. Best fixed pair of each role type (share of analysed frames it is feasible)", "",
              "Role = interaction of gripper A on the base + interaction of gripper B on the lid, held for the whole "
              "sequence. For each role the candidate pair that is feasible on the most frames is shown.", "",
              "| Sequence | Scenario | " + " | ".join(ROLES) + " |", "|---|---|" + "---|" * len(ROLES)]
    for s in data["sequences"]:
        for name in SCENARIOS:
            roles = s["scenarios"][name]["roles"]
            lines.append(f"| {s['sequence']} ({s['subject']}) | {name} | "
                         + " | ".join(pct(roles[r]["feasible_share"]) if r in roles else "–" for r in ROLES) + " |")

    lines += ["", "## D. The best fixed pair overall: margins and variants", "",
              "κ_req = smallest scale on the nominal friction (1.0) for which the allocation is feasible; "
              f"\"at {hi} N\" lets the pads use the full grip force, \"at {lo} N\" limits them to the gripper's minimum "
              "setting; both are taken over the frames where the pads have room. Robust = feasible at every "
              "vertex of the placeholder parameter set. LS = EgoCPT-style "
              "least squares with our threshold (1 % of the required wrench norm).", "",
              "| Sequence | Scenario | Role | Feasible | Pad has no room | Grip force used, p95 | max | "
              f"Normals alone suffice (κ_req = 0) | κ_req at {hi} N, p95 | "
              f"κ_req at {lo} N, p95 | κ_req at {lo} N above nominal | Robustly feasible | LS accepted | LS ≠ LP |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in data["sequences"]:
        for name in SCENARIOS:
            c = s["scenarios"][name]
            role = best_role(c)
            e = c["roles"][role]
            u = e["utilization_when_feasible"] or {"p95": None, "max": None}
            k = e["kappa_req_finite"] or {"p95": None}
            k20 = e["kappa_req_min_grip_finite"] or {"p95": None}
            lines.append(f"| {s['sequence']} ({s['subject']}) | {name} | {role} | {pct(e['feasible_share'])} | "
                         f"{pct(e['blocked_share'])} | {pct(u['p95'], 1)} | {pct(u['max'], 1)} | "
                         f"{pct(e['kappa_req_share_zero'])} | {num(k['p95'], 3)} | "
                         f"{num(k20['p95'], 2)} | {pct(e['kappa_req_min_grip_share_above_nominal'])} | "
                         f"{pct(e['robust_feasible_share'])} | {pct(e['ls_accepted_share'])} | {pct(e['ls_lp_disagree_share'])} |")

    lines += ["", "## E. Robustness and the least-squares variant, per role (strict, grippers only)", "",
              "| Sequence | Role | Feasible (nominal) | Robustly feasible | LS accepted | LS ≠ LP |", "|---|---|---|---|---|---|"]
    for s in data["sequences"]:
        roles = s["scenarios"]["strict_nosupport"]["roles"]
        for r in ROLES:
            if r in roles and roles[r]["feasible_share"] > 0:
                e = roles[r]
                lines.append(f"| {s['sequence']} ({s['subject']}) | {r} | {pct(e['feasible_share'])} | "
                             f"{pct(e['robust_feasible_share'])} | {pct(e['ls_accepted_share'])} | {pct(e['ls_lp_disagree_share'])} |")

    lines += ["", "## F. Sensitivity of the requirement to the smoothing window", "",
              "Accelerations come from differentiating mocap poses twice, so they depend on the Savitzky-Golay "
              "window (frames at 30 FPS; 5 = 0.17 s, 9 = 0.3 s, 15 = 0.5 s).", "",
              "| Sequence | Inertial force / weight p95: window 5 | 9 | 15 | Lid moment about hinge p95 (N m): window 5 | 9 | 15 |",
              "|---|---|---|---|---|---|---|"]
    for s in data["sequences"]:
        seq = load_sequence(s["object"], s["subject"], s["sequence"].split("_use_")[1])
        model = with_simulated_hinge(load_arctic_object(s["object"]))
        inertial, moment = [], []
        for window in (5, 9, 15):
            req = two_body_requirement(seq.pos, seq.base_R(), seq.theta, model, 1.0 / cfg["fps"], window)
            force = req.total_wrench()[:, :3] - [0, 0, s["total_weight_N"]]
            inertial.append(np.percentile(np.linalg.norm(force, axis=1) / s["total_weight_N"], 95))
            moment.append(np.percentile(np.abs(req.lid_axial_moment()), 95))
        lines.append(f"| {s['sequence']} ({s['subject']}) | " + " | ".join(num(v) for v in inertial) + " | "
                     + " | ".join(num(v, 3) for v in moment) + " |")

    out = root / "tables.md"
    out.write_text("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
