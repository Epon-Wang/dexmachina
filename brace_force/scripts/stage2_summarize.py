"""Collect the Stage 2 evaluation results into one table.

For every ``*_eval`` folder produced by ``stage2_eval.sh`` under the results root it reads DexMachina's
``add_stats.json`` (strict protocol: ADD-AUC of both parts against the demo) and the rollout file
``eval_ep0.npy`` (object state per frame and environment), from which it also reports the joint-angle
tracking error. The "static" rows are the reference of an object that never leaves its first-frame
pose (``reference/<clip>_static_at_first_frame``); they are not rollouts.

    python -m brace_force.scripts.stage2_summarize

Writes ``eval_summary.json`` and ``eval_summary.md`` in the results root.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def summarize_eval(eval_dir):
    stats = json.load(open(eval_dir / "add_stats.json"))
    data = np.load(eval_dir / "eval_ep0.npy", allow_pickle=True).item()
    obj, demo = np.asarray(data["obj_state"]), np.asarray(data["demo_state"])
    joint_error = np.abs(obj[..., 7] - demo[:, None, 7])              # (T, E) rad
    base_error = np.linalg.norm(obj[..., :3] - demo[:, None, :3], axis=-1)   # (T, E) m
    return {
        "frames": int(obj.shape[0]), "environments": int(obj.shape[1]),
        "auc_overall": stats["auc"]["overall"], "auc_base": stats["auc"]["bottom"], "auc_lid": stats["auc"]["top"],
        "add_base_m": stats["mean_add"]["bottom"], "add_lid_m": stats["mean_add"]["top"],
        "joint_error_mean_rad": float(joint_error.mean()),
        "joint_error_p95_rad": float(np.percentile(joint_error, 95)),
        "joint_within_0.2rad_share": float(np.mean(joint_error < 0.2)),
        "base_position_error_mean_m": float(base_error.mean()),
        "final_joint_error_rad": float(joint_error[-1].mean()),
    }


THRESHOLDS = np.arange(1, 10) * 0.01      # m, as in dexmachina/eval/compute_add.py


def auc(add):
    accuracy = np.array([np.mean(add < t) for t in THRESHOLDS])
    return float(np.trapz(accuracy, x=np.linspace(0, 1, len(THRESHOLDS))))


def first_env_rollout(eval_dir):
    """ADD-AUC and outcome of the first environment only: one policy rollout.

    In an evaluation with several environments all but the last are the same deterministic rollout,
    and the last has its hands parked away from the object.
    """
    add = np.load(eval_dir / "add.npy", allow_pickle=True).item()
    data = np.load(eval_dir / "eval_ep0.npy", allow_pickle=True).item()
    obj, demo = np.asarray(data["obj_state"]), np.asarray(data["demo_state"])
    return {
        "environments_in_run": int(obj.shape[1]),
        "auc_overall": 0.5 * (auc(np.asarray(add["top"])[0]) + auc(np.asarray(add["bottom"])[0])),
        "add_base_m": float(np.asarray(add["bottom"])[0].mean()),
        "joint_error_mean_rad": float(np.abs(obj[:-1, 0, 7] - demo[:-1, 7]).mean()),
        "object_fell_more_than_30cm": bool(obj[:, 0, 2].min() < demo[:, 2].min() - 0.3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "results" / "stage2"))
    args = parser.parse_args()
    root = Path(args.root)
    rows, repeats = [], []
    for stats_file in sorted(root.glob("**/add_stats.json")):
        eval_dir = stats_file.parent
        rel = eval_dir.relative_to(root)
        if "repeats" in rel.parts:                  # handled with their parent evaluation below
            continue
        if rel.parts[0] == "reference":            # reference/<clip>_static_at_first_frame
            label, clip = "static at first frame (reference, not a rollout)", rel.parts[1].split("_")[0]
        else:
            run = rel.parts[-2]                      # simple2f-<exp>_<obj><start>-<end>-s01-u01_B..._...
            clip = re.sub(r"^([a-z]+)(\d)", r"\1-\2", run.split("_")[1].split("-s0")[0])
            label = f"{run.split('_')[0]} / {rel.parts[-1].replace('_eval', '')}"
        rows.append({"clip": clip, "policy": label, **summarize_eval(eval_dir)})
        extra = sorted((eval_dir / "repeats").glob("n*/add_stats.json"), key=lambda q: int(q.parent.name[1:]))
        if extra:
            rollouts = [first_env_rollout(d) for d in [eval_dir] + [q.parent for q in extra]]
            repeats.append({"clip": clip, "policy": label, "rollouts": rollouts})
    json.dump({"evaluations": rows, "repeatability": repeats}, open(root / "eval_summary.json", "w"), indent=1)

    lines = ["# Stage 2 evaluation", "",
             "ADD-AUC as in `dexmachina/eval/eval.md` (thresholds 1-9 cm, mean over the two parts). The virtual "
             "object controller is off during evaluation.", "",
             "| Clip | Policy | Envs | ADD-AUC | AUC base | AUC lid | ADD base (cm) | ADD lid (cm) | Joint error mean (rad) | "
             "p95 | Frames within 0.2 rad |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["clip"], r["policy"])):
        lines.append(f"| {r['clip']} | {r['policy']} | {r['environments']} | {r['auc_overall']:.3f} | {r['auc_base']:.3f} | "
                     f"{r['auc_lid']:.3f} | {100 * r['add_base_m']:.1f} | {100 * r['add_lid_m']:.1f} | "
                     f"{r['joint_error_mean_rad']:.2f} | {r['joint_error_p95_rad']:.2f} | {100 * r['joint_within_0.2rad_share']:.0f}% |")
    if repeats:
        lines += ["", "## Repeatability", "",
                  "One evaluation is one deterministic rollout (all environments but the last are identical; the last "
                  "has its hands parked). Each checkpoint was therefore evaluated again with other environment counts, "
                  "which changes the batch numerics. ADD-AUC below is of the first environment of each run.", "",
                  "| Clip | Policy | Rollouts | ADD-AUC mean | min | max | Rollouts in which the object fell more than 30 cm | "
                  "ADD-AUC per rollout |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(repeats, key=lambda r: (r["clip"], r["policy"])):
            a = [x["auc_overall"] for x in r["rollouts"]]
            fell = sum(x["object_fell_more_than_30cm"] for x in r["rollouts"])
            lines.append(f"| {r['clip']} | {r['policy']} | {len(a)} | {np.mean(a):.3f} | {min(a):.3f} | {max(a):.3f} | "
                         f"{fell} of {len(a)} | {', '.join(f'{v:.2f}' for v in a)} |")
    (root / "eval_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
