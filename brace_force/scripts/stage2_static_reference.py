"""Static-object reference for a Stage 2 clip: the ADD-AUC of an object that never leaves the pose the
clip starts in. It is a reference, not a rollout: it says what leaving the object alone would score.

It takes the rollout file of any evaluation of the clip (for the demonstration states), replaces the
object states with the first demonstration frame, and scores the result with DexMachina's
``compute_add``.

    python -m brace_force.scripts.stage2_static_reference <.../checkpoint_eval/eval_ep0.npy>

Writes ``<root>/reference/<clip>_static_at_first_frame/{eval_ep0.npy,add.npy,add_stats.json}``.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


def static_rollout(data):
    """Copy of an evaluation's rollout dict whose object stays at the first demonstration frame."""
    demo = np.asarray(data["demo_state"])
    out = dict(data)
    out["obj_state"] = np.repeat(demo[:1], len(demo), axis=0)[:, None, :].copy()      # (frames, 1, state)
    return out


def clip_of_run(run_name):
    """``<hand>-<exp>_laptop30-230-s01-...`` -> (``laptop-30-230``, ``laptop``)."""
    clip = re.sub(r"^([a-z]+)(\d)", r"\1-\2", run_name.split("_")[1].split("-s0")[0])
    return clip, clip.split("-")[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollout", type=Path, help="eval_ep0.npy of any evaluation of the clip")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "stage2")
    args = parser.parse_args()
    clip, obj = clip_of_run(args.rollout.resolve().parents[1].name)
    out_dir = args.root / "reference" / f"{clip}_static_at_first_frame"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "eval_ep0.npy", static_rollout(np.load(args.rollout, allow_pickle=True).item()), allow_pickle=True)
    subprocess.run([sys.executable, "-m", "dexmachina.eval.compute_add", "--input", str(out_dir / "eval_ep0.npy"),
                    "--obj_name", obj, "--overwrite"], check=True, cwd=Path(__file__).resolve().parents[2])
    print((out_dir / "add_stats.json").read_text())
