"""Learning curves of the Stage 2 runs, read from the local offline wandb files.

DexMachina's trainer logs only to wandb; the runs here use WANDB_MODE=offline, so the history is in
``wandb/offline-run-*/run-*.wandb``. This script decodes it without any network access.

    python -m brace_force.scripts.stage2_curves            # all runs under brace_force/results/stage2
    python -m brace_force.scripts.stage2_curves --exp s2base

Writes ``curves_<exp>.csv`` (one row per logged epoch and run) and ``curves_<exp>.png``.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]      # categorical slots 1-3 of the charting guideline
PANELS = (("Episode/task_rew", "task reward per step\n(1 = object on the demo)"),
          ("Episode/pos_dist", "base position error (m)"),
          ("Episode/arti_dist", "joint angle error (rad)"),
          ("Episode/kp", "virtual object controller\ngain kp (0 = no assistance)"),
          ("episode_lengths", "episode length (steps)"))
KEYS = ["info/epochs"] + [k for k, _ in PANELS] + ["Episode/imi_rew", "Episode/rot_dist", "rewards", "time"]


def read_history(wandb_file):
    """(run name, [history rows]) from one offline ``.wandb`` file."""
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal import datastore

    store = datastore.DataStore()
    store.open_for_scan(str(wandb_file))
    name, rows = None, []
    while True:
        try:
            data = store.scan_data()
        except AssertionError:          # a partially written last record of a run still in progress
            break
        if data is None:
            break
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        kind = record.WhichOneof("record_type")
        if kind == "run":
            name = record.run.display_name or record.run.run_id
        elif kind == "history":
            rows.append({(item.key or "/".join(item.nested_key)): json.loads(item.value_json)
                         for item in record.history.item})
    return name, rows


def clip_of(run_name):
    """``umi-s2base_laptop30-230-s01-u01_B4096_...`` -> ``laptop-30-230``."""
    import re

    return re.sub(r"^([a-z]+)(\d)", r"\1-\2", run_name.split("_")[1].split("-s0")[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1] / "results" / "stage2"))
    parser.add_argument("--exp", default="s2base", help="experiment name given to training (-exp)")
    args = parser.parse_args()
    root = Path(args.root)

    runs = {}
    # runs logged online are kept in "run-<time>-<id>", offline ones in "offline-run-<time>-<id>"
    for path in sorted(glob.glob(str(root / "wandb" / "*run-*" / "run-*.wandb"))):
        name, rows = read_history(path)
        if name is None or f"-{args.exp}_" not in name or not rows:
            continue
        clip = clip_of(name)
        if clip not in runs or len(rows) > len(runs[clip]):     # keep the longest run of a clip
            runs[clip] = rows
    if not runs:
        raise SystemExit(f"no runs of experiment {args.exp!r} with logged history under {root / 'wandb'}")

    with open(root / f"curves_{args.exp}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip"] + KEYS)
        for clip, rows in sorted(runs.items()):
            for row in rows:
                writer.writerow([clip] + [row.get(k, "") for k in KEYS])

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(9, 2.2 * len(PANELS)), sharex=True)
    fig.patch.set_facecolor("white")
    for ax, (key, label) in zip(axes, PANELS):
        for (clip, rows), color in zip(sorted(runs.items()), SERIES):
            pts = [(r["info/epochs"], r[key]) for r in rows if key in r and "info/epochs" in r]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.6, label=clip)
        ax.set_ylabel(label, color=INK2, fontsize=8.5)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=len(runs), fontsize=8.5, frameon=False,
                   labelcolor=INK2)
    axes[-1].set_xlabel("training epoch", color=INK2, fontsize=9)
    fig.suptitle(f"Stage 2 baseline ({args.exp}): UMI gripper, one seed per clip",
                 x=0.02, ha="left", fontsize=11.5, color=INK)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.06, hspace=0.25)
    out = root / f"curves_{args.exp}.png"
    fig.savefig(out, dpi=140, facecolor="white")
    print("wrote", out, "and", root / f"curves_{args.exp}.csv", "| clips:", sorted(runs), "| logged rows:",
          {c: len(r) for c, r in runs.items()})


if __name__ == "__main__":
    main()
