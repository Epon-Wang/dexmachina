"""Timeline figure per sequence from the Stage 1 results (``run_stage1`` must have been run).

    python -m brace_force.scripts.plot_stage1

Writes ``timeline.png`` next to each sequence's ``summary.json``.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# reference palette of the charting guideline, light surface
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]              # categorical slots 1-3
GOOD, CRITICAL, NEUTRAL = "#0aac23", "#dc3c3d", "#c2c2c2"  # status: feasible / infeasible; gray: no room
SCENARIOS = (("strict_nosupport", "strict, grippers only"), ("strict_support", "strict, with support"),
             ("relaxed", "relaxed (base on support)"))


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def best_role(arrays):
    """Role whose fixed pair is feasible on the most frames."""
    roles = sorted({k.split("/")[1] for k in arrays.files if k.startswith("role/")})
    return max(roles, key=lambda r: arrays[f"role/{r}/feasible"].sum())


def plot_sequence(seq_dir):
    summary = json.load(open(seq_dir / "summary.json"))
    req = np.load(seq_dir / "requirement.npz")
    fps = summary["fps"]
    t = np.arange(summary["num_frames"]) / fps
    weight = summary["total_weight_N"]

    fig, axes = plt.subplots(6, 1, figsize=(11, 11.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1.2, 1.2, 1.6, 1.3], "hspace": 0.34})
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{summary['sequence']} ({summary['subject']}): what the object needs and whether two "
                 f"UMI grippers can supply it", x=0.07, ha="left", fontsize=12.5, color=INK, y=0.988)
    fig.text(0.07, 0.958, f"total weight {weight:.1f} N, time at {fps:.0f} FPS, every {summary['stride']}rd frame "
             f"analysed, nominal friction 1.0, first-order statics on a finite set of candidate contacts",
             fontsize=8.5, color=INK2)

    ax = axes[0]
    ax.plot(t, req["theta"], color=SERIES[0], linewidth=2)
    style(ax, "joint angle (rad)")

    ax = axes[1]
    ax.plot(t, req["com_base"][:, 2], color=SERIES[0], linewidth=2)
    style(ax, "base CoM height (m)")

    ax = axes[2]
    for key, label, color in (("total_wrench_about_hinge", "demo timing", SERIES[0]),
                              ("total_wrench_about_hinge_sim_speed", "DexMachina replay (2x speed)", SERIES[1])):
        ax.plot(t, np.linalg.norm(req[key][:, :3], axis=1) / weight, color=color, linewidth=2 if "sim" not in key else 1.2,
                label=label, zorder=3 if "sim" not in key else 2)
    ax.axhline(1.0, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(t[-1], 1.0, " weight", va="center", ha="left", fontsize=8, color=INK2)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False, ncol=2, labelcolor=INK2)
    style(ax, "required force / weight")

    ax = axes[3]
    ax.plot(t, req["lid_axial_moment"], color=SERIES[0], linewidth=2)
    ax.axhline(0.0, color=AXIS, linewidth=1)
    style(ax, "lid moment about\nhinge axis (N m)")

    # feasibility strips: 0 infeasible, 1 feasible, 2 no room for a pad
    ax = axes[4]
    rows, labels = [], []
    dt_frame = summary["stride"] / fps
    util_lines = []
    for name, title in SCENARIOS:
        arrays = np.load(seq_dir / f"{name}.npz")
        frames = arrays["frames"]
        role = best_role(arrays)
        feasible, blocked = arrays[f"role/{role}/feasible"], arrays[f"role/{role}/blocked"]
        rows.append(arrays["any_pair_feasible"].astype(int))
        labels.append(f"{title}: some candidate pair")
        rows.append(np.where(blocked, 2, feasible.astype(int)))
        labels.append(f"{title}: best fixed pair ({role})")
        util_lines.append((frames / fps, np.where(feasible, arrays[f"role/{role}/utilization"], np.nan), f"{title} ({role})"))
    grid = np.array(rows)
    cmap = ListedColormap([CRITICAL, GOOD, NEUTRAL])
    ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
              extent=(-dt_frame / 2, t[-1] + dt_frame / 2, len(rows), 0))
    for y in range(1, len(rows)):                        # surface gap between strips
        ax.axhline(y, color="white", linewidth=2 if y % 2 else 5)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels(labels, fontsize=8, color=INK2)
    ax.tick_params(length=0, colors=INK2, labelsize=8)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.legend(handles=[Patch(color=GOOD, label="feasible"), Patch(color=CRITICAL, label="no force allocation exists"),
                       Patch(color=NEUTRAL, label="no room for a pad (other part or support in the way)")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8, frameon=False, labelcolor=INK2)

    ax = axes[5]
    for (tt, util, label), color in zip(util_lines, SERIES):
        ax.plot(tt, 100 * util, color=color, linewidth=2, label=label)
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False, ncol=3, labelcolor=INK2)
    style(ax, f"grip force used by the\nbest fixed pair (% of {summary['grip_force_N']:.0f} N)")
    ax.set_xlabel("time (s)", color=INK2, fontsize=9)

    fig.subplots_adjust(left=0.30, right=0.94, top=0.925, bottom=0.05)
    for a in axes[:4]:
        a.yaxis.set_label_coords(-0.07, 0.5)
    axes[5].yaxis.set_label_coords(-0.07, 0.5)
    out = seq_dir / "timeline.png"
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results" / "stage1"))
    args = parser.parse_args()
    for summary in sorted(Path(args.results).glob("*/summary.json")):
        print(plot_sequence(summary.parent))


if __name__ == "__main__":
    main()
