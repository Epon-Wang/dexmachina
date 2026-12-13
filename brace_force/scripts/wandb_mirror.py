"""Mirror an offline wandb run to an online run while it is still training.

``wandb sync`` on an offline run that is still being written uploads the rows but leaves the run
unindexed (no charts, "finished"). This script instead opens a normal online run and forwards the
history rows of the offline file to it as they appear, until the training process exits.

    python -m brace_force.scripts.wandb_mirror --offline-dir <.../wandb/offline-run-...> --pid <training pid>

The online run gets the id ``<offline id>live`` and the same name and config as the offline run.
"""
import argparse
import glob
import os
import time

import yaml

from brace_force.scripts.stage2_curves import read_history


def load_config(offline_dir):
    path = os.path.join(offline_dir, "files", "config.yaml")
    if not os.path.exists(path):
        return {}
    raw = yaml.safe_load(open(path)) or {}
    return {k: v["value"] for k, v in raw.items() if isinstance(v, dict) and "value" in v and not k.startswith("_")}


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline-dir", required=True)
    parser.add_argument("--pid", type=int, default=None, help="training process; mirroring stops when it exits")
    parser.add_argument("--project", default="dexmachina")
    parser.add_argument("--poll", type=float, default=60.0, help="seconds between scans of the offline file")
    args = parser.parse_args()

    import wandb

    offline_file = glob.glob(os.path.join(args.offline_dir, "run-*.wandb"))[0]
    offline_id = os.path.basename(offline_file)[len("run-"):-len(".wandb")]
    name, rows = read_history(offline_file)
    run = wandb.init(project=args.project, id=f"{offline_id}live", name=name, resume="allow",
                     config=load_config(args.offline_dir), dir=args.offline_dir, mode="online",
                     notes="Live mirror of an offline run (brace_force/scripts/wandb_mirror.py).",
                     tags=["brace", "stage2", "mirror"])
    last_step = run.step if run.resumed else -1      # do not resend rows after a restart of the mirror
    sent = 0
    while True:
        running = args.pid is not None and alive(args.pid)
        _, rows = read_history(offline_file)
        for row in rows:
            step = int(row.get("_step", -1))
            if step <= last_step:
                continue
            wandb.log({k: v for k, v in row.items() if not k.startswith("_")}, step=step)
            last_step, sent = step, sent + 1
        print(f"{time.strftime('%H:%M:%S')} mirrored up to step {last_step} ({sent} rows this session)", flush=True)
        if not running:
            break
        time.sleep(args.poll)
    run.finish()


if __name__ == "__main__":
    main()
