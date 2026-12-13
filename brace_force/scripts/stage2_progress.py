"""Progress of the Stage 2 trainings, read from the local wandb files (the training log prints no epochs).

    python -m brace_force.scripts.stage2_progress
"""
import glob
from pathlib import Path

from brace_force.scripts.stage2_curves import read_history

ROOT = Path(__file__).resolve().parents[1] / "results" / "stage2"

if __name__ == "__main__":
    for path in sorted(glob.glob(str(ROOT / "wandb" / "*run-*" / "run-*.wandb"))):
        name, rows = read_history(path)
        if name is None or len(rows) < 3:
            print(f"{Path(path).parent.name}: {len(rows)} epochs logged")
            continue
        rows = [r for r in rows if "info/epochs" in r and "_runtime" in r]       # logged every few epochs
        first, last = rows[-min(len(rows), 30)], rows[-1]
        epoch = int(last["info/epochs"])
        per_epoch = (last["_runtime"] - first["_runtime"]) / max(epoch - int(first["info/epochs"]), 1)
        print(f"{name.split('_')[1].split('-s0')[0]:16s} epoch {epoch:5d} | {per_epoch:5.2f} s/epoch | "
              f"runtime {last['_runtime'] / 3600:5.2f} h | left at this rate, to 5000: {(5000 - epoch) * per_epoch / 3600:5.2f} h")
