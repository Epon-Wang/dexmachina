"""Can a two-finger gripper hold a box by friction alone in DexMachina's simulator?

One gripper, fingers pointing down, closes on a box standing on a table, lifts it 10 cm in 1 s and holds
it for 4 s. The hand is loaded the way dexmachina/envs/robot.py loads it and the scene uses
DexMachina's rigid-solver settings, so the result says what a pinch grasp can do during training.

Logged: slip of the box relative to the fingers, the number of contacts, the summed normal force, the
upward force the fingers apply (compare with the weight) and the tilt of the box.

What it shows (results/umi/pinch_hold.md): the simulator's contacts are soft constraints, so a load
carried by friction makes the object creep at a speed proportional to the load, whatever the grip
force. The contact impedance (default 0.9 - 0.95) and the number of substeps set that speed.

    python -m brace_force.scripts.pinch_hold_check --hand umi --mass 1.0 --impedance 0.99
"""
import argparse
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / "dexmachina" / "assets"
# joint value with the fingers open / fully closed, finger gains as in the hand cfgs
HANDS = {
    "umi": dict(urdf=ASSETS / "umi_hand" / "umi_left_6dof.urdf", tip="left_umi_finger_a", open=0.0, closed=0.0417,
                kp=2000.0, kv=40.0, force=80.0),
}
FINGER_JOINTS = ("L_finger_joint", "L_finger_mimic_joint")
TABLE_TOP = 0.42


def run(hand_name, mass, width, impedance, impedance_hand_only, substeps, picture=None):
    import genesis as gs
    import torch

    spec = HANDS[hand_name]
    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(show_viewer=False, use_visualizer=picture is not None,
                     sim_options=gs.options.SimOptions(dt=1 / 60, substeps=substeps, gravity=(0, 0, -9.81)),
                     rigid_options=gs.options.RigidOptions(dt=1 / 60, constraint_solver=gs.constraint_solver.Newton,
                                                           enable_collision=True, enable_joint_limit=True,
                                                           max_collision_pairs=100))
    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
    # rotation of pi about x: the gripper's approach axis and the wrist's tz joint both point down
    hand = scene.add_entity(gs.morphs.URDF(file=str(spec["urdf"]), pos=(0, 0, 0.7), quat=(0.0, 1.0, 0.0, 0.0), convexify=True,
                                           fixed=True, merge_fixed_links=False, recompute_inertia=True),
                            material=gs.materials.Rigid(gravity_compensation=0.8))
    size = (0.08, width, 0.10)
    scene.add_entity(gs.morphs.Box(pos=(0, 0, TABLE_TOP - 0.02), size=(0.3, 0.3, 0.04), fixed=True))
    box = scene.add_entity(gs.morphs.Box(pos=(0, 0, TABLE_TOP + size[2] / 2), size=size, fixed=False),
                           material=gs.materials.Rigid(rho=mass / np.prod(size)))
    camera = scene.add_camera(pos=(0.5, -0.5, 0.8), lookat=(0, 0, 0.52), res=(640, 640), fov=35, GUI=False) if picture else None
    scene.build()

    if impedance is not None:                # (timeconst, dampratio, dmin, dmax, width, mid, power) per geom
        field = scene.sim.rigid_solver.geoms_info.sol_params
        values = field.to_numpy()
        rows = slice(hand.geom_start, hand.geom_end) if impedance_hand_only else slice(None)
        values[rows, 2] = values[rows, 3] = impedance
        field.from_numpy(values)

    idx = {j.name: j.dof_start - hand.dof_start for j in hand.joints if j.n_dofs == 1}
    fingers, tz = [idx[name] for name in FINGER_JOINTS], idx["L_forearm_tz_link_joint"]
    n = hand.n_dofs
    kp, kv, limit = np.zeros(n), np.zeros(n), np.zeros(n)
    kp[fingers], kv[fingers], limit[fingers] = spec["kp"], spec["kv"], spec["force"]
    for name, i in idx.items():              # wrist gains as in the hand cfgs
        if "forearm_t" in name:
            kp[i], kv[i], limit[i] = 350.0, 15.0, 100.0
        elif "forearm" in name:
            kp[i], kv[i], limit[i] = 60.0, 3.0, 100.0
    hand.set_dofs_kp(kp)
    hand.set_dofs_kv(kv)
    hand.set_dofs_force_range(-limit, limit)

    target = np.zeros(n)
    target[fingers] = spec["open"]
    position = lambda entity: entity.get_pos().cpu().numpy().reshape(3)
    tip = lambda: position(hand.get_link(spec["tip"]))

    def step(count=1):
        for _ in range(count):
            hand.control_dofs_position(torch.tensor(target, dtype=torch.float32))
            scene.step()

    def contact_forces():                    # forces of the hand on the box, (n, 3)
        contacts = box.get_contacts(with_entity=hand)
        array = lambda value: np.asarray(value.cpu() if hasattr(value, "cpu") else value)
        force = array(contacts["force_a"]).reshape(-1, 3)          # force on link a of each contact
        link_a = array(contacts["link_a"]).reshape(-1)
        on_hand = np.array([hand.link_start <= link < hand.link_end for link in link_a], dtype=bool)
        return np.where(on_hand[:, None], -force, force) if len(force) else force

    def tilt():
        return float(np.degrees(2 * np.arccos(min(1.0, abs(float(box.get_quat().cpu().numpy().reshape(4)[0]))))))

    step(40)
    for k in range(60):                      # down over the box, fingers open
        target[tz] = 0.10 * (k + 1) / 60
        step()
    step(30)
    target[fingers] = spec["closed"]
    step(90)
    grip = float(np.abs(contact_forces()[:, 1]).sum()) / 2
    z_box, z_tip = position(box)[2], tip()[2]
    rows = []
    for k in range(60 + 240):                # lift 10 cm in 1 s, hold 4 s
        if k < 60:
            target[tz] = 0.10 - 0.10 * (k + 1) / 60
        step()
        if k % 60 == 59:
            force = contact_forces()
            rows.append(dict(t=(k + 1) / 60, slip_mm=1000 * float((tip()[2] - z_tip) - (position(box)[2] - z_box)),
                             contacts=len(force), normal_sum_N=float(np.abs(force[:, 1]).sum()) if len(force) else 0.0,
                             up_N=float(force[:, 2].sum()) if len(force) else 0.0, tilt_deg=tilt()))
        if picture and k == 119:
            import cv2
            cv2.imwrite(str(picture), cv2.cvtColor(np.asarray(camera.render()[0]), cv2.COLOR_RGB2BGR))
    # still between the fingers and off the table (the wrist gains are soft, a heavy box makes the wrist sag)
    held = rows[-1]["contacts"] > 0 and position(box)[2] > TABLE_TOP + size[2] / 2 + 0.003
    # creep speed over the hold, from 1 s (end of the lift) to the last second the box was still in the fingers
    in_hand = [r for r in rows if r["contacts"] > 0]
    creep = (in_hand[-1]["slip_mm"] - in_hand[0]["slip_mm"]) / (in_hand[-1]["t"] - in_hand[0]["t"]) if len(in_hand) > 1 else float("nan")
    return dict(hand=hand_name, mass_kg=mass, width_mm=1000 * width, impedance=impedance, impedance_hand_only=impedance_hand_only,
                substeps=substeps, grip_N_per_side=grip, weight_N=9.81 * mass, held_5s=bool(held), creep_mm_per_s=creep, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hand", choices=sorted(HANDS), default="umi")
    parser.add_argument("--mass", type=float, default=1.0, help="box mass, kg")
    parser.add_argument("--width", type=float, default=0.03, help="box size across the closing direction, m")
    parser.add_argument("--impedance", type=float, default=None, help="contact impedance (dmin = dmax); default: simulator's 0.9 - 0.95")
    parser.add_argument("--hand-only", action="store_true", help="set the impedance on the hand's geoms only")
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--picture", type=Path, default=None, help="save a picture one second into the hold")
    parser.add_argument("--out", type=Path, default=None, help="append the result as one JSON line")
    args = parser.parse_args()
    result = run(args.hand, args.mass, args.width, args.impedance, args.hand_only, args.substeps, args.picture)
    for row in result["rows"]:
        print(f"t={row['t']:.0f}s slip {row['slip_mm']:6.1f} mm | contacts {row['contacts']:2d} | normal sum {row['normal_sum_N']:5.1f} N "
              f"| up {row['up_N']:5.1f} N (weight {result['weight_N']:.1f}) | tilt {row['tilt_deg']:.1f} deg")
    print(f"grip {result['grip_N_per_side']:.1f} N per side, held for 5 s: {result['held_5s']}, creep {result['creep_mm_per_s']:.1f} mm/s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
