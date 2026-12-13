"""Cross-check of Q1 against the simulator (handoff Sections 6.5 and 9, Stage 1 test).

Replays a clip in Genesis with DexMachina's virtual object controller (PD on the object's 6 base DoFs
and its hinge) and no hands, no support, no collisions, then compares the PD generalized force with
the Newton-Euler requirement mapped to the same 7 coordinates:

    base translation (world x, y, z)   total required force on both parts
    base rotation                      total required torque about the base link origin
    hinge                              lid axial moment minus the joint's passive damping torque

Two comparisons:
  (i)  Newton-Euler evaluated on the SIMULATED trajectory: tests the kinematics, the URDF parameters
       and the equations against the simulator's own dynamics. Should agree closely.
  (ii) Newton-Euler evaluated on the DEMO trajectory at the replay speed: agreement up to tracking error.

How the simulator applies the PD force matters for (i). Genesis computes ``kp * error - kv * velocity``
from the state before a substep but integrates the ``kv`` term (and joint damping) implicitly, by
adding ``(kv + damping) * dt`` to the mass matrix. The force that actually acts over the substep is
therefore ``qf_applied - kv * (v_after - v_before)``, and the damping torque is ``-damping * v_after``.
The script records every substep (it runs at the substep period with one substep per step, which is
the same physics as DexMachina's 1/60 s step with two substeps) and applies that correction.

This script needs Genesis (the rest of ``brace_force`` does not). Run from the repository root:

    python -m brace_force.scripts.vo_controller_crosscheck --clip box-30-230 --kp 1000 --kv 20
"""
import argparse
import json
from pathlib import Path

import numpy as np

from brace_force.arctic_data import DEXMACHINA_SIM_FPS, load_sequence, parse_clip
from brace_force.articulated import two_body_requirement
from brace_force.kinematics import quat_wxyz_to_matrix
from brace_force.urdf_params import arctic_urdf_path, load_arctic_object


def replay(seq, urdf_path, kp, kv, force_range, backend="cpu", joint_limit=False, substeps=2):
    """Track the clip with the PD controller; return per-substep states and PD forces.

    ``kp`` and ``kv`` are (7,) gains for [x, y, z, rot x, rot y, rot z, hinge]. ``substeps`` is the
    number of integration steps per demo frame of 1/60 s (DexMachina uses 2).
    """
    import genesis as gs
    import torch

    gs.init(backend=getattr(gs, backend), logging_level="warning")
    dt = 1.0 / DEXMACHINA_SIM_FPS / substeps
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=(0, 0, -9.81)),
        rigid_options=gs.options.RigidOptions(dt=dt, constraint_solver=gs.constraint_solver.Newton,
                                              enable_collision=False, enable_joint_limit=joint_limit),
    )
    entity = scene.add_entity(gs.morphs.URDF(file=str(urdf_path), pos=seq.pos[0], quat=seq.quat[0], fixed=False,
                                             convexify=True, recompute_inertia=False, collision=False))
    scene.build()
    n = entity.n_dofs
    assert n == 7, f"expected 6 base DoFs + 1 hinge, got {n}"
    hinge = [n - 1]
    solver = scene.sim.rigid_solver
    dofs = slice(entity.dof_start, entity.dof_end)

    def set_state(t):
        entity.set_pos(torch.tensor(seq.pos[t], dtype=torch.float32))
        entity.set_quat(torch.tensor(seq.quat[t], dtype=torch.float32))
        entity.set_dofs_position(torch.tensor([seq.theta[t]], dtype=torch.float32), hinge, zero_velocity=True)
        entity.zero_all_dofs_velocity()

    targets = []
    for t in range(seq.num_frames):         # same construction as ArticulatedObject.post_scene_build_setup
        set_state(t)
        targets.append(entity.get_dofs_position().clone())
    entity.set_dofs_kp(torch.tensor(kp, dtype=torch.float32))
    entity.set_dofs_kv(torch.tensor(kv, dtype=torch.float32))
    entity.set_dofs_force_range(torch.full((n,), -float(force_range)), torch.full((n,), float(force_range)))
    set_state(0)

    def velocity():
        return entity.get_dofs_velocity().cpu().numpy().reshape(-1).copy()

    rec = {k: [] for k in ("pos", "quat", "theta", "applied", "v_before", "v_after")}
    for t in range(seq.num_frames - 1):
        entity.control_dofs_position(targets[t + 1])
        for _ in range(substeps):
            rec["pos"].append(entity.get_pos().cpu().numpy().reshape(3))
            rec["quat"].append(entity.get_quat().cpu().numpy().reshape(4))
            rec["theta"].append(float(entity.get_dofs_position().cpu().numpy().reshape(-1)[-1]))
            rec["v_before"].append(velocity())
            scene.step()
            # qf_applied is the PD force computed in this step. get_dofs_control_force is NOT used: for
            # the free joint's rotation it differences Euler angles, which is not what the solver
            # applies (the solver uses the rotation vector of the orientation error).
            rec["applied"].append(solver.dofs_state.qf_applied.to_numpy()[dofs, 0].copy())
            rec["v_after"].append(velocity())
    out = {k: np.array(v) for k, v in rec.items()}
    info = solver.dofs_info
    out["dt"] = dt
    out["hinge_damping"] = float(info.damping.to_numpy()[dofs][-1])
    out["hinge_armature"] = float(info.armature.to_numpy()[dofs][-1])
    return out


def generalized_requirement(pos, quat, theta, model, dt, window, hinge_damping, theta_dot=None):
    """Newton-Euler requirement in the object's 7 generalized coordinates.

    Returns force (T, 3) world; torque about the base link origin in world axes (T, 3) and in base-frame
    axes (T, 3); hinge torque (T,) = lid axial moment + hinge_damping * theta_dot (what an actuator
    must add on top of the joint's passive damping). ``theta_dot`` defaults to the differentiated angle.
    """
    R = quat_wxyz_to_matrix(quat)
    req = two_body_requirement(pos, R, theta, model, dt, window)
    total = req.total_wrench(ref_point=req.base.origin)
    torque_world = total[:, 3:]
    torque_body = np.einsum("tji,tj->ti", R, torque_world)
    rate = req.theta_dot if theta_dot is None else theta_dot
    hinge = req.lid_axial_moment() + hinge_damping * rate
    return total[:, :3], torque_world, torque_body, hinge


def agreement(predicted, measured, trim=5):
    """Relative RMS error, correlation and least-squares slope (measured = slope * predicted) between
    two signals (flattened), end frames dropped. A parameter error (mass, inertia, lever arm) shows up
    as a slope away from 1; discretization and timing show up as zero-mean scatter."""
    p = np.asarray(predicted)[trim:-trim].reshape(-1)
    m = np.asarray(measured)[trim:-trim].reshape(-1)
    scale = np.sqrt(np.mean(m ** 2))
    return {"rel_rms_error": float(np.sqrt(np.mean((p - m) ** 2)) / scale) if scale > 0 else None,
            "corr": float(np.corrcoef(p, m)[0, 1]) if p.std() > 0 and m.std() > 0 else None,
            "slope": float((p @ m) / (p @ p)) if (p @ p) > 0 else None,
            "rms_measured": float(scale)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", default="box-30-230")
    parser.add_argument("--kp", type=float, default=1000.0, help="translation gain, N / m")
    parser.add_argument("--kv", type=float, default=20.0, help="translation damping, N s / m")
    # DexMachina uses one number for all seven DoFs. With SI units that makes the rotational loops
    # about 70 times stiffer relative to inertia than the translational one; they then oscillate at
    # the substep rate, which finite differences cannot resolve. Separate gains keep every loop near
    # 30 rad/s so that comparison (i) is meaningful. Pass --same-gains to use --kp/--kv everywhere.
    parser.add_argument("--kp-rot", type=float, default=20.0, help="base rotation gain, N m / rad")
    parser.add_argument("--kv-rot", type=float, default=1.0)
    parser.add_argument("--kp-hinge", type=float, default=3.0, help="hinge gain, N m / rad")
    parser.add_argument("--kv-hinge", type=float, default=0.2)
    parser.add_argument("--same-gains", action="store_true")
    parser.add_argument("--substeps", type=int, default=2,
                        help="integration steps per demo frame (DexMachina: 2); raise it to see the "
                             "discretization part of the mismatch shrink")
    parser.add_argument("--force-range", type=float, default=200.0)
    parser.add_argument("--window", type=int, default=9, help="Savitzky-Golay window for the demo trajectory")
    parser.add_argument("--joint-limit", action="store_true",
                        help="keep the hinge limits on (their constraint torque is then not in the PD force)")
    parser.add_argument("--backend", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    obj, start, end, subject, clip = parse_clip(args.clip)
    seq = load_sequence(obj, subject, clip).slice(start, end)
    model = load_arctic_object(obj)
    if args.same_gains:
        kp, kv = np.full(7, args.kp), np.full(7, args.kv)
    else:
        kp = np.array([args.kp] * 3 + [args.kp_rot] * 3 + [args.kp_hinge])
        kv = np.array([args.kv] * 3 + [args.kv_rot] * 3 + [args.kv_hinge])
    sim = replay(seq, arctic_urdf_path(obj), kp, kv, args.force_range, args.backend, args.joint_limit,
                 args.substeps)
    SUBSTEPS = args.substeps
    dt = sim["dt"]
    # force that acts over each substep: the kv term is integrated implicitly
    effective = sim["applied"] - kv * (sim["v_after"] - sim["v_before"])

    # tracking error against the demo, at the demo frames (every SUBSTEPS-th record)
    pos, quat, theta = sim["pos"][::SUBSTEPS], sim["quat"][::SUBSTEPS], sim["theta"][::SUBSTEPS]
    T = len(theta)
    rel = np.einsum("tij,tkj->tik", quat_wxyz_to_matrix(quat), quat_wxyz_to_matrix(seq.quat[:T]))
    angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    report = {
        "clip": args.clip, "kp": kp.tolist(), "kv": kv.tolist(), "demo_frames": T, "substep_dt": dt,
        "joint_limit": args.joint_limit, "substeps": SUBSTEPS,
        "simulated_hinge_damping": sim["hinge_damping"],
        "urdf_hinge_damping": model.hinge.damping,
        "simulated_hinge_armature": sim["hinge_armature"],
        "tracking": {"position_mm_p95": float(np.percentile(np.linalg.norm(pos - seq.pos[:T], axis=1), 95) * 1e3),
                     "rotation_deg_p95": float(np.percentile(angle, 95)),
                     "hinge_rad_p95": float(np.percentile(np.abs(theta - seq.theta[:T]), 95))},
        "saturated_share": float(np.mean(np.abs(sim["applied"]) >= args.force_range * 0.999)),
    }

    def compare(f, tw, tb, h, measured):
        return {"translation": agreement(f, measured[:, 0:3]),
                "rotation_if_dofs_are_world_axes": agreement(tw, measured[:, 3:6]),
                "rotation_if_dofs_are_base_axes": agreement(tb, measured[:, 3:6]),
                "hinge": agreement(h, measured[:, 6])}

    # (i) Newton-Euler on the simulated trajectory, per substep. The second difference of the recorded
    # poses at state k is the acceleration of the step that leaves state k.
    predicted = generalized_requirement(sim["pos"], sim["quat"], sim["theta"], model, dt, None,
                                        sim["hinge_damping"], theta_dot=sim["v_after"][:, 6])
    report["newton_euler_on_simulated_trajectory"] = compare(*predicted, effective)
    report["same_without_the_implicit_kv_correction"] = compare(*predicted, sim["applied"])
    # (ii) Newton-Euler on the demo trajectory at the replay speed (smoothed), per demo frame, against
    # the PD force averaged over the frame's substeps
    per_frame = effective.reshape(T, SUBSTEPS, 7).mean(axis=1)
    predicted = generalized_requirement(seq.pos[:T], seq.quat[:T], seq.theta[:T], model, dt * SUBSTEPS,
                                        args.window, sim["hinge_damping"])
    report["newton_euler_on_demo_trajectory"] = compare(*predicted, per_frame)
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
