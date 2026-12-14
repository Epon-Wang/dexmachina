"""Gripper orientation <-> the three revolute joints of DexMachina's floating wrist.

``hand_proc/add_wrist_dof.py`` adds three prismatic joints along the world axes followed by revolute
joints "roll" about z, "pitch" about x and "yaw" about -y, with no offsets between them. This module
turns an orientation trajectory into joint trajectories that are continuous in time and bounded in
speed, including near the wrist's singular orientation (closing axis along the world z axis).
"""
import numpy as np

WRIST_LIMIT = 6.2     # rad, limit of the revolute wrist joints added by DexMachina's add_wrist_dof.py


def wrist_rotation(roll, pitch, yaw):
    """Orientation of the gripper base for the wrist's revolute joints: about z, then x, then -y."""
    ca, sa, cb, sb, cc, sc = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(-yaw), np.sin(-yaw)
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
    Ry = np.array([[cc, 0.0, sc], [0.0, 1.0, 0.0], [-sc, 0.0, cc]])
    return Rz @ Rx @ Ry


def wrist_angles(R):
    """(roll, pitch, yaw) with pitch in [-pi/2, pi/2] such that ``wrist_rotation`` gives R."""
    R = np.asarray(R, dtype=float)
    pitch = np.arcsin(np.clip(R[2, 1], -1.0, 1.0))
    if abs(np.cos(pitch)) < 1e-9:                    # fingers along the world z axis: roll and yaw are not separable
        return float(np.arctan2(R[1, 0], R[0, 0])), float(pitch), 0.0
    return float(np.arctan2(-R[0, 1], R[1, 1])), float(pitch), float(-np.arctan2(-R[2, 0], R[2, 2]))


def _wrist_jacobian(roll, pitch):
    """Columns: world-frame rotation axes of the roll, pitch and yaw joints."""
    ca, sa, cb, sb = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    return np.column_stack([[0.0, 0.0, 1.0], [ca, sa, 0.0], [sa * cb, -ca * cb, -sb]])


def _damped_step(angles, R, damping, iterations=30):
    """Wrist angles near ``angles`` that bring the wrist towards R, by damped least squares."""
    from scipy.spatial.transform import Rotation

    q = np.array(angles, dtype=float)
    for _ in range(iterations):
        error = Rotation.from_matrix(R @ wrist_rotation(*q).T).as_rotvec()      # world-frame rotation still missing
        if np.linalg.norm(error) < 1e-10:
            break
        J = _wrist_jacobian(q[0], q[1])
        q = q + J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), error)
    return q


def wrist_trajectory(Rs, max_step=0.3, exact_step=0.1, damping=0.2):
    """(T, 3) wrist angles for (T, 3, 3) orientations, continuous in time and bounded in speed.

    Every orientation has two sets of angles (and each angle its 2 pi multiples). A frame takes the set
    closest to the previous frame when that is within ``exact_step`` rad of it. Otherwise the wrist is
    at or near its singular orientation (closing axis along the world z axis, where roll and yaw turn
    about the same axis and the exact angles swing by radians for a small change of orientation): the
    frame then moves from the previous angles by damped least squares, at most ``max_step`` rad per
    joint. The result follows the orientation exactly away from the singularity and with a small,
    temporary error near it. The whole trajectory is finally shifted by multiples of 2 pi towards zero,
    to stay within the joint limits.
    """
    Rs = np.asarray(Rs, dtype=float)
    out = np.zeros((len(Rs), 3))
    previous = None
    for t, R in enumerate(Rs):
        roll, pitch, yaw = wrist_angles(R)
        options = np.array([[roll, pitch, yaw], [roll + np.pi, np.pi - pitch, yaw + np.pi]])
        if previous is None:
            current = options[0]
        else:
            options = options + 2 * np.pi * np.round((previous - options) / (2 * np.pi))
            current = options[np.argmin(np.abs(options - previous).max(axis=1))]
            if np.abs(current - previous).max() > exact_step:
                current = _damped_step(previous, R, damping)
                step = current - previous
                if np.abs(step).max() > max_step:
                    current = previous + step * (max_step / np.abs(step).max())
        out[t] = previous = current
    return out - 2 * np.pi * np.round(out.mean(axis=0) / (2 * np.pi))
