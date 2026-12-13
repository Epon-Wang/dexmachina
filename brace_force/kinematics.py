"""Pose trajectory -> velocities and accelerations, by smoothing then differentiating.

Everything is expressed in the world frame. Rotations ``R`` map body-frame vectors to world-frame
vectors. Quaternions are ``(w, x, y, z)``, the order stored in the processed ARCTIC files.

Accelerations come from double-differentiating mocap poses, so they depend on the smoothing window
(handoff Section 6.2, "Numerics"). ``window`` is the Savitzky-Golay window length in frames (odd);
``window=None`` disables smoothing and uses plain central differences.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


@dataclass
class BodyMotion:
    """Motion of one rigid body over a trajectory of ``T`` frames (world frame, SI units)."""

    origin: np.ndarray    # (T, 3) link-frame origin, m
    R: np.ndarray         # (T, 3, 3) link frame -> world
    com: np.ndarray       # (T, 3) centre of mass, m
    v_origin: np.ndarray  # (T, 3) velocity of the link-frame origin, m / s
    a_com: np.ndarray     # (T, 3) CoM acceleration, m / s^2
    omega: np.ndarray     # (T, 3) angular velocity, rad / s
    alpha: np.ndarray     # (T, 3) angular acceleration, rad / s^2


def quat_wxyz_to_matrix(quat):
    """(..., 4) quaternions ``(w, x, y, z)`` -> (..., 3, 3) rotation matrices. Need not be normalized."""
    quat = np.asarray(quat, dtype=float)
    xyzw = np.concatenate([quat[..., 1:], quat[..., :1]], axis=-1)
    return Rotation.from_quat(xyzw.reshape(-1, 4)).as_matrix().reshape(quat.shape[:-1] + (3, 3))


def axis_angle_matrix(axis, angle):
    """Rotation by ``angle`` (rad, scalar or (T,)) about the unit vector ``axis`` -> (..., 3, 3)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    angle = np.asarray(angle, dtype=float)
    rotvec = angle[..., None] * axis
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(angle.shape + (3, 3))


def derivative(x, dt, order, window=None, polyorder=3):
    """``order``-th time derivative (0, 1 or 2) of ``x`` (T, ...) along axis 0.

    With ``window`` set, a Savitzky-Golay filter fits a local polynomial of degree ``polyorder`` over
    ``window`` frames and differentiates the fit; ``order=0`` returns the smoothed signal.
    """
    x = np.asarray(x, dtype=float)
    if window is None:
        out = x
        for _ in range(order):
            out = np.gradient(out, dt, axis=0, edge_order=2)
        return out
    if window % 2 == 0 or window <= polyorder:
        raise ValueError(f"window must be odd and larger than polyorder={polyorder}, got {window}")
    if window > x.shape[0]:
        raise ValueError(f"window={window} exceeds the number of frames {x.shape[0]}")
    return savgol_filter(x, window, polyorder, deriv=order, delta=dt, axis=0, mode="interp")


def angular_velocity_world(R, dt):
    """World-frame angular velocity (T, 3) from rotation matrices (T, 3, 3), without smoothing.

    Interior frames use the central difference ``log(R[t+1] R[t-1]^T) / (2 dt)``, which is exact for a
    constant rotation rate. The two end frames use one-sided differences.
    """
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    omega = np.zeros((T, 3))
    if T < 2:
        return omega

    def log_rel(R_to, R_from):
        rel = np.einsum("tij,tkj->tik", R_to, R_from)  # R_to @ R_from^T
        return Rotation.from_matrix(rel).as_rotvec()

    if T > 2:
        omega[1:-1] = log_rel(R[2:], R[:-2]) / (2.0 * dt)
    omega[0] = log_rel(R[1:2], R[0:1])[0] / dt
    omega[-1] = log_rel(R[-1:], R[-2:-1])[0] / dt
    return omega


def body_motion(origin, R, com_local, dt, window=None, polyorder=3):
    """Kinematics of one body from its link-frame pose trajectory.

    Args:
        origin: (T, 3) world position of the link-frame origin, m.
        R: (T, 3, 3) link frame -> world.
        com_local: (3,) centre of mass in the link frame, m.
        dt: frame period, s.
        window: Savitzky-Golay window in frames (odd), or None for no smoothing.

    The CoM acceleration is the second derivative of the CoM position itself, so it contains the
    centripetal and tangential terms of an offset CoM without a separate formula.
    """
    origin = np.asarray(origin, dtype=float)
    R = np.asarray(R, dtype=float)
    com = origin + np.einsum("tij,j->ti", R, np.asarray(com_local, dtype=float))
    omega_raw = angular_velocity_world(R, dt)
    return BodyMotion(
        origin=origin,
        R=R,
        com=com,
        v_origin=derivative(origin, dt, 1, window, polyorder),
        a_com=derivative(com, dt, 2, window, polyorder),
        omega=derivative(omega_raw, dt, 0, window, polyorder),
        alpha=derivative(omega_raw, dt, 1, window, polyorder),
    )
