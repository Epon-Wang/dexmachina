"""Q1 for an articulated object: two rigid parts joined by one revolute joint (handoff Section 6.2).

Let ``(f_h, tau_h)`` be the wrench the base applies to the lid through the hinge, at the hinge point
``h``. With ``W_B`` the net contact wrench on part ``B`` about its CoM ``c_B``::

    lid :  W_l + [ f_h ; (h - c_l) x f_h + tau_h ] = [ f_dyn_l ; tau_dyn_l ]
    base:  W_b - [ f_h ; (h - c_b) x f_h + tau_h ] = [ f_dyn_b ; tau_dyn_b ]
    tau_h = tau_perp + tau_j * a_hat

``f_h`` (3) and ``tau_perp`` (2, perpendicular to the axis ``a_hat``) are free constraint reactions.
``tau_j`` is the axial joint torque from friction, damping and joint stops: a parameter of the physical
model, not a Newton-Euler output (see ``joint_torque_bounds``).

This module computes the right-hand sides. The left-hand sides (contacts) are in ``allocation``.
"""
from dataclasses import dataclass

import numpy as np

from .kinematics import BodyMotion, axis_angle_matrix, body_motion, derivative
from .rigid import GRAVITY, required_wrench, shift_wrench
from .urdf_params import ObjectModel, _rpy_matrix


@dataclass
class TwoBodyRequirement:
    """Per-frame requirement on a two-part object (``T`` frames, world frame, SI units)."""

    model: ObjectModel
    dt: float
    base: BodyMotion
    lid: BodyMotion
    w_base: np.ndarray      # (T, 6) [f_dyn; tau_dyn] of the base, torque about the base CoM
    w_lid: np.ndarray       # (T, 6) [f_dyn; tau_dyn] of the lid, torque about the lid CoM
    hinge_point: np.ndarray  # (T, 3) a point h on the hinge axis, m
    hinge_axis: np.ndarray  # (T, 3) unit axis a_hat as written in the URDF (positive angle = right-hand
                            #        rotation of the lid about a_hat relative to the base)
    theta: np.ndarray       # (T,) joint angle, rad
    theta_dot: np.ndarray   # (T,) rad / s
    theta_ddot: np.ndarray  # (T,) rad / s^2

    @property
    def num_frames(self):
        return self.theta.shape[0]

    def total_wrench(self, ref_point=None):
        """Wrench that all external contacts on the object (both parts together) must supply.

        The hinge reactions cancel in the sum. Returns (T, 6) ``[f; tau about ref_point]``; the
        reference point defaults to the hinge point ``h``.
        """
        ref = self.hinge_point if ref_point is None else np.asarray(ref_point, dtype=float)
        return shift_wrench(self.w_base, self.base.com, ref) + shift_wrench(self.w_lid, self.lid.com, ref)

    def lid_axial_moment(self):
        """Moment about the hinge axis that lid contacts plus the joint torque must supply, (T,) N m.

        It is ``a_hat . (tau_dyn_l + (c_l - h) x f_dyn_l)``: the lid's required wrench taken about
        ``h`` and projected on the axis, which removes the five free hinge reactions. Positive values
        act in the direction of increasing joint angle.
        """
        about_hinge = shift_wrench(self.w_lid, self.lid.com, self.hinge_point)
        return np.einsum("ti,ti->t", self.hinge_axis, about_hinge[:, 3:])

    def joint_torque_bounds(self, damping=None, friction=None, moving_threshold=0.05,
                            limit_tol=0.02, use_limits=True):
        """Bounds (lo, hi), each (T,), on the axial joint torque ``tau_j`` using the model's hinge."""
        hinge = self.model.hinge
        return joint_torque_bounds(
            self.theta, self.theta_dot,
            damping=hinge.damping if damping is None else damping,
            friction=hinge.friction if friction is None else friction,
            lower=hinge.lower, upper=hinge.upper,
            moving_threshold=moving_threshold, limit_tol=limit_tol, use_limits=use_limits,
        )


def two_body_requirement(base_origin, base_R, theta, model, dt, window=None, gravity=GRAVITY,
                         polyorder=3):
    """Newton-Euler requirement of both parts along a trajectory.

    Args:
        base_origin: (T, 3) world position of the base (parent) link-frame origin, m.
        base_R: (T, 3, 3) base link frame -> world.
        theta: (T,) joint angle, rad, about the URDF axis.
        model: ``ObjectModel`` with the parent/child links and the hinge.
        dt: frame period, s.
        window: Savitzky-Golay window in frames (odd), or None for plain finite differences.
    """
    base_origin = np.asarray(base_origin, dtype=float)
    base_R = np.asarray(base_R, dtype=float)
    theta = np.asarray(theta, dtype=float)
    hinge = model.hinge
    base_link, lid_link = model.links[hinge.parent], model.links[hinge.child]

    joint_frame = _rpy_matrix(hinge.origin_rpy)                       # child frame in parent frame at 0
    hinge_point = base_origin + np.einsum("tij,j->ti", base_R, hinge.origin)
    hinge_axis = np.einsum("tij,j->ti", base_R, joint_frame @ hinge.axis)
    lid_R = base_R @ joint_frame @ axis_angle_matrix(hinge.axis, theta)

    base = body_motion(base_origin, base_R, base_link.com, dt, window, polyorder)
    lid = body_motion(hinge_point, lid_R, lid_link.com, dt, window, polyorder)

    def world_inertia(R, inertia_link):
        return R @ inertia_link @ np.transpose(R, (0, 2, 1))

    w_base = required_wrench(base_link.mass, world_inertia(base_R, base_link.inertia),
                             base.a_com, base.omega, base.alpha, gravity)
    w_lid = required_wrench(lid_link.mass, world_inertia(lid_R, lid_link.inertia),
                            lid.a_com, lid.omega, lid.alpha, gravity)
    return TwoBodyRequirement(
        model=model, dt=dt, base=base, lid=lid, w_base=w_base, w_lid=w_lid,
        hinge_point=hinge_point, hinge_axis=hinge_axis, theta=theta,
        theta_dot=derivative(theta, dt, 1, window, polyorder),
        theta_ddot=derivative(theta, dt, 2, window, polyorder),
    )


def joint_torque_bounds(theta, theta_dot, damping, friction, lower=-np.inf, upper=np.inf,
                        moving_threshold=0.05, limit_tol=0.02, use_limits=True):
    """Bounds on ``tau_j``, the torque of the base on the lid along the joint axis (N m).

    * Moving joint (``|theta_dot| > moving_threshold`` rad/s): the torque opposes the relative motion,
      ``tau_j = -damping * theta_dot - friction * sign(theta_dot)``; lo == hi.
    * Stationary joint: static friction supplies whatever is needed, up to ``friction``; in addition a
      joint creeping below the threshold still counts as stationary, and its damping then supplies up
      to ``damping * moving_threshold``. So ``|tau_j| <= friction + damping * moving_threshold``.
    * Stationary joint at a joint stop (within ``limit_tol`` rad): the stop adds a one-sided reaction,
      upward-only at the lower limit, downward-only at the upper limit.

    Returns:
        (lo, hi): two arrays shaped like ``theta``.
    """
    theta = np.asarray(theta, dtype=float)
    theta_dot = np.asarray(theta_dot, dtype=float)
    moving = np.abs(theta_dot) > moving_threshold
    viscous_coulomb = -damping * theta_dot - friction * np.sign(theta_dot)
    static = friction + damping * moving_threshold
    lo = np.where(moving, viscous_coulomb, -static)
    hi = np.where(moving, viscous_coulomb, static)
    if use_limits:
        at_lower = ~moving & (theta <= lower + limit_tol)
        at_upper = ~moving & (theta >= upper - limit_tol)
        hi = np.where(at_lower, np.inf, hi)
        lo = np.where(at_upper, -np.inf, lo)
    return lo.astype(float), hi.astype(float)
