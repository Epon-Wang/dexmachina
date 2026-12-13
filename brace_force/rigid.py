"""Single rigid body: the wrench its contacts must supply (handoff Section 6.2).

Conventions used throughout ``brace_force``:

* SI units (m, kg, s, N, N m).
* World frame, z up. All vectors are expressed in world-aligned axes.
* A wrench is ``[force (3); torque (3)]``. The torque is taken about a reference point that every
  function states explicitly; nothing is implied.
* Arrays may carry a leading time dimension ``T``; shapes are then ``(T, 3)``, ``(T, 3, 3)``, ``(T, 6)``.
"""
import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])  # m / s^2, world frame


def required_wrench(mass, inertia_world, a_com, omega, alpha, gravity=GRAVITY):
    """Wrench that all contacts on one rigid body must sum to, about the body's centre of mass.

    Newton:  f   = m (a_com - g)
    Euler:   tau = I alpha + omega x (I omega)        (I about the CoM, world-aligned at this orientation)

    Args:
        mass: scalar, kg.
        inertia_world: (..., 3, 3) inertia about the CoM in world-aligned axes, kg m^2.
        a_com: (..., 3) CoM acceleration, m / s^2.
        omega: (..., 3) angular velocity, rad / s.
        alpha: (..., 3) angular acceleration, rad / s^2.
        gravity: (3,) gravity vector, m / s^2.

    Returns:
        (..., 6) ``[f (N); tau (N m) about the CoM]`` in world axes.
    """
    a_com = np.asarray(a_com, dtype=float)
    omega = np.asarray(omega, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    inertia_world = np.asarray(inertia_world, dtype=float)
    force = mass * (a_com - np.asarray(gravity, dtype=float))
    i_alpha = np.einsum("...ij,...j->...i", inertia_world, alpha)
    i_omega = np.einsum("...ij,...j->...i", inertia_world, omega)
    torque = i_alpha + np.cross(omega, i_omega)
    return np.concatenate([force, torque], axis=-1)


def shift_wrench(wrench, from_point, to_point):
    """Express the same wrench about another reference point.

    The force is unchanged; ``tau_to = tau_from + (from_point - to_point) x f``.

    Args:
        wrench: (..., 6) ``[f; tau about from_point]``.
        from_point, to_point: (..., 3) world positions, m.

    Returns:
        (..., 6) ``[f; tau about to_point]``.
    """
    wrench = np.asarray(wrench, dtype=float)
    lever = np.asarray(from_point, dtype=float) - np.asarray(to_point, dtype=float)
    force = wrench[..., :3]
    torque = wrench[..., 3:] + np.cross(lever, force)
    return np.concatenate([force, torque], axis=-1)
