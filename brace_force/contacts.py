"""Contacts, friction cones and grasp-matrix columns (handoff Sections 6.3 and 6.4).

Convention: a contact's ``normal`` is the unit direction of the normal force ON THE OBJECT, so it
points into the object. All vectors are world-frame, SI units.

Friction cones are linearized with ``n_edges`` directions ``d_k = n + mu (cos(phi_k) t1 + sin(phi_k) t2)``.
Each direction has unit normal component, so a coefficient ``lambda_k`` on ``d_k`` contributes
``lambda_k`` newtons of normal force. The polygon is inscribed in the true cone (an inner
approximation): it under-estimates the available friction by at most ``1 - cos(pi / n_edges)``.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Contact:
    body: str                 # which part the contact acts on, e.g. "base" or "lid"
    point: np.ndarray         # (3,) world position, m
    normal: np.ndarray        # (3,) unit normal, direction of the normal force on the object
    mu: float                 # nominal friction coefficient
    group: str                # contacts that share one force limit, e.g. "A/pad0" or "support"
    mode: str = "stick"       # "stick": whole friction cone; "slide": only the direction opposing sliding
    slide_velocity: Optional[np.ndarray] = None   # (3,) velocity of the object's contact point
                                                  # relative to the other surface, m / s (mode="slide")


def tangent_basis(normal):
    """Two unit tangents ``t1, t2`` with ``t1 x t2 = normal``."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(helper, n)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return t1, t2


def friction_cone_edges(normal, mu, n_edges=8):
    """(n_edges, 3) edge directions of the linearized friction cone; a single row ``normal`` if ``mu`` is 0."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    if mu <= 0.0:
        return n[None, :].copy()
    t1, t2 = tangent_basis(n)
    phi = 2.0 * np.pi * np.arange(n_edges) / n_edges
    return n[None, :] + mu * (np.cos(phi)[:, None] * t1[None, :] + np.sin(phi)[:, None] * t2[None, :])


def sliding_force_direction(normal, mu, slide_velocity):
    """(1, 3) force direction of a sliding contact: ``n - mu * v_t / |v_t|``.

    ``slide_velocity`` is the velocity of the object's contact point relative to the other surface; only
    its tangential part matters. This is the contact-mode restriction of shared grasping: a sliding
    contact can only push along the one cone edge that opposes the sliding.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    v = np.asarray(slide_velocity, dtype=float)
    v_t = v - (v @ n) * n
    speed = np.linalg.norm(v_t)
    if speed < 1e-12:
        raise ValueError("a sliding contact needs a non-zero tangential velocity")
    return (n - mu * v_t / speed)[None, :]


def contact_force_directions(contact, n_edges=8, kappa=1.0):
    """Force directions available at a contact, (k, 3), each with unit normal component.

    ``kappa`` scales the friction coefficient of sticking contacts (used for the minimum required
    friction). Sliding contacts keep their nominal coefficient: their friction force is imposed by the
    motion, it is not a capability.
    """
    if contact.mode == "stick":
        return friction_cone_edges(contact.normal, kappa * contact.mu, n_edges)
    if contact.mode == "slide":
        if contact.slide_velocity is None:
            raise ValueError("mode='slide' requires slide_velocity")
        return sliding_force_direction(contact.normal, contact.mu, contact.slide_velocity)
    raise ValueError(f"unknown contact mode {contact.mode!r}")


def wrench_columns(point, directions, ref_point):
    """Grasp-matrix columns (6, k): ``[d_k ; (point - ref_point) x d_k]`` for each direction ``d_k``.

    The torque rows are about ``ref_point``.
    """
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    lever = np.asarray(point, dtype=float) - np.asarray(ref_point, dtype=float)
    return np.vstack([directions.T, np.cross(lever[None, :], directions).T])
