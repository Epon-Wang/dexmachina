"""The environment's support surface as contacts (handoff Sections 6.4 and 7.4).

DexMachina's scene has a fixed "cardboard" box under the object; its top face is the support. The
contact normal on the object is +z (world). Contact mode per point, from the motion of the object's
contact point (handoff Section 6.4):

* moving up faster than ``lift_speed``     -> separating, no contact;
* tangential speed above ``slide_speed``   -> sliding, only the direction opposing the sliding;
* otherwise                                -> sticking, whole friction cone.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .contacts import Contact

UP = np.array([0.0, 0.0, 1.0])

# base_env.py: CARDBOARD_POS = (0, -0.08, 0.90); size (0.2, 0.2, 0.1), or (0.15, 0.15, 0.1) for notebook
CARDBOARD_CENTER = (0.0, -0.08, 0.90)
CARDBOARD_SIZE = {"default": (0.2, 0.2, 0.1), "notebook": (0.15, 0.15, 0.1)}


@dataclass
class SupportSurface:
    z: float               # height of the surface, m
    x_range: tuple         # (lo, hi) extent of the surface, m
    y_range: tuple
    mu: float = 1.0        # nominal friction coefficient object-support


def dexmachina_support(obj_name, mu=1.0):
    """Top face of the cardboard box in DexMachina's scene for this object."""
    sx, sy, sz = CARDBOARD_SIZE.get(obj_name, CARDBOARD_SIZE["default"])
    cx, cy, cz = CARDBOARD_CENTER
    return SupportSurface(z=cz + sz / 2, x_range=(cx - sx / 2, cx + sx / 2),
                          y_range=(cy - sy / 2, cy + sy / 2), mu=mu)


def clip_polygon_to_rect(polygon, x_range, y_range):
    """Sutherland-Hodgman clipping of a convex polygon (n, 2) to an axis-aligned rectangle -> (m, 2)."""
    poly = [np.asarray(p, dtype=float) for p in polygon]
    # (axis, bound, keep points whose coordinate is >= bound if sign > 0 else <= bound)
    for axis, bound, sign in ((0, x_range[0], 1), (0, x_range[1], -1), (1, y_range[0], 1), (1, y_range[1], -1)):
        if not poly:
            break
        out = []
        for i, current in enumerate(poly):
            previous = poly[i - 1]
            cur_in = sign * (current[axis] - bound) >= 0
            prev_in = sign * (previous[axis] - bound) >= 0
            if cur_in != prev_in:
                t = (bound - previous[axis]) / (current[axis] - previous[axis])
                out.append(previous + t * (current - previous))
            if cur_in:
                out.append(current)
        poly = out
    return np.array(poly).reshape(-1, 2)


def support_polygon(points_world, surface, rest_tol=0.008, flat_tol=0.005):
    """Contact polygon (n, 3) on the support, or an empty array if the object is off it.

    The object rests on the support if its lowest point is within ``rest_tol`` of the surface. The
    contact region is then the convex hull of the points within ``flat_tol`` of that lowest point,
    clipped to the support's footprint. Measuring from the object's own lowest point, not from the
    surface, tolerates what mocap data shows for a resting object: a 1-3 mm gap and a slight tilt.
    """
    points_world = np.asarray(points_world, dtype=float)
    if len(points_world) < 3:
        return np.zeros((0, 3))
    lowest = points_world[:, 2].min()
    if lowest > surface.z + rest_tol:
        return np.zeros((0, 3))
    near = points_world[points_world[:, 2] <= lowest + flat_tol]
    if len(near) < 3:
        return np.zeros((0, 3))
    try:
        hull = near[ConvexHull(near[:, :2]).vertices, :2]
    except QhullError:
        return np.zeros((0, 3))
    clipped = clip_polygon_to_rect(hull, surface.x_range, surface.y_range)
    if len(clipped) < 3:
        return np.zeros((0, 3))
    return np.column_stack([clipped, np.full(len(clipped), surface.z)])


def support_contacts(body, points_world, surface, origin, v_origin, omega, rest_tol=0.008,
                     flat_tol=0.005, slide_speed=0.02, lift_speed=0.02):
    """Support contacts on one body at one frame, with their contact mode.

    Args:
        body: name of the body the contacts act on.
        points_world: (n, 3) surface points of that body, world frame.
        surface: ``SupportSurface``.
        origin, v_origin, omega: the body's link-frame origin, its velocity and the body's angular
            velocity (world), used for the velocity of each contact point.
        slide_speed, lift_speed: m / s thresholds for sliding and separating.
    """
    contacts = []
    for point in support_polygon(points_world, surface, rest_tol, flat_tol):
        velocity = np.asarray(v_origin, dtype=float) + np.cross(omega, point - np.asarray(origin, dtype=float))
        if velocity[2] > lift_speed:
            continue
        tangential = velocity - velocity[2] * UP
        if np.linalg.norm(tangential) > slide_speed:
            contacts.append(Contact(body, point, UP.copy(), surface.mu, "support", "slide", tangential))
        else:
            contacts.append(Contact(body, point, UP.copy(), surface.mu, "support", "stick"))
    return contacts
