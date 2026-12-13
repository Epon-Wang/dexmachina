"""Force check of a gripper *reference* trajectory (the kinematic retargeting result).

For each frame it asks which pad points lie on which part of the object, treats those as the contact
set, and runs the Stage 1 feasibility LP on them together with the support. It predicts where the
reference itself is not load-bearing, i.e. where a policy that stays near it cannot hold or move the
object and must find other contacts.

Gripper frame as in ``gripper_asset``: z approach, y closing, x pad width. Pad ``a`` is on the +y
side and pushes towards -y; pad ``b`` is on the -y side and pushes towards +y.
"""
import numpy as np
import trimesh

from .contacts import Contact
from .gripper_asset import PINCH_DEPTH

FACING_COS = np.cos(np.deg2rad(60.0))   # a pad counts only if it faces the surface within 60 degrees


def pad_frames(base_pos, base_R, opening):
    """Pad face centres and pushing directions for a gripper base pose and pad separation (m)."""
    base_pos = np.asarray(base_pos, dtype=float)
    base_R = np.asarray(base_R, dtype=float)
    y, z = base_R[:, 1], base_R[:, 2]
    centers = {"a": base_pos + PINCH_DEPTH * z + 0.5 * opening * y,
               "b": base_pos + PINCH_DEPTH * z - 0.5 * opening * y}
    normals = {"a": -y, "b": y.copy()}
    return centers, normals


def pad_contacts(centers, normals, base_R, part_mesh, part_pose, body, gripper, spec, tol=0.01):
    """Contacts of one gripper's two pads on one part.

    A corner of a pad face is a contact if the part's surface is within ``tol`` of it and the pad
    faces that surface. The contact point is the nearest surface point and the contact normal is the
    surface's inward normal there.

    Args:
        centers, normals: from ``pad_frames`` (world frame).
        base_R: (3, 3) gripper base orientation, for the pad's in-plane axes.
        part_mesh: surface mesh in the part frame; part_pose: (4, 4) part frame -> world.
        body: name of the part; gripper: prefix of the force-limit groups (``<gripper>/pad0``, ``/pad1``).
    """
    base_R = np.asarray(base_R, dtype=float)
    part_pose = np.asarray(part_pose, dtype=float)
    R_part, t_part = part_pose[:3, :3], part_pose[:3, 3]
    x, z = base_R[:, 0], base_R[:, 2]
    contacts = []
    for index, key in enumerate(("a", "b")):
        corners = np.array([centers[key] + sx * 0.5 * spec.pad_width * x + sz * 0.5 * spec.pad_length * z
                            for sx in (-1, 1) for sz in (-1, 1)])
        local = (corners - t_part) @ R_part                        # R^T (p - t)
        closest, distance, triangle = trimesh.proximity.closest_point(part_mesh, local)
        outward = part_mesh.face_normals[triangle] @ R_part.T      # world
        for k in range(4):
            if distance[k] > tol or normals[key] @ (-outward[k]) < FACING_COS:
                continue
            contacts.append(Contact(body, R_part @ closest[k] + t_part, -outward[k], spec.mu, f"{gripper}/pad{index}"))
    return contacts
