"""Force check of a gripper *reference* trajectory (the kinematic retargeting result).

For each frame it asks which points of the finger contact faces lie on which part of the object,
treats those as the contact set, and runs the Stage 1 feasibility LP on them together with the support.
It predicts where the reference itself is not load-bearing, i.e. where a policy that stays near it
cannot hold or move the object and must find other contacts.

Gripper frame as in ``umi_asset``: z along the fingers, y closing, x finger width. Finger ``a`` is on
the +y side and pushes towards -y; finger ``b`` is on the -y side and pushes towards +y. A finger's
contact face is flat and runs the whole finger; a finger frame sits on it, ``TIP_FROM_END`` behind the
finger end.
"""
import numpy as np
import trimesh

from .contacts import Contact
from .umi_asset import FACE_WIDTH, FINGER_LENGTH, TIP_FROM_END, TIP_REFERENCE_Z

FACING_COS = np.cos(np.deg2rad(60.0))   # a finger counts only if its face looks at the surface within 60 degrees
POINTS_ALONG = 6                        # sample points along a finger face, on each of its two long edges
MU = 1.0                                # finger-object friction: the simulator's default, used for every geom


def finger_frames(base_pos, base_R, opening):
    """Finger reference points and pushing directions for a gripper base pose and finger separation (m)."""
    base_pos = np.asarray(base_pos, dtype=float)
    base_R = np.asarray(base_R, dtype=float)
    y, z = base_R[:, 1], base_R[:, 2]
    centers = {"a": base_pos + TIP_REFERENCE_Z * z + 0.5 * opening * y,
               "b": base_pos + TIP_REFERENCE_Z * z - 0.5 * opening * y}
    normals = {"a": -y, "b": y.copy()}
    return centers, normals


def face_points(center, base_R):
    """(2 * POINTS_ALONG, 3) sample points on a finger's contact face: its two long edges, end to root."""
    base_R = np.asarray(base_R, dtype=float)
    x, z = base_R[:, 0], base_R[:, 2]
    along = np.linspace(TIP_FROM_END - FINGER_LENGTH, TIP_FROM_END, POINTS_ALONG)
    return np.array([np.asarray(center, dtype=float) + sx * 0.5 * FACE_WIDTH * x + s * z for sx in (-1, 1) for s in along])


def finger_contacts(centers, normals, base_R, part_mesh, part_pose, body, gripper, tol=0.01, mu=MU):
    """Contacts of one gripper's two finger faces on one part.

    A sample point of a face is a contact if the part's surface is within ``tol`` of it and the face
    looks at that surface. The contact point is the nearest surface point and the contact normal is the
    surface's inward normal there.

    Args:
        centers, normals: from ``finger_frames`` (world frame).
        base_R: (3, 3) gripper base orientation, for the face's in-plane axes.
        part_mesh: surface mesh in the part frame; part_pose: (4, 4) part frame -> world.
        body: name of the part; gripper: prefix of the force-limit groups (``<gripper>/finger0``, ``/finger1``).
    """
    part_pose = np.asarray(part_pose, dtype=float)
    R_part, t_part = part_pose[:3, :3], part_pose[:3, 3]
    contacts = []
    for index, key in enumerate(("a", "b")):
        points = face_points(centers[key], base_R)
        local = (points - t_part) @ R_part                         # R^T (p - t)
        closest, distance, triangle = trimesh.proximity.closest_point(part_mesh, local)
        outward = part_mesh.face_normals[triangle] @ R_part.T      # world
        for k in range(len(points)):
            if distance[k] > tol or normals[key] @ (-outward[k]) < FACING_COS:
                continue
            contacts.append(Contact(body, R_part @ closest[k] + t_part, -outward[k], mu, f"{gripper}/finger{index}"))
    return contacts
