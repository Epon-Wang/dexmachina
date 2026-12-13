"""Gripper contact candidates on a part's surface (handoff Section 6.4).

Two interaction types per gripper: a pinch on one part (two opposing pads, width <= stroke) and a
non-prehensile push with one pad. A pad is a flat patch, modelled by the points of its rectangle that
actually lie on the part, so that it can transmit moments. Everything is stored in the part's link
frame and transformed to the world per frame.

This is the embodiment-specific *generator*; it is a first-order geometric screen, not a grasp planner:

* only the pad faces are modelled, not the finger and palm bodies (apart from a clearance behind each
  pad and a finger-reach limit for pinches);
* a pinch uses parallel flat pads whose normal is the closing direction;
* pinches across two parts (one pad on each) are not generated.

The numbers are those of the UMI gripper (``umi_asset``). Its fingers have one long flat contact face
(25.8 x 123 mm); the "pad" of a candidate is the 40 mm at the fingertip, which is what a fingertip
grasp puts on the object.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from .contacts import Contact, tangent_basis

_EPS = 1e-4


@dataclass
class GripperSpec:
    stroke: float = 0.0834         # m, maximum opening (UMI gripper, measured on the Menagerie model)
    grip_force: float = 80.0       # N, maximum grip force, used as the limit per pad (WSG 50-110: 5 - 80 N)
    min_grip_force: float = 5.0    # N, lower end of that grip-force range
    pad_width: float = 0.0258      # m, width of the finger's contact face (measured on the mesh)
    pad_length: float = 0.040      # m, the part of the 123 mm face at the fingertip taken as the pad (a choice)
    pad_clearance: float = 0.025   # m of free space needed behind a pad (finger 21 mm thick at 40 mm from its end, plus margin)
    finger_reach: float = 0.11     # m, how far inside a part's outline a pinch can be placed (pad centre to the gripper body)
    mu: float = 1.0                # nominal pad-object friction (Genesis default; no value set in DexMachina)
    patch_tol: float = 0.0025      # m, a pad corner counts as touching if the surface is this close


@dataclass
class Pad:
    points: np.ndarray    # (k, 3) contact points on the surface, part frame, m
    normal: np.ndarray    # (3,) unit normal of the pad force on the object (into the object), part frame
    center: np.ndarray    # (3,) pad centre on the surface, part frame, m


@dataclass
class Interaction:
    kind: str             # "pinch" or "push"
    part: str             # body name the contacts act on, e.g. "base" or "lid"
    pads: list            # [Pad]: two for a pinch, one for a push
    width: float = 0.0    # m, pad separation of a pinch
    mu: float = 1.0
    grip_force: float = 80.0


def _hits(mesh, origins, directions):
    """All ray-mesh intersections: (ray index, distance along the ray, triangle index)."""
    origins = np.atleast_2d(np.asarray(origins, dtype=float))
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    if len(origins) == 0:
        return np.zeros(0, dtype=int), np.zeros(0), np.zeros(0, dtype=int)
    locations, index_ray, index_tri = mesh.ray.intersects_location(origins, directions, multiple_hits=True)
    if len(locations) == 0:
        return np.zeros(0, dtype=int), np.zeros(0), np.zeros(0, dtype=int)
    distance = np.einsum("ij,ij->i", locations - origins[index_ray], directions[index_ray])
    return index_ray, distance, index_tri


def _nearest_hit(mesh, origins, directions, min_distance=1e-6):
    """Per ray: distance and triangle of the nearest hit beyond ``min_distance`` (inf, -1 if none)."""
    n = len(np.atleast_2d(origins))
    best, tri = np.full(n, np.inf), np.full(n, -1, dtype=int)
    index_ray, distance, index_tri = _hits(mesh, origins, directions)
    for r, d, f in zip(index_ray, distance, index_tri):
        if min_distance < d < best[r]:
            best[r], tri[r] = d, f
    return best, tri


def _farthest_hit(mesh, origins, directions):
    """Per ray: distance of the farthest hit (0 if none)."""
    far = np.zeros(len(np.atleast_2d(origins)))
    index_ray, distance, _ = _hits(mesh, origins, directions)
    np.maximum.at(far, index_ray, distance)
    return far


def _pad_axes(inward_normal, angle_deg):
    t1, t2 = tangent_basis(inward_normal)
    a = np.deg2rad(angle_deg)
    return np.cos(a) * t1 + np.sin(a) * t2, -np.sin(a) * t1 + np.cos(a) * t2


def _supported_corners(mesh, center, inward_normal, width_axis, length_axis, spec, probe=0.005):
    """Points of the pad rectangle that lie on the part's surface (within ``spec.patch_tol``)."""
    outward = -np.asarray(inward_normal, dtype=float)
    corners = np.array([center + sw * 0.5 * spec.pad_width * width_axis + sl * 0.5 * spec.pad_length * length_axis
                        for sw in (-1, 1) for sl in (-1, 1)])
    origins = corners + probe * outward
    directions = np.tile(-outward, (4, 1))
    distance, tri = _nearest_hit(mesh, origins, directions)
    points = []
    for i in range(4):
        if tri[i] < 0 or abs(distance[i] - probe) > spec.patch_tol:
            continue
        if mesh.face_normals[tri[i]] @ outward < np.cos(np.deg2rad(30.0)):
            continue
        points.append(origins[i] + distance[i] * directions[i])
    return points


def _make_pad(center, inward_normal, points):
    if len(points) < 3:                      # too little of the pad touches: keep its centre as well
        points = list(points) + [np.asarray(center, dtype=float)]
    return Pad(points=np.array(points), normal=np.asarray(inward_normal, dtype=float),
               center=np.asarray(center, dtype=float))


def pad_patch(mesh, center, inward_normal, spec, angles=(0.0, 45.0, 90.0, 135.0)):
    """One pad at ``center`` pressing along ``inward_normal``; the in-plane orientation that puts the
    most pad corners on the surface is chosen."""
    center = np.asarray(center, dtype=float)
    inward_normal = np.asarray(inward_normal, dtype=float) / np.linalg.norm(inward_normal)
    best = []
    for angle in angles:
        points = _supported_corners(mesh, center, inward_normal, *_pad_axes(inward_normal, angle), spec)
        if len(points) > len(best):
            best = points
    return _make_pad(center, inward_normal, best)


def _farthest_point_subset(features, count):
    """Indices of a spread-out subset (greedy farthest-point sampling, starting from index 0)."""
    features = np.asarray(features, dtype=float)
    if len(features) <= count:
        return list(range(len(features)))
    chosen = [0]
    distance = np.linalg.norm(features - features[0], axis=1)
    while len(chosen) < count:
        nxt = int(np.argmax(distance))
        chosen.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(features - features[nxt], axis=1))
    return chosen


def _sample_surface(mesh, n_samples, seed):
    points, face_index = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    return np.asarray(points), np.asarray(mesh.face_normals[face_index])


def _free_behind(mesh, points, outward, clearance):
    """True where nothing of ``mesh`` lies within ``clearance`` outside the surface point."""
    distance, _ = _nearest_hit(mesh, points + _EPS * outward, outward)
    return distance > clearance


def pinch_candidates(mesh, part, spec, n_samples=600, max_candidates=16, seed=0,
                     antipodal_tol_deg=15.0, min_width=0.001, angles=(0.0, 45.0, 90.0, 135.0)):
    """Pinch grasps of one part: opposing pad pairs across a thickness of at most ``spec.stroke``.

    A surface sample is paired with the point where the ray along its inward normal leaves the solid.
    Kept if the two surfaces are antipodal within ``antipodal_tol_deg``, there is clearance behind both
    pads on this part, and the pinch lies within ``spec.finger_reach`` of the part's outline as seen
    along the closing direction.
    """
    p1, out1 = _sample_surface(mesh, n_samples, seed)
    closing = -out1
    width, tri = _nearest_hit(mesh, p1 + _EPS * closing, closing)
    width = width + _EPS
    ok = (tri >= 0) & (width >= min_width) & (width <= spec.stroke)
    out2 = np.zeros_like(out1)
    out2[tri >= 0] = mesh.face_normals[tri[tri >= 0]]
    ok &= np.einsum("ij,ij->i", out2, closing) >= np.cos(np.deg2rad(antipodal_tol_deg))
    p2 = p1 + np.where(np.isfinite(width), width, 0.0)[:, None] * closing
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    keep = _free_behind(mesh, p1[idx], out1[idx], spec.pad_clearance)
    keep &= _free_behind(mesh, p2[idx], closing[idx], spec.pad_clearance)
    idx = idx[keep]

    # finger reach: from the middle of the pinch, some direction perpendicular to the closing
    # direction must leave the solid within the finger length
    reachable = []
    for i in idx:
        mid = p1[i] + 0.5 * width[i] * closing[i]
        t1, t2 = tangent_basis(closing[i])
        phi = 2 * np.pi * np.arange(8) / 8
        dirs = np.cos(phi)[:, None] * t1 + np.sin(phi)[:, None] * t2
        reachable.append(_farthest_hit(mesh, np.tile(mid, (8, 1)), dirs).min() <= spec.finger_reach)
    idx = idx[np.array(reachable, dtype=bool)] if len(idx) else idx
    if len(idx) == 0:
        return []

    features = np.hstack([p1[idx] + 0.5 * width[idx, None] * closing[idx], 0.05 * closing[idx]])
    out = []
    for i in idx[_farthest_point_subset(features, max_candidates)]:
        best = ([], [])
        for angle in angles:
            axes = _pad_axes(closing[i], angle)
            a = _supported_corners(mesh, p1[i], closing[i], *axes, spec)
            b = _supported_corners(mesh, p2[i], -closing[i], *axes, spec)
            if len(a) + len(b) > len(best[0]) + len(best[1]):
                best = (a, b)
        pads = [_make_pad(p1[i], closing[i], best[0]), _make_pad(p2[i], -closing[i], best[1])]
        out.append(Interaction("pinch", part, pads, width=float(width[i]), mu=spec.mu,
                               grip_force=spec.grip_force))
    return out


def push_candidates(mesh, part, spec, n_samples=400, max_candidates=16, seed=0):
    """Single-pad pushes on one part, spread over its surface, with clearance behind the pad."""
    points, outward = _sample_surface(mesh, n_samples, seed)
    idx = np.flatnonzero(_free_behind(mesh, points, outward, spec.pad_clearance))
    if len(idx) == 0:
        return []
    features = np.hstack([points[idx], 0.05 * outward[idx]])
    out = []
    for i in idx[_farthest_point_subset(features, max_candidates)]:
        pad = pad_patch(mesh, points[i], -outward[i], spec)
        out.append(Interaction("push", part, [pad], mu=spec.mu, grip_force=spec.grip_force))
    return out


def interaction_contacts(interaction, R, origin, gripper):
    """World-frame contacts of an interaction for a part at pose ``(R, origin)``.

    Each pad is its own force-limit group ``"<gripper>/pad<i>"``. Pads are sticking contacts: they hold
    or move with the part.
    """
    R = np.asarray(R, dtype=float)
    origin = np.asarray(origin, dtype=float)
    contacts = []
    for pi, pad in enumerate(interaction.pads):
        normal = R @ pad.normal
        for point in pad.points:
            contacts.append(Contact(interaction.part, origin + R @ point, normal, interaction.mu,
                                    f"{gripper}/pad{pi}"))
    return contacts


def force_limits(interaction, gripper):
    """Force-limit groups of an interaction: every pad is limited to the grip force."""
    return {f"{gripper}/pad{pi}": interaction.grip_force for pi in range(len(interaction.pads))}


def blocked_by_mesh(pads, spec, other_mesh, other_poses):
    """Whether another part occupies the space right outside the pads, per pose.

    Args:
        pads: [Pad] in their own part's frame.
        other_mesh: surface mesh of the other part, in that part's frame.
        other_poses: (F, 4, 4) pose of the other part expressed in the pads' part frame.

    Returns:
        (F,) bool. A pad point is blocked if the other part's surface lies within ``spec.pad_clearance``
        outside it, or if the point is inside the other part (odd number of surface crossings).
    """
    points = np.vstack([pad.points for pad in pads])
    outward = np.vstack([np.tile(-pad.normal, (len(pad.points), 1)) for pad in pads])
    other_poses = np.asarray(other_poses, dtype=float)
    F, n = len(other_poses), len(points)
    R = other_poses[:, :3, :3]
    t = other_poses[:, :3, 3]
    # rays expressed in the other part's frame: x' = R^T (x - t)
    origins = np.einsum("fji,fnj->fni", R, (points + _EPS * outward)[None] - t[:, None, :]).reshape(-1, 3)
    directions = np.einsum("fji,nj->fni", R, outward).reshape(-1, 3)
    index_ray, distance, _ = _hits(other_mesh, origins, directions)
    blocked = np.zeros(F * n, dtype=bool)
    if len(index_ray):
        near = np.zeros(F * n, dtype=bool)
        np.logical_or.at(near, index_ray, (distance > 0) & (distance <= spec.pad_clearance))
        # parity of distinct crossings: a ray through a shared edge is reported once per triangle
        crossings = np.unique(np.column_stack([index_ray, np.round(distance, 7)]), axis=0)
        count = np.bincount(crossings[:, 0].astype(int), minlength=F * n)
        blocked = near | (count % 2 == 1)
    return blocked.reshape(F, n).any(axis=1)


def blocked_by_support(pads, spec, surface, R, origin):
    """Whether the support occupies the space right outside the pads of a part at pose ``(R, origin)``.

    ``R`` may be (3, 3) with ``origin`` (3,), or (F, 3, 3) with (F, 3); returns a bool or (F,) bools.
    """
    R = np.asarray(R, dtype=float)
    origin = np.asarray(origin, dtype=float)
    points = np.vstack([pad.points for pad in pads])
    outward = np.vstack([np.tile(-pad.normal, (len(pad.points), 1)) for pad in pads])
    world = origin[..., None, :] + np.einsum("...ij,nj->...ni", R, points)
    behind = world + spec.pad_clearance * np.einsum("...ij,nj->...ni", R, outward)
    inside = ((behind[..., 0] >= surface.x_range[0]) & (behind[..., 0] <= surface.x_range[1])
              & (behind[..., 1] >= surface.y_range[0]) & (behind[..., 1] <= surface.y_range[1]))
    below = (behind[..., 2] < surface.z - 1e-6) | (world[..., 2] < surface.z - 1e-3)
    return (inside & below).any(axis=-1)
