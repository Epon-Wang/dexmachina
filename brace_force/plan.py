"""From a contact candidate to a gripper pose and to the joints of DexMachina's floating wrist (Stage 3).

A Stage 1 candidate says where pads press on a part. This module says where the UMI gripper has to be
for its fingers to make those contacts, in the part's frame, and turns a gripper pose trajectory into
the six wrist joint values DexMachina uses as the base of its residual action (``wrist``).

Gripper frame as in ``umi_asset``: z along the fingers, y the closing direction, x the finger width;
finger a on the +y side pushes towards -y. A finger frame sits on its contact face, ``TIP_FROM_END``
behind the finger end; the base origin is ``TIP_REFERENCE_Z`` behind the finger frames.

Two realizations are covered:

* a pinch: the two contact faces on the two pads of a pinch candidate;
* a poke: the closed fingertips pressed onto the pad of a push candidate, fingers along the push.

A push made with one contact face laid flat on the surface is not covered.
"""
from dataclasses import dataclass

import numpy as np

from .umi_asset import CLOSED_JOINT, TIP_FROM_END, TIP_REFERENCE_Z
from .wrist import WRIST_LIMIT, wrist_angles, wrist_rotation, wrist_trajectory  # noqa: F401 (re-exported)



@dataclass
class GraspPose:
    R: np.ndarray       # (3, 3) gripper base orientation in the part frame; columns = width, closing, finger axes
    p: np.ndarray       # (3,) gripper base origin in the part frame, m
    opening: float      # m, separation of the two contact faces
    kind: str           # "pinch" or "poke"

    @property
    def finger_joint(self):
        """Value of each finger joint (0 = fully open, CLOSED_JOINT = faces together)."""
        return CLOSED_JOINT - 0.5 * self.opening


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def pinch_pose(interaction, approach, pad_length):
    """Gripper pose for a pinch candidate.

    Args:
        interaction: a pinch ``Interaction``; finger a goes on its pad 0, finger b on pad 1.
        approach: (3,) direction in which the fingers point, part frame. Only its part perpendicular
            to the closing axis is used.
        pad_length: m, length of the pad along the finger that the candidate was generated with; the
            pad centre lies half of it behind the finger end.
    """
    c0, c1 = interaction.pads[0].center, interaction.pads[1].center
    y = -_unit(interaction.pads[0].normal)           # finger a pushes towards -y, i.e. along pad 0's normal
    z = np.asarray(approach, dtype=float)
    z = _unit(z - (z @ y) * y)
    x = np.cross(y, z)
    frames_mid = 0.5 * (c0 + c1) - (TIP_FROM_END - 0.5 * pad_length) * z
    return GraspPose(R=np.column_stack([x, y, z]), p=frames_mid - TIP_REFERENCE_Z * z, opening=float((c0 - c1) @ y), kind="pinch")


def poke_pose(interaction, width_axis):
    """Gripper pose for a push candidate made with the closed fingertips: fingers along the push.

    Args:
        interaction: a push ``Interaction`` (one pad).
        width_axis: (3,) direction for the gripper's x axis (the finger width), part frame; only its
            part perpendicular to the push is used.
    """
    pad = interaction.pads[0]
    z = _unit(pad.normal)
    x = np.asarray(width_axis, dtype=float)
    x = _unit(x - (x @ z) * z)
    y = np.cross(z, x)
    return GraspPose(R=np.column_stack([x, y, z]), p=pad.center - (TIP_REFERENCE_Z + TIP_FROM_END) * z, opening=0.0, kind="poke")


# ---------------------------------------------------------------- choosing the pair and the approach

def load_candidates(path):
    """Candidates saved by Stage 1 (``candidates.npz``): {"base": {index: Interaction}, "lid": {...}}."""
    from .candidates import Interaction, Pad

    data = np.load(path, allow_pickle=True)
    out = {"base": {}, "lid": {}}
    for key in data.files:
        if not key.endswith("/kind"):
            continue
        part, index = key.split("/")[:2]
        pads = []
        while f"{part}/{index}/pad{len(pads)}/center" in data.files:
            stem = f"{part}/{index}/pad{len(pads)}"
            pads.append(Pad(points=data[f"{stem}/points"], normal=data[f"{stem}/normal"], center=data[f"{stem}/center"]))
        out[part][int(index)] = Interaction(str(data[key]), part, pads, width=float(data[f"{part}/{index}/width"]))
    return out


def ranked_pairs(frames, pairs, feasible, utilization, kinds, window, role):
    """Every candidate pair of a role type, best first: [((base index, lid index), share, force)].

    Args:
        frames: (F,) analysed frame numbers; pairs: (P, 2) candidate indices (base, lid), 0 = no gripper.
        feasible, utilization: (P, F) from the Stage 1 results.
        kinds: {"base": {index: "pinch" | "push"}, "lid": {...}}.
        window: (start, end) frames, end excluded; role: (kind on the base, kind on the lid), "none" allowed.
    ``share`` is the share of the window's analysed frames on which the pair is feasible, ``force`` the
    95th percentile of the grip-force share it uses there. Order: larger share first, then smaller force.
    """
    frames = np.asarray(frames)
    inside = (frames >= window[0]) & (frames < window[1])
    count = max(int(inside.sum()), 1)
    out = []
    for row, (b, l) in enumerate(np.asarray(pairs)):
        if (kinds["base"].get(int(b), "none"), kinds["lid"].get(int(l), "none")) != tuple(role):
            continue
        ok = feasible[row] & inside
        force = float(np.percentile(utilization[row][ok], 95)) if ok.any() else np.inf
        out.append(((int(b), int(l)), int(ok.sum()) / count, force))
    return sorted(out, key=lambda r: (-r[1], r[2]))


def best_fixed_pair(frames, pairs, feasible, utilization, kinds, window, role):
    """The first of ``ranked_pairs``: ((base index, lid index), share), or (None, 0.0) if the role has no pair."""
    ranked = ranked_pairs(frames, pairs, feasible, utilization, kinds, window, role)
    return (ranked[0][0], ranked[0][1]) if ranked else (None, 0.0)


_GRIPPER_BODIES = None


def _gripper_bodies():
    """Points on the convex hulls of the gripper's collision bodies: (base points, finger a points, finger b points).

    Base points are in the base frame, finger points in their finger frames. DexMachina loads the hand
    with convexified collision meshes, so the hulls are what collides in the simulator.
    """
    global _GRIPPER_BODIES
    if _GRIPPER_BODIES is None:
        import xml.etree.ElementTree as ET

        import trimesh
        from scipy.spatial.transform import Rotation

        from .umi_asset import ASSET_DIR, BASE_LINK, FINGER_LINKS

        root = ET.parse(ASSET_DIR / "umi_left.urdf").getroot()
        bodies = []
        for link_name in (BASE_LINK["left"], *FINGER_LINKS["left"]):
            link = next(l for l in root.findall("link") if l.get("name") == link_name)
            points = []
            for collision in link.findall("collision"):
                origin = collision.find("origin")
                R = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy").split()]).as_matrix()
                t = np.array([float(v) for v in origin.get("xyz").split()])
                hull = trimesh.load(ASSET_DIR / collision.find("geometry/mesh").get("filename"), force="mesh").convex_hull
                sampled, _ = trimesh.sample.sample_surface(hull, 150, seed=0)
                points.append(np.vstack([hull.vertices, sampled]) @ R.T + t)
            bodies.append(np.vstack(points))
        _GRIPPER_BODIES = tuple(bodies)
    return _GRIPPER_BODIES


def gripper_points(opening):
    """(n, 3) points on the gripper's collision bodies, in the base frame, for a finger opening (m)."""
    base, finger_a, finger_b = _gripper_bodies()
    q = CLOSED_JOINT - 0.5 * opening
    # finger joint origins of the URDF; the joints slide the fingers towards the mid-plane
    origin_a = np.array([-0.003, 0.041722 - q, 0.139964389])
    origin_b = np.array([-0.003, -0.041722 + q, 0.139964389])
    return np.vstack([base, finger_a + origin_a, finger_b + origin_b])


def _count_inside(mesh, points, depth):
    """Number of points more than ``depth`` inside a mesh."""
    import trimesh

    near = np.all((points > mesh.bounds[0] + depth) & (points < mesh.bounds[1] - depth), axis=1)
    if not near.any():
        return 0
    return int((trimesh.proximity.signed_distance(mesh, points[near]) > depth).sum())


def scored_approaches(interaction, mesh, pad_length, obstacles=(), n_directions=24, depth=0.003):
    """Finger directions for a pinch (part frame), best first: [(direction, points inside, insertion depth)].

    The fingers can come from any direction perpendicular to the closing axis. Each of
    ``n_directions`` is scored by the number of points of the gripper's collision bodies lying more
    than ``depth`` inside the pinched part or an obstacle; fewer is better, and among equals the
    direction along which the pinch is closest to the part's outline (shortest finger insertion).

    Args:
        mesh: surface mesh of the pinched part, part frame; obstacles: further meshes in the same frame.
    """
    from .candidates import _farthest_hit
    from .contacts import tangent_basis

    y = -_unit(interaction.pads[0].normal)
    t1, t2 = tangent_basis(y)
    mid = 0.5 * (interaction.pads[0].center + interaction.pads[1].center)
    scored = []
    for angle in np.linspace(0.0, 2 * np.pi, n_directions, endpoint=False):
        z = np.cos(angle) * t1 + np.sin(angle) * t2
        pose = pinch_pose(interaction, z, pad_length)
        points = pose.p + gripper_points(pose.opening) @ pose.R.T
        inside = _count_inside(mesh, points, depth) + sum(_count_inside(o, points, depth) for o in obstacles)
        insertion = float(_farthest_hit(mesh, mid[None], -z[None])[0])     # from the pinch back out along the fingers
        scored.append((z, inside, round(insertion, 4)))
    return sorted(scored, key=lambda s: (s[1], s[2]))


def choose_approach(interaction, mesh, pad_length, obstacles=(), n_directions=24, depth=0.003):
    """The best of ``scored_approaches``: (direction, number of gripper points inside a solid for it)."""
    direction, inside, _ = scored_approaches(interaction, mesh, pad_length, obstacles, n_directions, depth)[0]
    return direction, inside


# ---------------------------------------------------------------- two grippers must not occupy the same space

_GRIPPER_HULLS = None


def _gripper_hulls():
    """Half-spaces of the gripper's convex collision bodies: [(owner, normals (F, 3), offsets (F,))].

    ``owner`` is "base", "a" or "b"; the hull is given in that body's frame (base frame or finger frame),
    and a point x is inside when ``normals @ x <= offsets`` for every face.
    """
    global _GRIPPER_HULLS
    if _GRIPPER_HULLS is None:
        import xml.etree.ElementTree as ET

        import trimesh
        from scipy.spatial.transform import Rotation

        from .umi_asset import ASSET_DIR, BASE_LINK, FINGER_LINKS

        root = ET.parse(ASSET_DIR / "umi_left.urdf").getroot()
        hulls = []
        for owner, link_name in zip(("base", "a", "b"), (BASE_LINK["left"], *FINGER_LINKS["left"])):
            link = next(l for l in root.findall("link") if l.get("name") == link_name)
            for collision in link.findall("collision"):
                origin = collision.find("origin")
                T = np.eye(4)
                T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy").split()]).as_matrix()
                T[:3, 3] = [float(v) for v in origin.get("xyz").split()]
                hull = trimesh.load(ASSET_DIR / collision.find("geometry/mesh").get("filename"), force="mesh").convex_hull
                hull = hull.copy().apply_transform(T).convex_hull            # outward normals after the transform
                hulls.append((owner, hull.face_normals.copy(), np.einsum("ij,ij->i", hull.face_normals, hull.triangles[:, 0])))
        _GRIPPER_HULLS = hulls
    return _GRIPPER_HULLS


def _points_inside_gripper(points, opening):
    """Number of points (base frame of a gripper) inside one of that gripper's collision bodies."""
    q = CLOSED_JOINT - 0.5 * opening
    shift = {"base": np.zeros(3), "a": np.array([-0.003, 0.041722 - q, 0.139964389]),
             "b": np.array([-0.003, -0.041722 + q, 0.139964389])}
    inside = np.zeros(len(points), dtype=bool)
    for owner, normals, offsets in _gripper_hulls():
        local = points - shift[owner]
        inside |= np.all(local @ normals.T <= offsets + 1e-9, axis=1)
    return int(inside.sum())


def gripper_overlap(T_a, opening_a, T_b, opening_b):
    """How much two grippers occupy the same space: points of each one's bodies inside the other's bodies.

    Args:
        T_a, T_b: (4, 4) poses of the two gripper bases in a common frame; openings in m.
    Returns:
        A count (0 = no point of either gripper is inside the other). It is a screen on sampled surface
        points, not an exact intersection test.
    """
    a_in_b = np.linalg.inv(T_b) @ T_a
    b_in_a = np.linalg.inv(T_a) @ T_b
    points_a = gripper_points(opening_a) @ a_in_b[:3, :3].T + a_in_b[:3, 3]
    points_b = gripper_points(opening_b) @ b_in_a[:3, :3].T + b_in_a[:3, 3]
    return _points_inside_gripper(points_a, opening_b) + _points_inside_gripper(points_b, opening_a)


def pose_series(Rs, ps):
    """(T, 7) poses [position, quaternion (w, x, y, z)] from (T, 3, 3) rotations and (T, 3) positions."""
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(np.asarray(Rs, dtype=float)).as_quat()
    return np.column_stack([np.asarray(ps, dtype=float), xyzw[:, 3], xyzw[:, :3]])


# ---------------------------------------------------------------- approach before the grasp

def with_approach(R_grasp, p_grasp, grasp_opening, R_hand, p_hand, t_contact, n_blend=10, n_insert=6, n_close=4,
                  back_off=0.06, open_width=None):
    """Gripper trajectory that reaches a planned grasp the way the human hand reached the object.

    Without it a reference attached to the part from its first frame starts every episode with the
    gripper already closed on the object, which skips the approach a policy would otherwise have to
    learn. Phases, in frames of the sequence:

    * before ``t_contact - n_insert - n_blend``: follow the gripper pose derived from the human hand
      (``R_hand``, ``p_hand``), fingers open;
    * ``n_blend`` frames: move from that pose to a pre-grasp pose, the grasp backed off by ``back_off``
      along the fingers (orientation by spherical interpolation), fingers open;
    * ``n_insert`` frames: slide along the fingers into the grasp pose, fingers open;
    * from ``t_contact`` (the frame the human hand reached the object): attached to the grasp, the
      fingers closing to ``grasp_opening`` over ``n_close`` frames.

    Args:
        R_grasp, p_grasp: (T, 3, 3), (T, 3) grasp pose of the gripper base in the world, every frame.
        R_hand, p_hand: (T, 3, 3), (T, 3) gripper base pose derived from the human hand.
        grasp_opening: m, finger separation of the grasp; open_width: m, defaults to the stroke.
    Returns:
        R (T, 3, 3), p (T, 3), opening (T,).
    """
    from scipy.spatial.transform import Rotation

    R_grasp, p_grasp = np.asarray(R_grasp, dtype=float), np.asarray(p_grasp, dtype=float)
    R_hand, p_hand = np.asarray(R_hand, dtype=float), np.asarray(p_hand, dtype=float)
    open_width = 2 * CLOSED_JOINT if open_width is None else open_width
    T = len(p_grasp)
    R, p = R_hand.copy(), p_hand.copy()
    opening = np.full(T, open_width)
    p_pre = p_grasp - back_off * R_grasp[:, :, 2]
    t_insert = t_contact - n_insert
    t_blend = t_insert - n_blend
    for t in range(T):
        if t >= t_contact:
            R[t], p[t] = R_grasp[t], p_grasp[t]
            alpha = min((t - t_contact) / n_close, 1.0) if n_close > 0 else 1.0
            opening[t] = open_width + alpha * (grasp_opening - open_width)
        elif t >= t_insert:
            s = (t - t_insert) / n_insert
            R[t], p[t] = R_grasp[t], p_pre[t] + s * (p_grasp[t] - p_pre[t])
        elif t >= t_blend:
            s = (t - t_blend) / n_blend
            relative = Rotation.from_matrix(R_hand[t].T @ R_grasp[t]).as_rotvec()
            R[t] = R_hand[t] @ Rotation.from_rotvec(s * relative).as_matrix()
            p[t] = (1 - s) * p_hand[t] + s * p_pre[t]
    return R, p, opening


def first_contact_frame(joints, parts, start, end, tol=0.01):
    """First frame in [start, end) at which a hand joint is within ``tol`` of (or inside) one of the parts.

    Args:
        joints: (T, J, 3) hand joints in the world.
        parts: [(mesh in the part frame, (T, 4, 4) part frame -> world)].
    Returns:
        The frame, or None if the hand never comes that close.
    """
    import trimesh

    joints = np.asarray(joints, dtype=float)
    for t in range(start, end):
        for mesh, poses in parts:
            local = (joints[t] - poses[t][:3, 3]) @ poses[t][:3, :3]
            if mesh.contains(local).any():
                return t
            _, distance, _ = trimesh.proximity.closest_point(mesh, local)
            if distance.min() < tol:
                return t
    return None
