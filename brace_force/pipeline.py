"""Stage 1: offline force analysis of an ARCTIC clip under two parallel grippers (handoff Section 9).

A *scenario* fixes the protocol and the scene:

* ``strict``  : both parts follow the demonstration (base pose and joint angle).
* ``relaxed`` : only the joint angle follows the demonstration; the base stays at the pose in which
                the object rests on the support at the start of the sequence. (Working definition of
                the handoff's relaxed protocol, Section 8.3; not yet agreed.)
* ``support`` : whether the support surface exists, as a force provider and as an obstacle for pads.

Roles follow the default of Section 8.2: gripper A acts on the base, gripper B on the lid, each with one
interaction (pinch or push) held fixed, or no gripper on that part. Every (base candidate, lid
candidate) pair is checked per frame with the feasibility LP.
"""
import copy
import itertools
import multiprocessing
from dataclasses import dataclass, field

import numpy as np
import trimesh

from .allocation import (
    Body,
    FrameProblem,
    Hinge,
    allocate_least_squares,
    allocate_lp,
    minimum_required_friction,
    robust_allocate,
)
from .arctic_data import ARCTIC_FPS
from .articulated import two_body_requirement
from .candidates import (
    GripperSpec,
    blocked_by_mesh,
    blocked_by_support,
    force_limits,
    interaction_contacts,
    pinch_candidates,
    push_candidates,
)
from .kinematics import axis_angle_matrix
from .support import dexmachina_support, support_contacts
from .urdf_params import _rpy_matrix, part_mesh_path

PART_LINK = {"base": "bottom", "lid": "top"}


@dataclass
class Stage1Config:
    fps: float = ARCTIC_FPS       # frame rate used to turn frames into time
    window: int = 9               # Savitzky-Golay window in frames (0.3 s at 30 FPS)
    stride: int = 3               # analyse every stride-th frame
    n_edges: int = 8              # friction-cone edges
    n_pinch: int = 12             # pinch candidates per part
    n_push: int = 12              # push candidates per part
    n_samples: int = 600          # surface samples used to generate candidates
    seed: int = 0
    spec: GripperSpec = field(default_factory=GripperSpec)
    mu_support: float = 1.0       # nominal object-support friction (Genesis default)
    use_joint_limits: bool = True
    support_rest_tol: float = 0.008   # m, lowest point this close to the support counts as resting
    support_flat_tol: float = 0.005   # m, points this close to the lowest point form the contact region


@dataclass
class Scenario:
    seq: object
    model: object
    protocol: str
    support: bool
    config: Stage1Config
    requirement: object
    frames: np.ndarray            # analysed frame indices
    surface: object
    meshes: dict                  # part -> trimesh.Trimesh in the link frame
    base_candidates: list         # [None, Interaction, ...] for gripper A
    lid_candidates: list          # [None, Interaction, ...] for gripper B
    tau_lo: np.ndarray            # (T,) bounds on the axial joint torque
    tau_hi: np.ndarray
    blocked_base: np.ndarray      # (n_base_candidates, F) pad space occupied by the lid or the support
    blocked_lid: np.ndarray       # (n_lid_candidates, F)
    lid_hits_support: np.ndarray  # (F,) the lid would penetrate the support at this frame

    def part_pose(self, part, t):
        motion = self.requirement.base if part == "base" else self.requirement.lid
        return motion.R[t], motion.origin[t]

    def support_contacts(self, t):
        """Support contacts on both parts at frame ``t`` (empty without a support)."""
        if not self.support:
            return []
        out = []
        for part in ("base", "lid"):
            motion = self.requirement.base if part == "base" else self.requirement.lid
            vertices = motion.origin[t] + self.meshes[part].vertices @ motion.R[t].T
            out += support_contacts(part, vertices, self.surface, motion.origin[t], motion.v_origin[t],
                                    motion.omega[t], rest_tol=self.config.support_rest_tol,
                                    flat_tol=self.config.support_flat_tol)
        return out

    def with_model(self, model):
        """Same scene and candidates, another physical model (for parameter-set vertices)."""
        clone = copy.copy(self)
        clone.model = model
        clone.requirement = two_body_requirement(
            self.requirement.base.origin, self.requirement.base.R, self.requirement.theta, model,
            1.0 / self.config.fps, self.config.window)
        clone.tau_lo, clone.tau_hi = clone.requirement.joint_torque_bounds(
            use_limits=self.config.use_joint_limits)
        return clone


@dataclass
class PairResult:
    pairs: np.ndarray         # (P, 2) indices into base_candidates and lid_candidates
    feasible: np.ndarray      # (P, F)
    utilization: np.ndarray   # (P, F) worst pad force / grip force; nan where blocked, inf where no force works
    blocked: np.ndarray       # (P, F) a pad of the pair has no room at this frame


def load_part_meshes(obj_name):
    return {part: trimesh.load(part_mesh_path(obj_name, link), force="mesh", process=True)
            for part, link in PART_LINK.items()}


def load_collision_meshes(obj_name):
    """The geometry the simulator collides with: per part, the union of its convex pieces, in the link frame.

    DexMachina simulates the ``decomp`` URDFs, whose parts are a few convex pieces each. They fill
    hollows of the surface mesh and miss some of its detail, so a contact that exists on the surface
    mesh need not exist in the simulator. The union is built with pymeshlab.
    """
    import glob

    import pymeshlab

    from .urdf_params import ASSETS_DIR

    out = {}
    for part, link in PART_LINK.items():
        files = sorted(glob.glob(str(ASSETS_DIR / "arctic" / obj_name / "decomp" / f"{link}_watertight_tiny_part*.obj")))
        hulls = [trimesh.load(f, force="mesh").convex_hull for f in files]
        merged = pymeshlab.Mesh(vertex_matrix=np.asarray(hulls[0].vertices, dtype=np.float64),
                                face_matrix=np.asarray(hulls[0].faces, dtype=np.int32))
        for hull in hulls[1:]:
            pair = pymeshlab.MeshSet()
            pair.add_mesh(merged)
            pair.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(hull.vertices, dtype=np.float64),
                                         face_matrix=np.asarray(hull.faces, dtype=np.int32)))
            pair.generate_boolean_union(first_mesh=0, second_mesh=1)
            result = pair.current_mesh()
            merged = pymeshlab.Mesh(vertex_matrix=result.vertex_matrix(), face_matrix=result.face_matrix())
        out[part] = trimesh.Trimesh(merged.vertex_matrix(), merged.face_matrix(), process=True)
    return out


def build_scenario(seq, model, protocol="strict", support=True, config=None, meshes=None):
    config = config or Stage1Config()
    if protocol not in ("strict", "relaxed"):
        raise ValueError(f"unknown protocol {protocol!r}")
    if protocol == "relaxed" and not support:
        raise ValueError("the relaxed protocol rests the base on the support")
    T = seq.num_frames
    base_R, base_pos = seq.base_R(), seq.pos
    if protocol == "relaxed":
        base_R, base_pos = np.tile(base_R[0], (T, 1, 1)), np.tile(base_pos[0], (T, 1))
    requirement = two_body_requirement(base_pos, base_R, seq.theta, model, 1.0 / config.fps, config.window)
    tau_lo, tau_hi = requirement.joint_torque_bounds(use_limits=config.use_joint_limits)
    frames = np.arange(0, T, config.stride)
    surface = dexmachina_support(seq.obj_name, mu=config.mu_support)
    meshes = meshes or load_part_meshes(seq.obj_name)

    spec = config.spec
    candidates = {}
    for part in ("base", "lid"):
        candidates[part] = [None]
        candidates[part] += pinch_candidates(meshes[part], part, spec, config.n_samples, config.n_pinch, config.seed)
        candidates[part] += push_candidates(meshes[part], part, spec, config.n_samples, config.n_push, config.seed)

    # pose of each part expressed in the other part's frame, per analysed frame (depends on the angle only)
    hinge = model.hinge
    lid_in_base = np.tile(np.eye(4), (len(frames), 1, 1))
    lid_in_base[:, :3, :3] = _rpy_matrix(hinge.origin_rpy) @ axis_angle_matrix(hinge.axis, seq.theta[frames])
    lid_in_base[:, :3, 3] = hinge.origin
    base_in_lid = np.linalg.inv(lid_in_base)

    def blocked(part, other_pose):
        other = "lid" if part == "base" else "base"
        motion = requirement.base if part == "base" else requirement.lid
        out = np.zeros((len(candidates[part]), len(frames)), dtype=bool)
        for ci, cand in enumerate(candidates[part]):
            if cand is None:
                continue
            out[ci] = blocked_by_mesh(cand.pads, spec, meshes[other], other_pose)
            if support:
                out[ci] |= blocked_by_support(cand.pads, spec, surface, motion.R[frames], motion.origin[frames])
        return out

    lid_hits = np.zeros(len(frames), dtype=bool)
    if support:
        lid = requirement.lid
        verts = lid.origin[frames][:, None, :] + np.einsum("fij,nj->fni", lid.R[frames], meshes["lid"].vertices)
        inside = ((verts[..., 0] >= surface.x_range[0]) & (verts[..., 0] <= surface.x_range[1])
                  & (verts[..., 1] >= surface.y_range[0]) & (verts[..., 1] <= surface.y_range[1]))
        lid_hits = (inside & (verts[..., 2] < surface.z - 0.005)).any(axis=1)

    return Scenario(seq=seq, model=model, protocol=protocol, support=support, config=config,
                    requirement=requirement, frames=frames, surface=surface, meshes=meshes,
                    base_candidates=candidates["base"], lid_candidates=candidates["lid"],
                    tau_lo=tau_lo, tau_hi=tau_hi, blocked_base=blocked("base", lid_in_base),
                    blocked_lid=blocked("lid", base_in_lid), lid_hits_support=lid_hits)


def frame_problem(scenario, t, contacts, limits):
    """The allocation problem of frame ``t`` for a given contact set."""
    req = scenario.requirement
    return FrameProblem(
        bodies=[Body("base", req.w_base[t], req.base.com[t]), Body("lid", req.w_lid[t], req.lid.com[t])],
        contacts=list(contacts),
        hinge=Hinge("base", "lid", req.hinge_point[t], req.hinge_axis[t],
                    (float(scenario.tau_lo[t]), float(scenario.tau_hi[t]))),
        force_limits=dict(limits),
    )


def pair_contacts(scenario, t, base_idx, lid_idx, support=None):
    """Contacts and force limits of a candidate pair at frame ``t`` (support contacts included)."""
    contacts = list(scenario.support_contacts(t) if support is None else support)
    limits = {}
    for gripper, part, cand in (("A", "base", scenario.base_candidates[base_idx]),
                                ("B", "lid", scenario.lid_candidates[lid_idx])):
        if cand is None:
            continue
        R, origin = scenario.part_pose(part, t)
        contacts += interaction_contacts(cand, R, origin, gripper)
        limits.update(force_limits(cand, gripper))
    return contacts, limits


def pair_blocked(scenario, fi, base_idx, lid_idx):
    return bool(scenario.blocked_base[base_idx, fi] or scenario.blocked_lid[lid_idx, fi]
                or scenario.lid_hits_support[fi])


_WORKER_SCENARIO = None


def _evaluate_frame(fi):
    scenario = _WORKER_SCENARIO
    t = int(scenario.frames[fi])
    support = scenario.support_contacts(t)
    n_base, n_lid = len(scenario.base_candidates), len(scenario.lid_candidates)
    feasible = np.zeros(n_base * n_lid, dtype=bool)
    utilization = np.full(n_base * n_lid, np.nan)
    blocked = np.zeros(n_base * n_lid, dtype=bool)
    for p, (bi, li) in enumerate(itertools.product(range(n_base), range(n_lid))):
        if pair_blocked(scenario, fi, bi, li):
            blocked[p] = True
            continue
        contacts, limits = pair_contacts(scenario, t, bi, li, support)
        result = allocate_lp(frame_problem(scenario, t, contacts, limits), scenario.config.n_edges)
        feasible[p], utilization[p] = result.feasible, result.utilization
    return feasible, utilization, blocked


def evaluate_pairs(scenario, processes=1):
    """Feasibility of every (base candidate, lid candidate) pair at every analysed frame."""
    global _WORKER_SCENARIO
    _WORKER_SCENARIO = scenario
    indices = range(len(scenario.frames))
    if processes > 1:
        with multiprocessing.get_context("fork").Pool(processes) as pool:
            columns = pool.map(_evaluate_frame, indices, chunksize=1)
    else:
        columns = [_evaluate_frame(fi) for fi in indices]
    pairs = np.array(list(itertools.product(range(len(scenario.base_candidates)),
                                            range(len(scenario.lid_candidates)))))
    return PairResult(pairs=pairs,
                      feasible=np.stack([c[0] for c in columns], axis=1),
                      utilization=np.stack([c[1] for c in columns], axis=1),
                      blocked=np.stack([c[2] for c in columns], axis=1))


def pair_timelines(scenario, base_idx, lid_idx, vertex_models=(), robust_kappa=1.0, rho=1e-4,
                   kappa_tol=0.02):
    """Per-frame detail for one fixed candidate pair.

    Returns a dict of (F,) arrays: ``feasible``, ``utilization``, ``kappa_req`` (minimum required
    friction scale with the pads allowed up to the maximum grip force), ``kappa_req_min_grip`` (the same
    with the pads limited to the gripper's minimum grip-force setting), ``ls_accepted`` and
    ``ls_residual`` (EgoCPT-style variant), and, when
    ``vertex_models`` is given, ``robust_feasible`` and ``robust_utilization`` over those vertices with
    friction scaled by ``robust_kappa``. Frames where a pad is blocked are infeasible with nan values.
    """
    F = len(scenario.frames)
    out = {"feasible": np.zeros(F, dtype=bool), "utilization": np.full(F, np.nan),
           "kappa_req": np.full(F, np.nan), "kappa_req_min_grip": np.full(F, np.nan),
           "ls_accepted": np.zeros(F, dtype=bool),
           "ls_residual": np.full(F, np.nan), "robust_feasible": np.zeros(F, dtype=bool),
           "robust_utilization": np.full(F, np.nan), "blocked": np.zeros(F, dtype=bool)}
    vertex_scenarios = [scenario.with_model(m) for m in vertex_models]
    n_edges = scenario.config.n_edges
    spec = scenario.config.spec
    min_grip_utilization = spec.min_grip_force / spec.grip_force
    for fi, t in enumerate(scenario.frames):
        t = int(t)
        if pair_blocked(scenario, fi, base_idx, lid_idx):
            out["blocked"][fi] = True
            continue
        contacts, limits = pair_contacts(scenario, t, base_idx, lid_idx)
        problem = frame_problem(scenario, t, contacts, limits)
        lp = allocate_lp(problem, n_edges)
        out["feasible"][fi], out["utilization"][fi] = lp.feasible, lp.utilization
        out["kappa_req"][fi] = minimum_required_friction(problem, n_edges, tol=kappa_tol)
        out["kappa_req_min_grip"][fi] = minimum_required_friction(
            problem, n_edges, tol=kappa_tol, max_utilization=min_grip_utilization)
        ls = allocate_least_squares(problem, rho=rho, n_edges=n_edges)
        out["ls_accepted"][fi], out["ls_residual"][fi] = ls.feasible, np.linalg.norm(ls.residual)
        if vertex_scenarios:
            robust = robust_allocate([frame_problem(v, t, contacts, limits) for v in vertex_scenarios],
                                     n_edges, kappa=robust_kappa)
            out["robust_feasible"][fi], out["robust_utilization"][fi] = robust.feasible, robust.utilization
    return out


def scaled_model(model, base_scale=1.0, lid_scale=1.0, hinge_friction=None, hinge_damping=None):
    """Copy of ``model`` with part masses scaled (inertia scales with mass: the mass distribution's
    shape is kept) and, optionally, another hinge friction torque / damping."""
    out = copy.deepcopy(model)
    for link, scale in ((model.hinge.parent, base_scale), (model.hinge.child, lid_scale)):
        out.links[link].mass = model.links[link].mass * scale
        out.links[link].inertia = model.links[link].inertia * scale
    if hinge_friction is not None:
        out.hinge.friction = float(hinge_friction)
    if hinge_damping is not None:
        out.hinge.damping = float(hinge_damping)
    return out


def parameter_vertices(model, mass_scales=(0.7, 1.3), hinge_frictions=(0.0, 0.3)):
    """Vertices of a box-shaped parameter set: base mass scale x lid mass scale x hinge friction torque."""
    return [scaled_model(model, b, l, f)
            for b, l, f in itertools.product(mass_scales, mass_scales, hinge_frictions)]
