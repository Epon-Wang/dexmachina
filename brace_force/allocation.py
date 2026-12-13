"""Q2: force allocation over a candidate contact set (handoff Section 6.3).

One frame, one or two rigid bodies, at most one revolute joint between them. With ``lambda >= 0`` the
coefficients on the contact force directions (``contacts.contact_force_directions``), the equations are,
for every body ``B`` (six rows each, torque rows about that body's CoM ``c_B``)::

    sum_{contacts on B} lambda_ik [ d_ik ; (p_i - c_B) x d_ik ]  +/-  [ f_h ; (h - c_B) x f_h + tau_h ]  =  w_B

with ``+`` for the hinge's child and ``-`` for its parent, ``tau_h = tau_perp + tau_j a_hat``. Unknowns:
``lambda``, the free hinge reactions ``f_h`` (3) and ``tau_perp`` (2), and the axial joint torque
``tau_j`` within given bounds.

Four variants on the same matrices:

1. ``allocate_least_squares``  EgoCPT-style: regularized least squares plus an acceptance threshold.
2. ``allocate_lp``             exact feasibility; minimizes the worst force utilization.
3. ``minimum_required_friction``  smallest friction scale ``kappa`` for which (2) is feasible.
4. ``robust_allocate``         (2) at every vertex of a parameter set.

Every number in variant 1 (``rho``, the residual threshold, the form of the force cap) is ours:
EgoCPT's paper states the structure of the problem but none of the values.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linprog, lsq_linear

from .contacts import contact_force_directions, tangent_basis, wrench_columns


@dataclass
class Body:
    name: str
    wrench: np.ndarray   # (6,) required [f (N); tau (N m) about ``com``], world frame
    com: np.ndarray      # (3,) world position of the centre of mass, m


@dataclass
class Hinge:
    parent: str
    child: str
    point: np.ndarray    # (3,) a point h on the axis, world, m
    axis: np.ndarray     # (3,) unit axis a_hat, world
    tau_j_bounds: tuple = (0.0, 0.0)   # (lo, hi) N m on the torque of parent on child along a_hat


@dataclass
class FrameProblem:
    bodies: list                       # [Body], one or two
    contacts: list                     # [Contact], world frame
    hinge: Optional[Hinge] = None
    force_limits: dict = field(default_factory=dict)   # group -> max total normal force (N)


@dataclass
class Allocation:
    feasible: bool
    utilization: float            # worst (group normal force / limit); 0 if no group is limited; inf if
                                  # the equations cannot be met at any force
    status: str
    contact_forces: np.ndarray    # (n_contacts, 3) force on the object at each contact, N
    normal_forces: np.ndarray     # (n_contacts,) N
    group_normal_force: dict      # group -> total normal force, N
    hinge_force: np.ndarray       # (3,) force of the parent on the child at the hinge point, N
    hinge_torque: np.ndarray      # (3,) torque of the parent on the child, N m (tau_perp + tau_j a_hat)
    tau_j: float                  # N m
    residual: np.ndarray          # (6 * n_bodies,) left side minus right side of the equations


@dataclass
class RobustAllocation:
    feasible: bool                # feasible at every vertex
    utilization: float            # worst vertex
    per_vertex: list              # [Allocation]


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@dataclass
class _System:
    A_lambda: np.ndarray      # (6 nb, K)
    A_react: np.ndarray       # (6 nb, 6): f_h (3), tau_perp (2), tau_j (1); zero columns without a hinge
    b: np.ndarray             # (6 nb,)
    directions: np.ndarray    # (K, 3)
    column_contact: np.ndarray  # (K,) contact index of each lambda column
    perp: np.ndarray          # (2, 3) unit vectors spanning the plane perpendicular to the hinge axis
    groups: list              # group name of each contact


def _assemble(problem, n_edges, kappa):
    bodies = problem.bodies
    index = {body.name: i for i, body in enumerate(bodies)}
    rows = 6 * len(bodies)
    blocks, directions, column_contact = [], [], []
    for ci, contact in enumerate(problem.contacts):
        dirs = contact_force_directions(contact, n_edges, kappa)
        bi = index[contact.body]
        block = np.zeros((rows, len(dirs)))
        block[6 * bi:6 * bi + 6] = wrench_columns(contact.point, dirs, bodies[bi].com)
        blocks.append(block)
        directions.append(dirs)
        column_contact.extend([ci] * len(dirs))
    A_lambda = np.hstack(blocks) if blocks else np.zeros((rows, 0))
    directions = np.vstack(directions) if directions else np.zeros((0, 3))

    A_react = np.zeros((rows, 6))
    perp = np.zeros((2, 3))
    if problem.hinge is not None:
        hinge = problem.hinge
        axis = np.asarray(hinge.axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        perp = np.array(tangent_basis(axis))
        for sign, name in ((1.0, hinge.child), (-1.0, hinge.parent)):
            bi = index[name]
            lever = np.asarray(hinge.point, dtype=float) - bodies[bi].com
            A_react[6 * bi:6 * bi + 3, 0:3] = sign * np.eye(3)
            A_react[6 * bi + 3:6 * bi + 6, 0:3] = sign * _skew(lever)
            A_react[6 * bi + 3:6 * bi + 6, 3] = sign * perp[0]
            A_react[6 * bi + 3:6 * bi + 6, 4] = sign * perp[1]
            A_react[6 * bi + 3:6 * bi + 6, 5] = sign * axis
    b = np.concatenate([np.asarray(body.wrench, dtype=float) for body in bodies])
    return _System(A_lambda, A_react, b, directions, np.array(column_contact, dtype=int), perp,
                   [c.group for c in problem.contacts])


def _package(problem, system, lam, react, feasible, utilization, status):
    n_contacts = len(problem.contacts)
    contact_forces = np.zeros((n_contacts, 3))
    normal_forces = np.zeros(n_contacts)
    if lam.size:
        np.add.at(contact_forces, system.column_contact, lam[:, None] * system.directions)
        np.add.at(normal_forces, system.column_contact, lam)
    group_normal_force = {}
    for group, normal in zip(system.groups, normal_forces):
        group_normal_force[group] = group_normal_force.get(group, 0.0) + float(normal)
    axis = np.zeros(3) if problem.hinge is None else np.asarray(problem.hinge.axis, dtype=float)
    hinge_torque = react[3] * system.perp[0] + react[4] * system.perp[1] + react[5] * axis
    residual = system.A_lambda @ lam + system.A_react @ react - system.b
    return Allocation(
        feasible=bool(feasible), utilization=float(utilization), status=status,
        contact_forces=contact_forces, normal_forces=normal_forces,
        group_normal_force=group_normal_force, hinge_force=react[0:3].copy(),
        hinge_torque=hinge_torque, tau_j=float(react[5]), residual=residual,
    )


def _limited_groups(problem, system):
    """[(group, limit, boolean mask over lambda columns)] for the groups that have a force limit."""
    out = []
    for group, limit in problem.force_limits.items():
        contact_idx = [i for i, g in enumerate(system.groups) if g == group]
        if not contact_idx or not np.isfinite(limit):
            continue
        out.append((group, float(limit), np.isin(system.column_contact, contact_idx)))
    return out


def _utilization(problem, allocation):
    worst = 0.0
    for group, limit in problem.force_limits.items():
        if group in allocation.group_normal_force and np.isfinite(limit):
            worst = max(worst, allocation.group_normal_force[group] / limit)
    return worst


def allocate_lp(problem, n_edges=8, kappa=1.0, max_utilization=1.0, force_weight=1e-6):
    """Variant 2: exact feasibility by a linear program.

    Minimizes the worst force utilization ``s`` (group normal force over its limit) subject to the
    equations holding exactly; a small weight on the total normal force picks, among equally good
    solutions, one without unnecessary internal forces. Feasible means the equations can be met with
    ``s <= max_utilization``.
    """
    system = _assemble(problem, n_edges, kappa)
    K = system.A_lambda.shape[1]
    has_hinge = problem.hinge is not None
    limited = _limited_groups(problem, system)

    n_var = K + 6 + 1                               # lambda, reactions, s
    cost = np.concatenate([np.full(K, force_weight), np.zeros(6), [1.0]])
    A_eq = np.hstack([system.A_lambda, system.A_react, np.zeros((system.b.size, 1))])
    A_ub = np.zeros((len(limited), n_var))
    for row, (_, limit, mask) in enumerate(limited):
        A_ub[row, :K][mask] = 1.0
        A_ub[row, -1] = -limit
    lo, hi = problem.hinge.tau_j_bounds if has_hinge else (0.0, 0.0)
    free = (None, None) if has_hinge else (0.0, 0.0)
    bounds = ([(0.0, None)] * K + [free] * 5
              + [(None if np.isneginf(lo) else lo, None if np.isposinf(hi) else hi)]
              + [(0.0, None)])
    result = linprog(cost, A_ub=A_ub if limited else None, b_ub=np.zeros(len(limited)) if limited else None,
                     A_eq=A_eq, b_eq=system.b, bounds=bounds, method="highs")
    if result.status != 0:
        nan = np.full(K, np.nan)
        allocation = _package(problem, system, nan, np.full(6, np.nan), False, np.inf, result.message)
        return allocation
    lam = np.clip(result.x[:K], 0.0, None)
    react = result.x[K:K + 6]
    allocation = _package(problem, system, lam, react, True, 0.0, "optimal")
    allocation.utilization = _utilization(problem, allocation)
    allocation.feasible = allocation.utilization <= max_utilization * (1.0 + 1e-9)
    return allocation


def allocate_least_squares(problem, rho=1e-4, n_edges=8, kappa=1.0, residual_tol=None,
                           limit_weight=1e3):
    """Variant 1: EgoCPT-style allocation (structure of their Eq. 3, extended to the hinge reactions).

        min   || A [lambda; reactions] - w ||^2  +  rho || lambda ||^2
        s.t.  lambda >= 0,   group normal force <= limit,   tau_j within its bounds

    The cap is written on the total normal force of each limited group and enforced through a slack
    variable with a heavily weighted equality row. The contact set is accepted when the wrench residual
    norm is at most ``residual_tol`` (default: 1 % of the norm of the required wrench vector) and the
    caps hold. ``rho``, the threshold and the cap form are our choices, not EgoCPT's.
    """
    system = _assemble(problem, n_edges, kappa)
    K = system.A_lambda.shape[1]
    has_hinge = problem.hinge is not None
    limited = _limited_groups(problem, system)
    lo, hi = problem.hinge.tau_j_bounds if has_hinge else (0.0, 0.0)

    # reaction columns that are actual unknowns: 5 free reactions, plus tau_j unless it is fixed
    react_cols = list(range(5)) if has_hinge else []
    b = system.b.copy()
    tau_j_fixed = None
    if has_hinge:
        if lo == hi:
            tau_j_fixed = float(lo)
            b = b - system.A_react[:, 5] * tau_j_fixed
        else:
            react_cols.append(5)
    n_react, n_slack = len(react_cols), len(limited)
    n_var = K + n_react + n_slack

    A = np.zeros((system.b.size + K + n_slack, n_var))
    rhs = np.zeros(A.shape[0])
    A[:system.b.size, :K] = system.A_lambda
    A[:system.b.size, K:K + n_react] = system.A_react[:, react_cols]
    rhs[:system.b.size] = b
    A[system.b.size:system.b.size + K, :K] = np.sqrt(rho) * np.eye(K)
    lower = np.concatenate([np.zeros(K), np.full(n_react, -np.inf), np.zeros(n_slack)])
    upper = np.full(n_var, np.inf)
    if has_hinge and tau_j_fixed is None:
        lower[K + n_react - 1], upper[K + n_react - 1] = lo, hi
    for row, (_, limit, mask) in enumerate(limited):
        r = system.b.size + K + row
        A[r, :K][mask] = limit_weight
        A[r, K + n_react + row] = limit_weight
        rhs[r] = limit_weight * limit
        upper[K + n_react + row] = limit

    solution = _bounded_least_squares(A, rhs, lower, upper)
    lam = np.clip(solution[:K], 0.0, None)
    react = np.zeros(6)
    react[react_cols] = solution[K:K + n_react]
    if tau_j_fixed is not None:
        react[5] = tau_j_fixed
    allocation = _package(problem, system, lam, react, True, 0.0, "least_squares")
    allocation.utilization = _utilization(problem, allocation)
    if residual_tol is None:
        residual_tol = 1e-2 * np.linalg.norm(system.b)
    allocation.feasible = (np.linalg.norm(allocation.residual) <= residual_tol
                           and allocation.utilization <= 1.0 + 1e-3)
    return allocation


def _bounded_least_squares(A, rhs, lower, upper):
    """``min ||A x - rhs||`` subject to ``lower <= x <= upper``.

    BVLS (an exact active-set method) is tried first; on some rank-deficient problems scipy's
    implementation divides by zero and returns NaN, in which case the trust-region solver is used.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        x = lsq_linear(A, rhs, bounds=(lower, upper), method="bvls").x if A.shape[1] <= A.shape[0] else None
    if x is None or not np.isfinite(x).all():
        x = lsq_linear(A, rhs, bounds=(lower, upper), method="trf", tol=1e-12).x
    return x


def minimum_required_friction(problem, n_edges=8, kappa_max=8.0, tol=1e-2, max_utilization=1.0):
    """Variant 3: smallest scale ``kappa`` on the nominal friction coefficients of the sticking contacts
    for which ``allocate_lp`` is feasible.

    Feasibility is monotone in ``kappa`` (a larger cone contains a smaller one), so bisection applies.
    Returns 0.0 when the loads are carried by contact normals alone, ``inf`` when even ``kappa_max``
    is not enough, otherwise a value within ``tol`` above the true threshold.
    """
    def feasible(kappa):
        return allocate_lp(problem, n_edges, kappa, max_utilization).feasible

    if feasible(0.0):
        return 0.0
    if not feasible(kappa_max):
        return np.inf
    lo, hi = 0.0, kappa_max
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    return hi


def robust_allocate(vertex_problems, n_edges=8, kappa=1.0, max_utilization=1.0):
    """Variant 4: require feasibility at every vertex of the parameter set.

    ``vertex_problems`` holds one ``FrameProblem`` per vertex (same contacts, different required
    wrenches / CoM / joint-torque bounds). ``kappa`` sets the helper friction to its lower bound.

    Why vertices suffice: with torques taken about a fixed geometric point the required wrench is
    affine in the inertial parameters (mass, first moment, inertia about that point), and the set of
    wrenches a contact set can supply is convex, so a convex combination of vertex solutions solves any
    parameter value in the hull. The check is per frame and assumes contact forces may adapt to the
    actual parameter value.
    """
    per_vertex = [allocate_lp(p, n_edges, kappa, max_utilization) for p in vertex_problems]
    return RobustAllocation(
        feasible=all(a.feasible for a in per_vertex),
        utilization=max((a.utilization for a in per_vertex), default=0.0),
        per_vertex=per_vertex,
    )
