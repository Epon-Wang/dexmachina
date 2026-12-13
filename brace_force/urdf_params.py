"""Physical parameters of an articulated object, read from its URDF (handoff Section 7.1).

The ARCTIC objects shipped with DexMachina are two links (``bottom`` = base, ``top`` = lid) joined by
one revolute joint. ARCTIC itself provides no physical properties; these values are the nominal point
chosen by DexMachina's authors.
"""
import copy
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ARCTIC_OBJECTS = ("box", "ketchup", "laptop", "mixer", "notebook", "waffleiron")
# What DexMachina's Genesis fork actually simulates for the ARCTIC hinges. Its URDF loader
# (genesis/utils/urdf.py) never reads <dynamics damping friction>; every joint named "rotation" gets
# damping 0.1 and armature 0, and there is no Coulomb friction. Confirmed on the built simulator.
GENESIS_FORK_ARCTIC_HINGE_DAMPING = 0.1    # N m s / rad
GENESIS_FORK_ARCTIC_HINGE_FRICTION = 0.0   # N m
ASSETS_DIR = Path(__file__).resolve().parent.parent / "dexmachina" / "assets"


@dataclass
class LinkParams:
    name: str
    mass: float                 # kg
    com: np.ndarray             # (3,) centre of mass in the link frame, m
    inertia: np.ndarray         # (3, 3) about the CoM, link-frame axes, kg m^2
    collision_meshes: list = field(default_factory=list)  # absolute file paths


@dataclass
class HingeParams:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray          # (3,) joint origin in the parent link frame, m
    origin_rpy: np.ndarray      # (3,) child-frame orientation in the parent frame at angle 0, rad
    axis: np.ndarray            # (3,) unit axis in the joint (child) frame
    damping: float              # N m s / rad
    friction: float             # N m (Coulomb torque)
    lower: float                # rad
    upper: float                # rad


@dataclass
class ObjectModel:
    name: str
    urdf_path: str
    links: dict                 # link name -> LinkParams
    hinge: HingeParams


def _floats(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def _rpy_matrix(rpy):
    # URDF fixed-axis roll, pitch, yaw: R = Rz(yaw) Ry(pitch) Rx(roll)
    return Rotation.from_euler("xyz", rpy).as_matrix()


def load_urdf(path):
    """Parse the links' inertial parameters and the single revolute joint of an object URDF."""
    path = Path(path)
    root = ET.parse(path).getroot()
    links = {}
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin = inertial.find("origin")
        xyz = _floats(origin.get("xyz") if origin is not None else None, [0, 0, 0])
        rpy = _floats(origin.get("rpy") if origin is not None else None, [0, 0, 0])
        i = inertial.find("inertia").attrib
        inertial_frame = np.array([
            [float(i["ixx"]), float(i["ixy"]), float(i["ixz"])],
            [float(i["ixy"]), float(i["iyy"]), float(i["iyz"])],
            [float(i["ixz"]), float(i["iyz"]), float(i["izz"])],
        ])
        R = _rpy_matrix(rpy)
        meshes = []
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is not None:
                meshes.append(str((path.parent / mesh.get("filename")).resolve()))
        links[link.get("name")] = LinkParams(
            name=link.get("name"),
            mass=float(inertial.find("mass").get("value")),
            com=xyz,
            inertia=R @ inertial_frame @ R.T,
            collision_meshes=meshes,
        )

    revolute = [j for j in root.findall("joint") if j.get("type") in ("revolute", "continuous")]
    if len(revolute) != 1:
        raise ValueError(f"{path}: expected exactly one revolute joint, found {len(revolute)}")
    joint = revolute[0]
    origin = joint.find("origin")
    axis = _floats(joint.find("axis").get("xyz"), [1, 0, 0])
    dynamics = joint.find("dynamics")
    limit = joint.find("limit")
    hinge = HingeParams(
        name=joint.get("name"),
        type=joint.get("type"),
        parent=joint.find("parent").get("link"),
        child=joint.find("child").get("link"),
        origin=_floats(origin.get("xyz") if origin is not None else None, [0, 0, 0]),
        origin_rpy=_floats(origin.get("rpy") if origin is not None else None, [0, 0, 0]),
        axis=axis / np.linalg.norm(axis),
        damping=float(dynamics.get("damping", 0.0)) if dynamics is not None else 0.0,
        friction=float(dynamics.get("friction", 0.0)) if dynamics is not None else 0.0,
        lower=float(limit.get("lower", -np.inf)) if limit is not None else -np.inf,
        upper=float(limit.get("upper", np.inf)) if limit is not None else np.inf,
    )
    return ObjectModel(name=root.get("name"), urdf_path=str(path), links=links, hinge=hinge)


def with_simulated_hinge(model):
    """Copy of ``model`` whose hinge resistance is the one DexMachina's simulator applies, instead of
    the values written in the URDF (which the simulator ignores)."""
    out = copy.deepcopy(model)
    out.hinge.damping = GENESIS_FORK_ARCTIC_HINGE_DAMPING
    out.hinge.friction = GENESIS_FORK_ARCTIC_HINGE_FRICTION
    return out


def arctic_urdf_path(name, decomp=True, assets_dir=ASSETS_DIR):
    """``decomp=True`` is the convex-decomposed URDF that DexMachina simulates by default."""
    base = Path(assets_dir) / "arctic" / name
    return base / "decomp" / f"{name}_decomp.urdf" if decomp else base / f"{name}.urdf"


def load_arctic_object(name, decomp=True, assets_dir=ASSETS_DIR):
    return load_urdf(arctic_urdf_path(name, decomp, assets_dir))


def part_mesh_path(name, part, assets_dir=ASSETS_DIR):
    """Watertight surface mesh of one part (``bottom`` or ``top``), in the link frame."""
    base = Path(assets_dir) / "arctic" / name
    for ext in (".obj", ".stl"):
        candidate = base / f"{part}_watertight_tiny{ext}"
        if os.path.exists(candidate):
            return str(candidate)
    raise FileNotFoundError(f"no watertight mesh for {name}/{part} in {base}")
