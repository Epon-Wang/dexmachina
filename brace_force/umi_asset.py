"""UMI gripper for DexMachina, converted from the MuJoCo Menagerie model ``umi_gripper``.

Source: ``mujoco_menagerie/umi_gripper`` (MIT, Columbia Artificial Intelligence and Robotics Lab),
itself derived from the public CAD of the Universal Manipulation Interface gripper. The meshes are
used unchanged. The gripper is two fingers on one linear rail: two prismatic joints, no closed loop,
so DexMachina's simulator represents it as it is. The second finger mirrors the first through the
joint coupling (``mimic``), which stands in for the Menagerie model's tendon.

What this conversion changes:

* the six floating-base joints of the Menagerie model are dropped (DexMachina adds its own wrist);
* the base link frame is re-oriented to this project's convention: z along the fingers (approach),
  y the closing direction, x the finger width, finger ``a`` on +y; its origin is ``BASE_ORIGIN_Z`` in
  front of the Menagerie root origin, so that the fingertip reference is 140 mm from the origin (the
  wrist-to-fingertip distance used for thumb-index retargeting);
* the finger link frames sit on the contact faces, ``TIP_FROM_END`` behind the finger ends;
* the joint range ends where the fingers meet (the Menagerie range lets them pass through each other);
* cosmetic geometry (screws, ArUco stickers) is left out; rail and mirrors are kept as visuals.

What the simulation does not model: the fingers are 3D-printed TPU and deform on the real gripper,
here they are rigid; link masses are recomputed from the geometry by DexMachina's loader, not taken
from the Menagerie model. The Menagerie model is the handheld UMI gripper (with its camera body).

    python -m brace_force.umi_asset --menagerie <path to mujoco_menagerie/umi_gripper>
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HAND_NAME = "umi_hand"
ASSET_DIR = Path(__file__).resolve().parent.parent / "dexmachina" / "assets" / HAND_NAME
BASE_ORIGIN_Z = 0.04          # m, base link origin in front of the Menagerie root origin, along the fingers
TIP_FROM_END = 0.0213         # m, fingertip reference behind the end of the finger
TIP_REFERENCE_Z = 0.14        # m, fingertip reference in the base frame (0.2013 - TIP_FROM_END - BASE_ORIGIN_Z)
CLOSED_JOINT = 0.0417         # m, joint value at which the two fingers meet (half of the 83.4 mm opening)
FACE_WIDTH = 0.0258           # m, width of a finger's flat contact face (measured on the mesh)
FINGER_LENGTH = 0.1234        # m, length of that face, finger root to finger end (measured on the mesh)
# N, grip-force limit per finger. The Menagerie model gives none. 80 N is the top of the gripping-force
# range (5 - 80 N) Weiss Robotics lists for the WSG 50-110; the UMI paper deploys on a "Schunk WSG-50".
FINGER_EFFORT = 80.0
FINGER_VELOCITY = 0.2         # m / s per finger
# rotation taking base-frame coordinates to Menagerie-root coordinates: x_B = -y_root, y_B = x_root
ROOT_FROM_BASE = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
FINGER_LINKS = {side: (f"{side}_umi_finger_a", f"{side}_umi_finger_b") for side in ("left", "right")}
BASE_LINK = {side: f"{side}_umi_base" for side in ("left", "right")}


def _vec(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def _matrix(quat_wxyz):
    q = np.asarray(quat_wxyz, dtype=float)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _fmt(v):
    return " ".join(f"{float(x):.9g}" for x in v)


def _origin(R, p):
    return f'<origin xyz="{_fmt(p)}" rpy="{_fmt(Rotation.from_matrix(R).as_euler("xyz"))}"/>'


def _body_geometry(body, R_body):
    """Meshes and boxes of one MJCF body as [(kind, name or size, R, p, collides, rgba)], poses in the root frame."""
    out, seen = [], {}
    for geom in body.findall("geom"):
        cls = geom.get("class", "")
        R = R_body @ _matrix(_vec(geom.get("quat"), [1, 0, 0, 0]))
        p = R_body @ _vec(geom.get("pos"), [0, 0, 0])
        if geom.get("mesh"):
            key = (geom.get("mesh"), tuple(np.round(p, 6)))
            if key in seen:                              # the same mesh listed as visual and as collision
                seen[key][4] = seen[key][4] or cls == "collision"
                continue
            entry = ["mesh", geom.get("mesh"), R, p, cls == "collision", "0.92 0.68 0.24 1" if geom.get("mesh").endswith("finger") else "0.9 0.9 0.9 1"]
            if geom.get("mesh") == "gopro":
                entry[5] = "0.15 0.15 0.15 1"
            seen[key] = entry
            out.append(entry)
        elif geom.get("type") == "box" and cls == "visual":   # rail, rail blocks, mirrors
            out.append(["box", 2 * _vec(geom.get("size"), [0, 0, 0]), R, p, False,
                        "0.05 0.05 0.05 1" if "mirror" in geom.get("name", "") else "0.6 0.6 0.6 1"])
    return out


def _link_xml(name, mass, geometry, shift):
    """URDF link from root-frame geometry; ``shift`` is the link origin in the root frame."""
    lines = [f'  <link name="{name}">',
             f'    <inertial><origin xyz="0 0 0" rpy="0 0 0"/><mass value="{mass:.6g}"/>'
             '<inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>']
    for kind, what, R, p, collides, rgba in geometry:
        origin = _origin(ROOT_FROM_BASE.T @ R, ROOT_FROM_BASE.T @ (p - shift))
        shape = (f'<geometry><mesh filename="meshes/{what}.stl"/></geometry>' if kind == "mesh"
                 else f'<geometry><box size="{_fmt(what)}"/></geometry>')
        lines.append(f'    <visual>{origin}{shape}<material name="{name}_{len(lines)}"><color rgba="{rgba}"/></material></visual>')
        if collides:
            lines.append(f"    <collision>{origin}{shape}</collision>")
    lines.append("  </link>")
    return lines


def build_urdf(menagerie_xml, side, asset_dir=None):
    """URDF text (no wrist joints) of the UMI gripper for hand ``side`` in {"left", "right"}."""
    import trimesh

    menagerie_xml = Path(menagerie_xml)
    mesh_dir = menagerie_xml.parent / "assets"
    world = ET.parse(menagerie_xml).getroot().find("worldbody")
    root = world.find("body")
    fingers = {b.get("name"): b for b in root.findall("body")}
    P = "L" if side == "left" else "R"
    base_origin = np.array([0.0, 0.0, BASE_ORIGIN_Z])                       # in the Menagerie root frame

    lines = ['<?xml version="1.0"?>', f'<robot name="umi_{side}">',
             "  <!-- UMI gripper, converted from mujoco_menagerie/umi_gripper (MIT) by brace_force/umi_asset.py.",
             "       Base frame: z along the fingers, y closing direction, x finger width; finger a on +y. -->",
             '  <link name="root"/>',
             '  <joint name="root_joint" type="fixed"><origin xyz="0 0 0" rpy="0 0 0"/><parent link="root"/>'
             f'<child link="{BASE_LINK[side]}"/></joint>']
    lines += _link_xml(BASE_LINK[side], 1.0, _body_geometry(root, np.eye(3)), base_origin)

    # finger a is the Menagerie right finger (+x of its root, i.e. +y here), finger b the left one
    for letter, body_name, joint, direction, mimic in (("a", "right_finger_holder", f"{P}_finger_joint", -1.0, None),
                                                       ("b", "left_finger_holder", f"{P}_finger_mimic_joint", 1.0, f"{P}_finger_joint")):
        body = fingers[body_name]
        R_body = _matrix(_vec(body.get("quat"), [1, 0, 0, 0]))
        geometry = _body_geometry(body, R_body)
        finger = next(g for g in geometry if g[0] == "mesh" and g[1].endswith("_finger"))
        verts = trimesh.load(mesh_dir / f"{finger[1]}.stl", force="mesh").vertices @ finger[2].T + finger[3]   # root frame
        face_x = verts[:, 0].min() if letter == "a" else verts[:, 0].max()       # the face that meets the other finger
        reference = np.array([face_x, 0.5 * (verts[:, 1].min() + verts[:, 1].max()), verts[:, 2].max() - TIP_FROM_END])
        link = FINGER_LINKS[side][0 if letter == "a" else 1]
        lines += _link_xml(link, float(body.find("inertial").get("mass")), geometry, reference)
        lines += [f'  <joint name="{joint}" type="prismatic">',
                  f'    <origin xyz="{_fmt(ROOT_FROM_BASE.T @ (reference - base_origin))}" rpy="0 0 0"/>',
                  f'    <parent link="{BASE_LINK[side]}"/><child link="{link}"/>',
                  f'    <axis xyz="0 {direction:g} 0"/>',
                  f'    <limit lower="0" upper="{CLOSED_JOINT}" effort="{FINGER_EFFORT}" velocity="{FINGER_VELOCITY}"/>']
        if mimic:
            lines.append(f'    <mimic joint="{mimic}" multiplier="1.0" offset="0.0"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def retarget_config():
    """Text of retarget_config.yaml: thumb tip -> finger a, index tip -> finger b, vectors from the wrist."""
    lines = ["# Thumb-index retargeting for the UMI gripper (BRACE gripper track).",
             "# Finger a follows the human thumb tip (MANO joint 16), finger b the index tip (joint 17); vectors are",
             "# taken from the wrist (joint 0), as for the other hands. The mimic finger joint is not listed: it",
             "# follows the first through the <mimic> tag in the URDF. Written by brace_force/umi_asset.py.",
             "low_pass_alpha: 0.6", "scaling_factor: 1.0"]
    for side in ("left", "right"):
        P = "L" if side == "left" else "R"
        joints = [f"{P}_finger_joint"] + [f"{P}_forearm_{d}_link_joint" for d in ("tx", "ty", "tz", "roll", "pitch", "yaw")]
        lines += [f"{side}:", f"  urdf_path: umi_{side}_6dof.urdf", f'  target_origin_link: "{BASE_LINK[side]}"',
                  "  human_origin_idx: 0", f"  target_finger_links: {list(FINGER_LINKS[side])}",
                  "  human_finger_idxs: [16, 17]", f"  target_joint_names: {joints}", f'  wrist_body: "{BASE_LINK[side]}"', ""]
    return "\n".join(lines)


def write_assets(menagerie_dir, asset_dir=ASSET_DIR):
    """Write the URDFs (plain and with DexMachina's 6-DoF wrist), copy the meshes and the licence."""
    from dexmachina.hand_proc.add_wrist_dof import add_forearm_dof

    menagerie_dir, asset_dir = Path(menagerie_dir), Path(asset_dir)
    (asset_dir / "meshes").mkdir(parents=True, exist_ok=True)
    for stl in sorted((menagerie_dir / "assets").glob("*.stl")):
        shutil.copy(stl, asset_dir / "meshes" / stl.name)
    shutil.copy(menagerie_dir / "LICENSE", asset_dir / "LICENSE_menagerie_umi_gripper")
    dofs = ["forearm_tx", "forearm_ty", "forearm_tz", "forearm_roll", "forearm_pitch", "forearm_yaw"][::-1]
    (asset_dir / "retarget_config.yaml").write_text(retarget_config())
    written = [asset_dir / "retarget_config.yaml"]
    for side in ("left", "right"):
        plain = asset_dir / f"umi_{side}.urdf"
        plain.write_text(build_urdf(menagerie_dir / "umi_gripper.xml", side))
        out = asset_dir / f"umi_{side}_6dof.urdf"
        add_forearm_dof(str(plain), str(out), dofs, BASE_LINK[side], left_hand=(side == "left"))
        written += [plain, out]
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--menagerie", required=True, help="path to mujoco_menagerie/umi_gripper")
    for path in write_assets(parser.parse_args().menagerie):
        print(path)
