"""The simplified two-prismatic-finger gripper for the Stage 2 baseline (handoff Section 4, fallback).

This is NOT the Robotiq 2F-85: the real gripper closes its fingers through a coupled closed-loop
linkage, which DexMachina's Genesis fork cannot simulate (no equality constraints, no tendons). Here
two fingers slide towards each other in a straight line. What is taken from the 2F-85: pad face
22 x 37.5 mm, stroke 85 mm, grip-force limit 235 N, mass about 0.9 kg, pinch point 145 mm from the
mount. Any result obtained with this asset must be reported as "simplified two-finger gripper with
2F-85 pad size, stroke and force limit".

Frame of the base link: z is the approach direction (mount -> pinch point), y the closing direction,
x the pad width. Each finger link's origin is the centre of its pad face, so DexMachina's fingertip
keypoints are the pad centres.
"""
from pathlib import Path

from .candidates import GripperSpec

HAND_NAME = "simple2f_hand"
ASSET_DIR = Path(__file__).resolve().parent.parent / "dexmachina" / "assets" / HAND_NAME
PINCH_DEPTH = 0.145          # m, mount to pad centre (the "pinch" site of the Menagerie 2F-85 model)
PAD_THICKNESS = 0.008        # m
PAD_GAP = 0.0005             # m, half the pad separation when fully closed
BASE_SIZE = (0.060, 0.125, 0.085)   # m, box standing in for the gripper body
BASE_MASS, FINGER_MASS = 0.80, 0.05  # kg; 0.9 kg in total
FINGER_BACK_THICKNESS = 0.008  # m, the finger behind the pad
FINGER_VELOCITY = 0.15       # m / s, the 2F-85's maximum finger speed


def _box_inertia(mass, size):
    x, y, z = size
    return (mass / 12 * (y * y + z * z), mass / 12 * (x * x + z * z), mass / 12 * (x * x + y * y))


def _link(name, mass, com, boxes, color):
    """One link with box geometry used for both visual and collision. ``boxes``: [(size, centre)]."""
    # inertia of the bounding extent of the first (largest) box is a good enough stand-in
    ixx, iyy, izz = _box_inertia(mass, boxes[0][0])
    out = [f'  <link name="{name}">',
           '    <inertial>',
           f'      <origin xyz="{com[0]} {com[1]} {com[2]}" rpy="0 0 0"/>',
           f'      <mass value="{mass}"/>',
           f'      <inertia ixx="{ixx:.6g}" ixy="0" ixz="0" iyy="{iyy:.6g}" iyz="0" izz="{izz:.6g}"/>',
           '    </inertial>']
    for tag in ("visual", "collision"):
        for size, centre in boxes:
            out += [f'    <{tag}>',
                    f'      <origin xyz="{centre[0]} {centre[1]} {centre[2]}" rpy="0 0 0"/>',
                    f'      <geometry><box size="{size[0]} {size[1]} {size[2]}"/></geometry>']
            if tag == "visual":
                out.append(f'      <material name="{name}_color"><color rgba="{color}"/></material>')
            out.append(f'    </{tag}>')
    out.append('  </link>')
    return out


def simple2f_urdf(side, spec=None):
    """URDF text of the gripper without wrist joints, for ``side`` in {"left", "right"}."""
    spec = spec or GripperSpec()
    prefix = "L" if side == "left" else "R"
    base = f"{side}_gripper_base"
    travel = spec.stroke / 2
    finger_length = PINCH_DEPTH + spec.pad_length / 2 - BASE_SIZE[2]     # from the body to the pad tip
    # geometry in the finger frame: origin on the pad face centre, +y pointing away from the other finger
    pad = ((spec.pad_width, PAD_THICKNESS, spec.pad_length), (0, PAD_THICKNESS / 2, 0))
    back = ((spec.pad_width, FINGER_BACK_THICKNESS, finger_length),
            (0, PAD_THICKNESS + FINGER_BACK_THICKNESS / 2, spec.pad_length / 2 - finger_length / 2))
    lines = ['<?xml version="1.0"?>',
             f'<robot name="simple2f_{side}">',
             '  <!-- Simplified two-prismatic-finger gripper. NOT the Robotiq 2F-85 linkage; it only carries',
             '       the 2F-85 pad size, stroke, grip-force limit and mass. See brace_force/gripper_asset.py. -->',
             '  <link name="root"/>',
             '  <joint name="root_joint" type="fixed">',
             '    <origin xyz="0 0 0" rpy="0 0 0"/>',
             '    <parent link="root"/>',
             f'    <child link="{base}"/>',
             '  </joint>']
    lines += _link(base, BASE_MASS, (0, 0, BASE_SIZE[2] / 2), [(BASE_SIZE, (0, 0, BASE_SIZE[2] / 2))], "0.25 0.25 0.28 1")
    for name, joint, yaw, mimic in ((f"{side}_pad_a", f"{prefix}_finger_joint", 0.0, None),
                                    (f"{side}_pad_b", f"{prefix}_finger_mimic_joint", 3.141592653589793,
                                     f"{prefix}_finger_joint")):
        lines += _link(name, FINGER_MASS, (0, PAD_THICKNESS, -0.01), [back, pad], "0.75 0.75 0.78 1")
        sign = 1 if yaw == 0.0 else -1
        lines += [f'  <joint name="{joint}" type="prismatic">',
                  f'    <origin xyz="0 {sign * PAD_GAP} {PINCH_DEPTH}" rpy="0 0 {yaw}"/>',
                  f'    <parent link="{base}"/>',
                  f'    <child link="{name}"/>',
                  '    <axis xyz="0 1 0"/>',
                  f'    <limit lower="0" upper="{travel}" effort="{spec.grip_force}" velocity="{FINGER_VELOCITY}"/>']
        if mimic:
            lines.append(f'    <mimic joint="{mimic}" multiplier="1.0" offset="0.0"/>')
        lines.append('  </joint>')
    lines.append('</robot>')
    return "\n".join(lines) + "\n"


def write_assets(asset_dir=ASSET_DIR):
    """Write the two base URDFs and their 6-DoF-wrist variants (DexMachina's ``add_wrist_dof``)."""
    from dexmachina.hand_proc.add_wrist_dof import add_forearm_dof

    asset_dir = Path(asset_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)
    dofs = ["forearm_tx", "forearm_ty", "forearm_tz", "forearm_roll", "forearm_pitch", "forearm_yaw"][::-1]
    written = []
    for side in ("left", "right"):
        plain = asset_dir / f"simple2f_{side}.urdf"
        plain.write_text(simple2f_urdf(side))
        out = asset_dir / f"simple2f_{side}_6dof.urdf"
        add_forearm_dof(str(plain), str(out), dofs, f"{side}_gripper_base", left_hand=(side == "left"))
        written += [plain, out]
    return written
