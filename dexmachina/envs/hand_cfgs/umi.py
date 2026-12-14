"""UMI gripper (BRACE gripper track).

Converted from the MuJoCo Menagerie model umi_gripper (MIT) by brace_force/umi_asset.py: two fingers
on one linear rail, i.e. two prismatic joints with no closed loop. The second finger mirrors the first
through the mimic map below, which stands in for the Menagerie model's tendon.

A parallel gripper holds an object by friction alone. With the simulator's default contact softness
(impedance 0.9 - 0.95) a pinched 1 kg box creeps out of these fingers within about 4 s, so this hand
asks for a contact impedance of 0.99 on every geom of the scene (see base_env.post_scene_build_setup).
Set the environment variable UMI_CONTACT_IMPEDANCE=default to train with DexMachina's default contacts
(used for the control runs), or to a number to try another value.

Finger targets. A finger is position-controlled and its target cannot pass the closed position, so the
grip force on a part of width w is at most kp * w / 2: 2 N per side on a 2 mm wall. Setting
UMI_FINGER_OVERTRAVEL (m, e.g. 0.04 = force limit / kp) lets the target go that far past closed. The
joint itself still stops at closed; the difference becomes grip force, up to the force limit.
"""
import os
from os.path import join
from dexmachina.asset_utils import get_urdf_path

umi_asset_dir = "umi_hand/"
_impedance = os.environ.get("UMI_CONTACT_IMPEDANCE", "0.99")
CONTACT_IMPEDANCE = None if _impedance == "default" else float(_impedance)
FINGER_OVERTRAVEL = float(os.environ.get("UMI_FINGER_OVERTRAVEL", "0.0"))
FINGER_CLOSED = 0.0417        # m, upper limit of the finger joints in the URDF

# finger joints are prismatic: kp in N / m, kv in N s / m, force_range in N
UMI_ACTUATORS = {
    "finger": dict(
        joint_exprs=[r'[LR]_finger.*joint'],
        kp=2000.0,
        kv=40.0,
        force_range=80.0,       # top of the 5 - 80 N gripping-force range of the WSG 50-110
    ),
    "wrist_rot": dict(
        joint_exprs=[r'[LR]_forearm_(roll|pitch|yaw)_link_joint'],
        kp=60.0,
        kv=3.0,
        force_range=100,
    ),
    "wrist_trans": dict(
        joint_exprs=[r'[LR]_forearm_t[xyz]_link_joint'],
        kp=350.0,
        kv=15.0,
        force_range=100,
    ),
}


def _side_cfg(side):
    prefix = "L" if side == "left" else "R"
    return {
        "urdf_path": get_urdf_path(join(umi_asset_dir, f"umi_{side}_6dof.urdf")),
        "wrist_link_name": f"{side}_umi_base",
        # finger a follows the human thumb tip, finger b the index tip (see retarget_config.yaml)
        "kpt_link_names": [f"{side}_umi_finger_a", f"{side}_umi_finger_b"],
        "mimic_joint_map": {f"{prefix}_finger_mimic_joint": (f"{prefix}_finger_joint", 1.0)},
        "actuators": {k: dict(v) for k, v in UMI_ACTUATORS.items()},
        # no self-collision groups: train without --group_collisions
        "collision_groups": {},
        "collision_palm_name": f"{side}_umi_base",
        "contact_impedance": CONTACT_IMPEDANCE,
        # range of the policy's finger targets, if it is to differ from the joint limits
        "joint_limits": {f"{prefix}_{name}": (0.0, FINGER_CLOSED + FINGER_OVERTRAVEL)
                         for name in ("finger_joint", "finger_mimic_joint")} if FINGER_OVERTRAVEL > 0 else {},
    }


UMI_LEFT_CFG = _side_cfg("left")
UMI_RIGHT_CFG = _side_cfg("right")

UMI_CFGs = dict(
    left=UMI_LEFT_CFG,
    right=UMI_RIGHT_CFG,
)
