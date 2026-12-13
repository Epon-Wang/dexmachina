"""Processed ARCTIC sequences as shipped in ``dexmachina/assets/arctic/processed``.

Each ``.npy`` file is a pickled dict of numpy arrays. Object state per frame: ``obj_trans`` (world
position of the base link origin, m), ``obj_quat`` (base orientation, (w, x, y, z)) and ``obj_arti``
(joint angle, rad). ARCTIC provides no physical properties and no forces.

Frame rate: the ARCTIC paper states 30 FPS for the RGB cameras and an average sequence length of 698
frames for 23.3 s; it does not state the rate of the released arrays separately. 30 FPS is therefore an
assumption, although a well supported one. Note that DexMachina advances one demo frame per simulation
step of 1/60 s, i.e. it replays the clips at twice this speed.
"""
import glob
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .kinematics import quat_wxyz_to_matrix
from .urdf_params import ASSETS_DIR

ARCTIC_FPS = 30.0          # assumed frame rate of the processed sequences
DEXMACHINA_SIM_FPS = 60.0  # demo frames per second of simulated time in DexMachina's environment
STANDARD_GRAVITY = 9.81


@dataclass
class ArcticSequence:
    obj_name: str
    subject: str
    clip: str
    pos: np.ndarray       # (T, 3) base link origin, world, m
    quat: np.ndarray      # (T, 4) base orientation (w, x, y, z)
    theta: np.ndarray     # (T,) joint angle, rad
    world_coord: dict     # hand joints and hand-object contact approximations (world frame)

    @property
    def num_frames(self):
        return self.theta.shape[0]

    @property
    def name(self):
        return f"{self.obj_name}_use_{self.clip}"

    def base_R(self):
        """(T, 3, 3) base link frame -> world."""
        return quat_wxyz_to_matrix(self.quat)

    def slice(self, start, end):
        world = {k: (v[start:end] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == self.num_frames else v)
                 for k, v in self.world_coord.items()}
        return ArcticSequence(self.obj_name, self.subject, self.clip, self.pos[start:end],
                              self.quat[start:end], self.theta[start:end], world)


def processed_dir(assets_dir=ASSETS_DIR):
    return Path(assets_dir) / "arctic" / "processed"


def list_sequences(assets_dir=ASSETS_DIR):
    """Sorted [(subject, object name, clip)] of every processed sequence."""
    out = []
    for path in sorted(glob.glob(str(processed_dir(assets_dir) / "s*" / "*_use_*.npy"))):
        subject = os.path.basename(os.path.dirname(path))
        obj_name, clip = os.path.basename(path)[:-len(".npy")].split("_use_")
        out.append((subject, obj_name, clip))
    return out


def load_sequence(obj_name, subject="s01", clip="01", assets_dir=ASSETS_DIR):
    path = processed_dir(assets_dir) / subject / f"{obj_name}_use_{clip}.npy"
    data = np.load(path, allow_pickle=True).item()
    params = data["params"]
    return ArcticSequence(
        obj_name=obj_name, subject=subject, clip=clip,
        pos=np.asarray(params["obj_trans"], dtype=np.float64),
        quat=np.asarray(params["obj_quat"], dtype=np.float64),
        theta=np.asarray(params["obj_arti"], dtype=np.float64).reshape(-1),
        world_coord=data["world_coord"],
    )


def parse_clip(clip):
    """DexMachina's clip string ``obj-start-end[-subject-uclip]`` -> (obj, start, end, subject, clip)."""
    vals = clip.split("-")
    if len(vals) == 3:
        vals += ["s01", "u01"]
    if len(vals) != 5:
        raise ValueError("clip should look like obj-start-end or obj-start-end-subject-uclip")
    return vals[0], int(vals[1]), int(vals[2]), vals[3], vals[4].replace("u", "")


def inertial_ratio(seq, window, fps=ARCTIC_FPS, polyorder=3):
    """``|a| / g`` of the object origin per frame (handoff Section 7.2, script ``inertial_ratio.py``).

    ``window`` is the Savitzky-Golay window in frames. Origin, not CoM, acceleration.
    """
    acc = savgol_filter(seq.pos, window, polyorder, deriv=2, delta=1.0 / fps, axis=0)
    return np.linalg.norm(acc, axis=1) / STANDARD_GRAVITY


def hand_part_touch(seq):
    """Per frame, which part each human hand is near: {side: (touches part 1, touches part 2)}.

    Uses the contact approximation stored with the sequence (MANO mesh within the stored threshold of
    the object; last column of ``contacts.<side>`` is the part id, 1 or 2). Proximity, not force.
    """
    touch = {}
    for side in ("left", "right"):
        contacts = np.asarray(seq.world_coord[f"contacts.{side}"])
        valid = np.asarray(seq.world_coord[f"valid_contacts.{side}"]).astype(bool)
        part = np.round(contacts[..., 3]).astype(int)
        touch[side] = (((part == 1) & valid).any(axis=1), ((part == 2) & valid).any(axis=1))
    return touch


def one_hand_on_both_parts(seq):
    """Share of frames in which one hand touches both parts at once (handoff Section 7.3)."""
    touch = hand_part_touch(seq)
    (la, lb), (ra, rb) = touch["left"], touch["right"]
    return float(np.mean((la & lb) | (ra & rb)))
