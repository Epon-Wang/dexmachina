"""Gripper pose from the human hand's own frame (the "tiger's mouth" convention).

A parallel gripper held in the hand sits in the web between thumb and index finger. Its pose follows
from the hand as a whole, not from where the two fingertips happen to be:

* the gripper's fingers (z) point where the hand points: wrist -> middle knuckle;
* the body's upper side (x; the camera side of the UMI gripper) is on the thumb side: little knuckle ->
  index knuckle, made perpendicular to z;
* the closing direction (y = z cross x) is then the palm normal, the direction in which the thumb
  opposes the fingers.

So an upright gripper corresponds to a hand in the handshake pose, and a flat palm-down hand to a
gripper turned on its side. The thumb tip and the index tip only give the pinch point (their midpoint)
and the opening (their distance, up to the stroke).

This replaces the two-vector matching (wrist -> thumb tip, wrist -> index tip), which leaves the roll
about the fingers to the thumb tip's position: it turns the gripper by a quarter turn between an open
hand (thumb beside the index) and a pinch (thumb under it).

Joint order of the processed ARCTIC hands: 0 wrist, 1 index knuckle, 4 middle knuckle, 7 little knuckle,
16 thumb tip, 17 index tip.
"""
import numpy as np
from scipy.signal import savgol_filter

from .umi_asset import CLOSED_JOINT, TIP_REFERENCE_Z

WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE, THUMB_TIP, INDEX_TIP = 0, 1, 4, 7, 16, 17
STROKE = 2 * CLOSED_JOINT


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def gripper_poses_from_hand(joints, smooth=True, window=9, closing="palm_normal"):
    """Gripper orientation, pinch point and opening for a hand trajectory.

    Args:
        joints: (T, 21, 3) hand joints in the world frame, either hand.
        smooth: Savitzky-Golay filter (cubic, ``window`` frames) on the hand's directions, the pinch
            point and the opening before the frame is built.
        closing: "palm_normal" (the convention described above) or "thumb_side": the gripper closes
            across the hand, towards the thumb side, and its upper side is along the palm normal.
    Returns:
        R (T, 3, 3) with columns x (body's upper side), y (closing), z (fingers);
        centre (T, 3), the point midway between the two finger frames; opening (T,) in m.
    """
    joints = np.asarray(joints, dtype=float)
    forward = joints[:, MIDDLE_KNUCKLE] - joints[:, WRIST]
    thumb_side = joints[:, INDEX_KNUCKLE] - joints[:, LITTLE_KNUCKLE]
    centre = 0.5 * (joints[:, THUMB_TIP] + joints[:, INDEX_TIP])
    opening = np.linalg.norm(joints[:, THUMB_TIP] - joints[:, INDEX_TIP], axis=1)
    if smooth and len(joints) >= window:
        forward, thumb_side, centre, opening = (savgol_filter(a, window, 3, axis=0) for a in (forward, thumb_side, centre, opening))
    z = _unit(forward)
    side = _unit(thumb_side - np.sum(thumb_side * z, axis=1, keepdims=True) * z)
    if closing == "palm_normal":
        x, y = side, np.cross(z, side)
    elif closing == "thumb_side":
        x, y = np.cross(side, z), side
    else:
        raise ValueError(f"unknown closing convention {closing!r}")
    return np.stack([x, y, z], axis=2), centre, np.clip(opening, 0.0, STROKE)


def base_positions(R, centre):
    """Gripper base origins (T, 3): ``TIP_REFERENCE_Z`` behind the pinch point along the fingers."""
    return np.asarray(centre) - TIP_REFERENCE_Z * np.asarray(R)[:, :, 2]
