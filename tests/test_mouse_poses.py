"""Tests of the pose module that need no course data (a simple stand-in body)."""
import pathlib
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mouse_poses import BODY, HIND, MousePoser, pose_quality

NODES = dict(head=[0, 28, 26], nose_tip=[0, 18, 39], left_ear_tip=[12, 33, 22], right_ear_tip=[-12, 33, 22], tail_root=[0, 15.6, -25],
             tail_tip=[0, 9.5, -40], left_front_paw=[9, 0, 20], right_front_paw=[-9, 0, 20], left_hind_paw=[8, 0, -5], right_hind_paw=[-8, 0, -5])
NODES = {k: np.array(v, float) for k, v in NODES.items()}
m = trimesh.creation.icosphere(subdivisions=3)
V0, F = np.array(m.vertices * [12, 16, 38] + [0, 16, 0]), np.array(m.faces)
TO_WORLD = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])


def rearing(angle):
    """Turn the body keypoints about the tail root, like the simulator."""
    kp = {k: TO_WORLD @ v for k, v in NODES.items()}
    a, r = np.radians(angle), kp["tail_root"].copy()
    Q = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    for k in BODY:
        kp[k] = r + Q @ (kp[k] - r)
    return kp


def test_rest_pose_is_unchanged():
    V = MousePoser(V0, F, NODES).pose({k: TO_WORLD @ v for k, v in NODES.items()})
    assert pose_quality(V, V0, F)["stretch_median"] < 0.03


def test_rearing_bends_without_sinking_or_collapsing():
    p = MousePoser(V0, F, NODES)
    q = pose_quality(p.pose(rearing(70)), V0, F)
    assert q["lowest_z"] >= 0 and 0.9 < q["volume_ratio"] < 1.1
    assert q["nonrigid"] > pose_quality(p.pose(rearing(0)), V0, F)["nonrigid"]


def test_pitch_is_measured_from_keypoints():
    p = MousePoser(V0, F, NODES)
    assert abs(p.pitch(rearing(40)) - p.pitch0 - 40) < 1e-6
