"""Run with: pytest tests   (uses simple shapes, no course data needed)"""
import pathlib
import sys

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import htcv_lib as H

CAM = dict(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480, R=np.eye(3), t=np.array([0, 0, 10.0]))


@pytest.fixture
def blob():
    """Asymmetric closed mesh, so that the correct match is unique."""
    m = trimesh.creation.icosphere(subdivisions=3)
    V = m.vertices * [1.0, 1.4, 2.2]
    V = V + 0.5 * np.exp(-((V - [0.5, 1.0, 1.0]) ** 2).sum(1))[:, None] * [1, 0.6, 0.2]
    return np.array(V), np.array(m.faces)


def test_projection_centre():
    u, v, z = H.project(np.zeros((1, 3)), CAM)
    assert (u[0], v[0], z[0]) == (320, 240, 10)


def test_visibility_hides_far_point():
    V = np.array([[0, 0, 0], [0, 0, 5.0], [2.0, 0, 5.0]])
    assert H.visible_mask(V, CAM, 2, 1.0).tolist() == [True, False, True]


def test_observe_keeps_true_indices(blob):
    V, F = blob
    o = H.observe(V, slice(0, len(V)), F, [CAM], [0], 0.3, np.random.default_rng(0))
    assert np.array_equal(o["V"], V[o["idx"]])
    assert o["F"].max() < len(o["V"]) and 0 < o["coverage"] < 1


def test_icp_recovers_rigid_motion(blob):
    V, F = blob
    R = (Rotation.from_euler("z", 70, degrees=True) * Rotation.from_euler("x", 90, degrees=True)).as_matrix()
    pred, rms = H.icp_match(V, V @ R.T + [3, -2, 1])
    assert rms < 1e-6 and (pred == np.arange(len(V))).mean() > 0.99


@pytest.mark.parametrize("mode", ["lbo", "hyb"])
def test_functional_map_ignores_vertex_order(blob, mode):
    """Shuffled vertices must still match: no information leaks through the index."""
    V, F = blob
    perm = np.random.default_rng(1).permutation(len(V))
    inv = np.argsort(perm)
    pred = H.match_fm(H.make_bases(V, F), H.make_bases(V[perm], inv[F]), mode)
    assert np.linalg.norm(V[pred] - V[perm], axis=1).mean() < 0.1 * np.sqrt(H.face_areas(V, F).sum())
