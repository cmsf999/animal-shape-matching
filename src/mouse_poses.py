"""Shape-preserving mouse poses for the synthetic gold standard (HTCV Topic 1).

Replaces the thin-plate-spline deformation of notebook v3 (Section 3). The
template is bent with ARAP ("as-rigid-as-possible", Sorkine & Alexa 2007): each
small surface patch may rotate but should not stretch. Vertex order never
changes, so vertex i is still the same body point in every pose.

Three deliberate changes to the simulator's rearing keypoints:
  1. Body angle: the simulator tips the body to about 85 degrees while the hind
     paws stay in place. The legs cannot reach that far without stretching, so
     the rearing angle is rescaled to peak at `max_pitch` (default 60).
  2. Tail: when the animal rears, the tail keeps its shape and stays level behind
     it instead of rotating with the body through the floor.
  3. Keypoints are soft targets, so the mesh does not pass exactly through them.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

BODY = ["head", "nose_tip", "left_ear_tip", "right_ear_tip", "tail_root", "tail_tip", "left_front_paw", "right_front_paw"]
HIND = ["left_hind_paw", "right_hind_paw"]
W_WALK = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.03, 0.03]             # pull towards each BODY keypoint
W_REAR = [0.05, 0.05, 0.05, 0.05, 0.02, 0.1, 0.003, 0.003]      # weak: the surface decides
SIM_MAX_PITCH = 85.0                                            # peak body angle in mouse_sim2.py


def load_nodes(path):
    """Keypoints of the template (mesh axes: x = left, y = up, z = forward)."""
    nodes = {}
    for line in open(path):
        if line.upper().startswith("[EDGES]"):
            break
        p = line.split()
        if len(p) == 4:
            nodes[p[0]] = np.array(p[1:], float)
    return nodes


class MousePoser:
    def __init__(self, V0, F, nodes, max_pitch=60.0):
        self.V0, self.F, self.nodes, self.max_pitch = V0, F, nodes, max_pitch
        n = self.n = len(V0)
        # cotangent weights
        rows, cols, val = [], [], []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            e1, e2 = V0[F[:, a]] - V0[F[:, c]], V0[F[:, b]] - V0[F[:, c]]
            cot = (e1 * e2).sum(1) / np.linalg.norm(np.cross(e1, e2), axis=1)
            rows += [F[:, a], F[:, b]]; cols += [F[:, b], F[:, a]]; val += [cot / 2, cot / 2]
        W = sp.coo_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr()
        W.data = np.maximum(W.data, 1e-3)
        L, W = sp.diags(np.asarray(W.sum(1)).ravel()) - W, W.tocoo()
        self.i, self.j = W.row, W.col
        self.edge = V0[W.row] - V0[W.col]
        self.gather = sp.csr_matrix((W.data, (W.row, np.arange(W.nnz))), (n, W.nnz))
        # handles: one vertex per body keypoint, all vertices of both hind feet
        kd = cKDTree(V0)
        self.feet = []
        for k in HIND:
            p = nodes[k]
            near = np.linalg.norm((V0 - p)[:, [0, 2]], axis=1) < 9
            self.feet.append(np.flatnonzero(near & (V0[:, 1] < 3) & (V0[:, 2] < 8) & (np.sign(V0[:, 0]) == np.sign(p[0]))))
        self.tail = np.flatnonzero(V0[:, 2] < 0.7 * nodes["tail_root"][2] + 0.3 * nodes["tail_tip"][2])      # all but the tail's base
        self.handles = np.concatenate([[kd.query(nodes[k])[1] for k in BODY], *self.feet, self.tail]).astype(int)
        self.systems = {}
        for name, wb, w_tail in (("walk", W_WALK, 0), ("rear", W_REAR, 0.05)):
            w = np.concatenate([wb, np.ones(sum(map(len, self.feet))), np.full(len(self.tail), w_tail)])
            H = sp.csr_matrix((w, (self.handles, np.arange(len(w)))), (n, len(w)))
            A = L + sp.diags(np.asarray(H.sum(1)).ravel())
            self.systems[name] = (H, spla.factorized(A.tocsc()))
        d = nodes["head"] - nodes["tail_root"]
        self.pitch0 = np.degrees(np.arcsin(d[1] / np.linalg.norm(d)))

    def pitch(self, kp):
        """Simulator body angle above the horizontal, in degrees."""
        d = kp["head"] - kp["tail_root"]
        return np.degrees(np.arcsin(d[2] / np.linalg.norm(d)))

    def _targets(self, kp):
        """Adjusted keypoints, mesh-to-world rotation, and whether the animal rears."""
        kp = {k: np.array(v, float) for k, v in kp.items()}
        root, pitch = kp["tail_root"], self.pitch(kp)
        left = (kp["left_ear_tip"] - kp["right_ear_tip"]) * [1, 1, 0]
        left /= np.linalg.norm(left)
        R = np.column_stack([left, [0, 0, 1], np.cross(left, [0, 0, 1])])
        rear = pitch > self.pitch0 + 1
        if rear:
            new = self.pitch0 + (pitch - self.pitch0) * (self.max_pitch - self.pitch0) / (SIM_MAX_PITCH - self.pitch0)
            Q = Rotation.from_rotvec(np.radians(pitch - new) * left).as_matrix()     # nose down about the tail root
            for k in BODY:
                if k not in ("tail_root", "tail_tip"):
                    kp[k] = root + Q @ (kp[k] - root)
            kp["tail_tip"] = root + R @ (self.nodes["tail_tip"] - self.nodes["tail_root"])
        T = [np.stack([kp[k] for k in BODY])]
        T += [kp[k] + (self.V0[f] - self.nodes[k]) @ R.T for k, f in zip(HIND, self.feet)]
        T.append(root + (self.V0[self.tail] - self.nodes["tail_root"]) @ R.T)                     # level tail
        return np.vstack(T), R, root, rear

    def pose(self, kp, max_iter=400, tol=2e-3):
        """Deform the template to one frame. kp: dict keypoint name -> xyz (floor at z = 0)."""
        T, R, root, rear = self._targets(kp)
        H, solve = self.systems["rear" if rear else "walk"]
        pull = H @ T
        U = (self.V0 - self.nodes["tail_root"]) @ R.T + root
        for _ in range(max_iter):
            S = (self.gather @ np.einsum("ni,nj->nij", U[self.i] - U[self.j], self.edge).reshape(-1, 9)).reshape(-1, 3, 3)
            a, _, b = np.linalg.svd(S)
            s = np.ones((self.n, 3)); s[:, 2] = np.sign(np.linalg.det(a @ b))
            Rv = (a * s[:, None]) @ b                                  # best rotation of every patch
            rhs = self.gather @ np.einsum("nij,nj->ni", (Rv[self.i] + Rv[self.j]) / 2, self.edge) + pull
            new = np.column_stack([solve(rhs[:, k]) for k in range(3)])
            new[:, 2] = np.maximum(new[:, 2], 0)                       # nothing below the floor
            step, U = np.abs(new - U).max(), new
            if step < tol:
                break
        return U


def pose_quality(V, V0, F):
    """Stretch, volume, floor and amount of non-rigid motion of one pose."""
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    ln = lambda X: np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    vol = lambda X: np.einsum("ij,ij->", X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])) / 6
    area = 0.5 * np.linalg.norm(np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]), axis=1).sum()
    stretch = np.abs(ln(V) / ln(V0) - 1)
    A, B = V0 - V0.mean(0), V - V.mean(0)
    R, _ = Rotation.align_vectors(B, A)
    return dict(stretch_median=np.median(stretch), stretch_p99=np.percentile(stretch, 99), stretch_max=stretch.max(),
                volume_ratio=vol(V) / vol(V0), lowest_z=V[:, 2].min(),
                nonrigid=np.linalg.norm(R.apply(A) - B, axis=1).mean() / np.sqrt(area))


LEVELS = {"none": None, "moderate": (30, 60), "strong": (80, 90)}    # simulator body angle in degrees


def choose_frames(coords, poser, per_level, rng):
    """Pick test frames by deformation level, at most one per rearing event and level.

    coords: one simulation (coords_3d.csv). "none" = walking or social frames,
    at least 1 s apart. Neighbouring frames are nearly identical, so taking
    several from one event would overstate how much evidence there is.
    """
    kp = {k: dict(zip(g.node, g[["x", "y", "z"]].values)) for k, g in coords.groupby(["mouse_id", "frame"])}
    beh = coords.drop_duplicates(["mouse_id", "frame"]).set_index(["mouse_id", "frame"]).behavior
    rows = []
    for m in sorted(coords.mouse_id.unique()):
        b = beh.loc[m]
        event = ((b == 1) & (b.shift(fill_value=0) != 1)).cumsum()
        for f in b.index:
            rows.append(dict(mouse=m, frame=f, rear=b[f] == 1, event=event[f], pitch=poser.pitch(kp[m, f])))
    D = pd.DataFrame(rows)
    picked = []
    for name, band in LEVELS.items():
        if band is None:
            c = D[~D.rear & (D.frame % 10 == 0)]
        else:
            c = D[D.rear & D.pitch.between(*band)]
            c = c.sample(frac=1, random_state=int(rng.integers(2**31))).drop_duplicates(["mouse", "event"])
        if len(c) < per_level:
            raise ValueError(f"only {len(c)} independent frames for level {name}: simulate longer")
        picked.append(c.sample(per_level, random_state=int(rng.integers(2**31))).assign(level=name))
    return pd.concat(picked, ignore_index=True), kp
