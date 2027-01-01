"""Shape-matching helpers for the HTCV Topic 1 notebook.

Independent re-implementation of the functions the notebook calls. It is NOT
Mustafa's original `htcv_lib`, so results differ from those saved in notebook v3.

Conventions
    V : (n, 3) vertices      F : (m, 3) triangles
    A match `pred` gives, for every observed vertex, a template vertex index.
No matching function receives ground-truth indices or keypoints.
"""
import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------- cameras
def load_cams(path):
    """Read the simulator's cameras.json."""
    with open(path) as f:
        cams = json.load(f)["cameras"]
    for c in cams:
        c["R"], c["t"] = np.array(c["R"], float), np.array(c["t"], float)
    return cams


def project(X, cam):
    """Pinhole projection of world points. Returns u, v (pixels) and depth."""
    P = np.asarray(X) @ cam["R"].T + cam["t"]
    return cam["fx"] * P[:, 0] / P[:, 2] + cam["cx"], cam["fy"] * P[:, 1] / P[:, 2] + cam["cy"], P[:, 2]


def visible_mask(V, cam, radius=2, depth_tol=8.0):
    """Approximate visibility with a z-buffer of vertex splats.

    Every vertex covers a (2*radius+1)^2 pixel square. A vertex is visible if it
    is at most `depth_tol` behind the nearest splat at its own pixel.
    """
    u, v, z = project(V, cam)
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    inside = (z > 0) & (ui >= 0) & (ui < cam["width"]) & (vi >= 0) & (vi < cam["height"])
    zbuf = np.full((cam["height"], cam["width"]), np.inf)
    for du in range(-radius, radius + 1):
        for dv in range(-radius, radius + 1):
            a, b = ui + du, vi + dv
            ok = inside & (a >= 0) & (a < cam["width"]) & (b >= 0) & (b < cam["height"])
            np.minimum.at(zbuf, (b[ok], a[ok]), z[ok])
    vis = np.zeros(len(V), bool)
    vis[inside] = z[inside] <= zbuf[vi[inside], ui[inside]] + depth_tol
    return vis


# ---------------------------------------------------- partial observations
def face_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def _largest_piece(keep, F):
    """Keep faces whose corners are all kept, then the largest connected piece."""
    Fk = F[keep[F].all(1)]
    if len(Fk) == 0:
        return np.array([], int), Fk
    n = len(keep)
    e = np.vstack([Fk[:, [0, 1]], Fk[:, [1, 2]]])
    _, label = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), shape=(n, n)), directed=False)
    used = np.unique(Fk)
    best = np.bincount(label[used]).argmax()
    idx = used[label[used] == best]
    new = np.full(n, -1)
    new[idx] = np.arange(len(idx))
    return idx, new[Fk[label[Fk[:, 0]] == best]]


def observe(Vall, own, F, cams, cam_ids, p_occ, rng):
    """Partial mesh of one animal as seen by some cameras.

    Vall  : vertices of all animals (they can hide each other)
    own   : slice selecting the observed animal's vertices
    p_occ : share of the visible vertices removed by one 3D ball
    Returns V, F, coverage and `idx` (true template index, for evaluation only).
    """
    vis = np.zeros(own.stop - own.start, bool)
    for c in cam_ids:
        vis |= visible_mask(Vall, cams[c])[own]
    V = Vall[own]
    seen = np.flatnonzero(vis)
    if len(seen) == 0:
        return None
    k = int(round(p_occ * len(seen)))
    if k:
        centre = V[rng.choice(seen)]
        vis[seen[np.argsort(np.linalg.norm(V[seen] - centre, axis=1))[:k]]] = False
    idx, Fp = _largest_piece(vis, F)
    if len(idx) == 0:
        return None
    return dict(V=V[idx], F=Fp, idx=idx, coverage=len(idx) / len(V))


# ------------------------------------------------------------- rigid ICP
def _rigid(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return R, cb - R @ ca


def icp_match(VS, VT, trim=0.8, iters=60, n_yaw=12):
    """Trimmed rigid ICP from several start rotations. Returns (pred, rms).

    Assumes the template is y-up and the observation z-up (course data), so
    only the heading is unknown. The start with the lowest residual wins.
    """
    upright = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    k = max(3, int(trim * len(VT)))
    best = (np.inf, None)
    for yaw in np.arange(n_yaw) * 360 / n_yaw:
        R = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ upright
        t = VT.mean(0) - R @ VS.mean(0)
        last = np.inf
        for _ in range(iters):
            d, nn = cKDTree(VS @ R.T + t).query(VT)
            o = np.argsort(d)[:k]
            rms = np.sqrt((d[o] ** 2).mean())
            if last - rms < 1e-7:
                break
            last = rms
            R, t = _rigid(VS[nn[o]], VT[o])
        d, nn = cKDTree(VS @ R.T + t).query(VT)
        rms = np.sqrt((np.sort(d)[:k] ** 2).mean())
        if rms < best[0]:
            best = (rms, nn)
    return best[1], best[0]


# ------------------------------------------------------- spectral bases
def _lbo(V, F, k):
    import robust_laplacian
    L, M = robust_laplacian.mesh_laplacian(V, F)
    w, P = spla.eigsh(L, min(k, len(V) - 2), M, sigma=-1e-8)
    return np.maximum(w, 0), P, M.diagonal()


def _elastic(V, F, k, bending=1e-3):
    """Low-energy modes of a thin shell at rest, projected on the normals.

    Energy = edge stretching + `bending` * dihedral bending. This is a simple
    stand-in for the elastic basis of Bastian et al. (CVPR 2024), not their code.
    """
    n = len(V)
    he = {}
    for a, b, c in F:
        for i, j, o in ((a, b, c), (b, c, a), (c, a, b)):
            he.setdefault((min(i, j), max(i, j)), []).append(o)
    edges = np.array(list(he))
    x = V[edges[:, 0]] - V[edges[:, 1]]
    ln = np.linalg.norm(x, axis=1)
    d = x / ln[:, None]
    m = len(edges)

    def jac(cols, grads, rows):      # sparse Jacobian from per-vertex gradients
        r = np.repeat(np.arange(rows), 3)
        return sum(sp.coo_matrix((g.ravel(), (r, (3 * c[:, None] + np.arange(3)).ravel())), shape=(rows, 3 * n))
                   for c, g in zip(cols, grads)).tocsr()
    Js = jac([edges[:, 0], edges[:, 1]], [d, -d], m)
    H = Js.T @ sp.diags(1 / ln) @ Js
    inner = [(i, j, o[0], o[1]) for (i, j), o in he.items() if len(o) == 2]
    if inner:
        i, j, p, q = np.array(inner).T
        e = V[j] - V[i]
        le = np.linalg.norm(e, axis=1)
        n1, n2 = np.cross(e, V[p] - V[i]), -np.cross(e, V[q] - V[i])
        s1, s2 = (n1 ** 2).sum(1), (n2 ** 2).sum(1)
        gp, gq = -(le / s1)[:, None] * n1, -(le / s2)[:, None] * n2
        tp, tq = ((V[p] - V[i]) * e).sum(1) / le ** 2, ((V[q] - V[i]) * e).sum(1) / le ** 2
        gj, gi = -(tp[:, None] * gp + tq[:, None] * gq), -((1 - tp)[:, None] * gp + (1 - tq)[:, None] * gq)
        Jb = jac([i, j, p, q], [gi, gj, gp, gq], len(i))
        H = H + bending * Jb.T @ sp.diags(3 * le ** 2 / (0.5 * (np.sqrt(s1) + np.sqrt(s2)))) @ Jb
    area = np.zeros(n)
    np.add.at(area, F.ravel(), np.repeat(face_areas(V, F) / 3, 3))
    area = np.maximum(area, 1e-12)
    N = np.zeros((n, 3))
    np.add.at(N, F.ravel(), np.repeat(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), 3, axis=0))
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    _, U = spla.eigsh(H.tocsc(), k + 6, sp.diags(np.repeat(area, 3)).tocsc(), sigma=-1e-4)
    P = (U.reshape(n, 3, -1) * N[:, :, None]).sum(1)[:, 6:]          # drop the 6 rigid motions
    return P / (np.sqrt((area[:, None] * P ** 2).sum(0)) + 1e-12)


def make_bases(V, F, k_lbo=60, k_el=30):
    """LBO eigenfunctions and elastic modes of one mesh."""
    w, P, a = _lbo(V, F, k_lbo)
    return dict(w=w, P=P, a=a, El=_elastic(V, F, k_el))


# ------------------------------------------------------ functional maps
def _wks(B, energies, sigma):
    """Wave kernel signature on a shared energy grid, comparable across meshes."""
    logw = np.log(np.maximum(B["w"][1:], 1e-9))
    g = np.exp(-(energies[:, None] - logw[None]) ** 2 / (2 * sigma ** 2))
    D = (B["P"][:, 1:] ** 2) @ (g / (g.sum(1, keepdims=True) + 1e-12)).T
    return D / (np.sqrt((B["a"][:, None] * D ** 2).sum(0) / B["a"].sum()) + 1e-12)


def _solve(PT, PS, pred, a):
    """Weighted least squares for C in  PT @ C = PS[pred]."""
    r = np.sqrt(a)[:, None]
    return np.linalg.lstsq(PT * r, PS[pred] * r, rcond=None)[0]


def match_fm(bS, bT, mode="lbo", k0=6, step=2, k_end=30, k_el=10):
    """Functional map: WKS initialisation, then ZoomOut refinement.

    mode="lbo" uses LBO functions only, mode="hyb" appends elastic modes during
    refinement. Each basis keeps its own block of the map.
    """
    ws, wt = np.log(bS["w"][1:]), np.log(np.maximum(bT["w"][1:], 1e-9))
    lo, hi = max(ws[0], wt[0]), min(ws[-1], wt[-1])
    en = np.linspace(lo, hi, 60)
    sigma = 7 * (hi - lo) / 60
    pred = cKDTree(_wks(bS, en, sigma)).query(_wks(bT, en, sigma))[1]
    for k in range(k0, k_end + 1, step):
        PS, PT = bS["P"][:, :k], bT["P"][:, :k]
        left, right = [PT @ _solve(PT, PS, pred, bT["a"])], [PS]
        if mode == "hyb":
            ke = max(1, int(round(k_el * k / k_end)))
            ES, ET = bS["El"][:, :ke], bT["El"][:, :ke]
            left.append(ET @ _solve(ET, ES, pred, bT["a"]))
            right.append(ES)
        pred = cKDTree(np.hstack(right)).query(np.hstack(left))[1]
    return pred
