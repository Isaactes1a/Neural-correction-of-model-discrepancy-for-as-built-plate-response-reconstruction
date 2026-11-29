from __future__ import annotations
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .boundary import matrices, essential_matrices, natural_blocks
from .physics import load_numpy


def _independent_boundary_blocks(cloud, bundle, plate):
    """Return boundary equations without repeated essential corner rows.

    A fourth-order plate problem needs two boundary conditions.  The edge-wise
    construction consequently visits square corners more than once.  Repeating
    the identical displacement row makes the collocation system unnecessarily
    overdetermined; the directional moment/slope rows remain distinct.
    """
    blocks = []
    seen_w = set()
    for name, B in matrices(cloud, bundle, plate):
        if not name.endswith(":w"):
            blocks.append((name, B))
            continue
        keep = []
        for i in range(B.shape[0]):
            cols = B.indices[B.indptr[i]:B.indptr[i + 1]]
            if len(cols) != 1 or int(cols[0]) not in seen_w:
                keep.append(i)
                if len(cols) == 1:
                    seen_w.add(int(cols[0]))
        if keep:
            blocks.append((name, B[np.asarray(keep, dtype=int)]))
    return blocks


def _null_basis(Cd):
    """Orthonormal real basis of the null space of the essential constraint
    matrix C (i.e. the free degrees of freedom after null-space elimination)."""
    u, s, vh = np.linalg.svd(Cd, full_matrices=True)
    tol = max(Cd.shape) * np.finfo(float).eps * (max(s) if len(s) else 1.0)
    rank = int(np.count_nonzero(s > tol))
    return vh.T[:, rank:]


def solve_weighted(f_hz, cfg, cloud, plate, bundle, load_spec=None):
    """LEGACY direct solver: essential BCs are imposed through a weighted
    normal equation (boundary_weight times the boundary rows).  This is kept
    only for backward compatibility and must NOT be used as the resonance
    truth; use solve_consistent (or Navier/FEM) instead."""
    spec = load_spec or {"type": "uniform", "amplitude": 1.0}
    p = load_numpy(cloud.xy, spec, plate.pressure) / plate.p_scale
    boundary_blocks = _independent_boundary_blocks(cloud, bundle, plate)
    n_boundary_rows = sum(B.shape[0] for _, B in boundary_blocks)
    rows = np.asarray(cloud.interior, dtype=int)
    L = bundle.matrix("biharmonic", rows).astype(complex)
    I = sparse.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), rows)), shape=(len(rows), cloud.n)).astype(complex)
    w = 2 * np.pi * f_hz
    K = plate.D * plate.w_scale / plate.p_scale
    M = plate.m * w * w * plate.w_scale / plate.p_scale
    A = K * (1 + 1j * plate.eta) * L - M * I
    b = p[rows].astype(complex)
    B = sparse.vstack([block for _, block in boundary_blocks]).astype(complex).tocsr()
    norm_a = np.sqrt(np.asarray(A.multiply(A.conjugate()).sum(1)).ravel().real)
    norm_b = np.sqrt(np.asarray(B.multiply(B.conjugate()).sum(1)).ravel().real)
    norm_a = np.where(norm_a > 1e-30, norm_a, 1)
    norm_b = np.where(norm_b > 1e-30, norm_b, 1)
    A_scaled = sparse.diags(1 / norm_a) @ A
    b_scaled = b / norm_a
    B_scaled = sparse.diags(1 / norm_b) @ B
    direct_cfg = cfg.get("direct", {})
    boundary_weight = float(direct_cfg.get("boundary_weight", 0.1))
    regularization = float(direct_cfg.get("normal_regularization", 1e-14))
    normal = (A_scaled.getH() @ A_scaled + boundary_weight**2 * (B_scaled.getH() @ B_scaled) + regularization * sparse.eye(cloud.n)).tocsc()
    rhs = A_scaled.getH() @ b_scaled
    q = spsolve(normal, rhs)
    pde_residual = float(np.linalg.norm(A_scaled @ q - b_scaled) / max(np.linalg.norm(b_scaled), 1e-30))
    bc_residual = float(np.linalg.norm(B_scaled @ q) / max(np.sqrt(B_scaled.shape[0]), 1.0))
    return plate.w_scale * q, {
        "iterations": 1,
        "residual": pde_residual,
        "boundary_residual": bc_residual,
        "cond": float("nan"),
        "pde_rows": len(rows),
        "boundary_rows": n_boundary_rows,
    }


def solve_consistent(f_hz, cfg, cloud, plate, bundle, load_spec=None):
    """BC-consistent direct RBF-FD solve.

    Essential boundary degrees of freedom (w=0 on simply supported/clamped
    edges and d_n w=0 on clamped edges) are eliminated exactly through the
    null-space projector; the interior biharmonic rows and the natural
    boundary rows (Mnn, Vn) are then solved as a row-scaled least-squares
    system in the free degrees of freedom.  No artificial boundary weight and
    no normal equation is used, so this solver is the intended replacement for
    the weighted legacy version.
    """
    spec = load_spec or {"type": "uniform", "amplitude": 1.0}
    p = load_numpy(cloud.xy, spec, plate.pressure) / plate.p_scale
    C = essential_matrices(cloud, bundle, plate)
    if C is None:
        C = sparse.csr_matrix((0, cloud.n))
    Cd = C.toarray()
    Z = _null_basis(Cd)  # n x n_free
    rows = np.asarray(cloud.interior, dtype=int)
    L = bundle.matrix("biharmonic", rows).astype(complex)
    I = sparse.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), rows)), shape=(len(rows), cloud.n)).astype(complex)
    w = 2 * np.pi * f_hz
    K = plate.D * plate.w_scale / plate.p_scale
    M = plate.m * w * w * plate.w_scale / plate.p_scale
    A = K * (1 + 1j * plate.eta) * L - M * I
    b = p[rows].astype(complex)
    natural = [B for _, B in natural_blocks(cloud, bundle, plate)]
    B = sparse.vstack(natural).astype(complex).tocsr() if natural else None

    Af = np.asarray(A @ Z)
    bf = b
    if B is not None:
        Bf = np.asarray(B @ Z)
    nrmA = np.linalg.norm(Af, axis=1)
    nrmA = np.where(nrmA > 1e-30, nrmA, 1.0)
    Afs = Af / nrmA[:, None]
    bfs = bf / nrmA
    if B is not None:
        nrmB = np.linalg.norm(Bf, axis=1)
        nrmB = np.where(nrmB > 1e-30, nrmB, 1.0)
        fullA = np.vstack([Afs, Bf / nrmB[:, None]])
        fullb = np.concatenate([bfs, np.zeros(Bf.shape[0], dtype=complex)])
    else:
        fullA, fullb = Afs, bfs
    y, *_ = np.linalg.lstsq(fullA, fullb, rcond=None)
    q = Z @ y
    residual = float(np.linalg.norm(fullA @ y - fullb) / max(np.linalg.norm(fullb), 1e-30))
    bc_residual = float(np.linalg.norm(Cd @ q) / max(np.sqrt(Cd.shape[0]), 1.0))
    return plate.w_scale * q, {
        "iterations": 1,
        "residual": residual,
        "boundary_residual": bc_residual,
        "cond": float(np.linalg.cond(fullA)),
        "pde_rows": len(rows),
        "boundary_rows": B.shape[0] if B is not None else 0,
        "free_dofs": int(Z.shape[1]),
        "constrained_dofs": int(cloud.n - Z.shape[1]),
    }


def solve(f_hz, cfg, cloud, plate, bundle, load_spec=None):
    method = cfg.get("direct", {}).get("method", "weighted")
    if method == "consistent":
        return solve_consistent(f_hz, cfg, cloud, plate, bundle, load_spec)
    return solve_weighted(f_hz, cfg, cloud, plate, bundle, load_spec)
