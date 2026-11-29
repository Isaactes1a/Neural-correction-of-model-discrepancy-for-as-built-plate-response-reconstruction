"""First-order shear-deformable (Reissner--Mindlin) plate residual construction.

The fourth-order biharmonic plate is replaced by the three-field first-order
system (w, theta_x, theta_y).  Only first- and second-order RBF-FD operators
enter the loss, which removes the problematic fourth-order boundary stencils.

Channel layout of the network output q6 (per node):
    [Re(w), Im(w), Re(theta_x), Im(theta_x), Re(theta_y), Im(theta_y)]

All residuals are kept as real tensors (real/imaginary columns) so that
automatic differentiation never flows through torch.complex, which is an order
of magnitude slower under L-BFGS.
"""
from __future__ import annotations

import numpy as np
import torch

from .boundary import _rows_for_edge


def rm_scale(plate):
    return plate.w_scale, plate.w_scale / plate.L


def _cmul(aR, aI, bR, bI):
    """Real/imag parts of the product (aR + i aI)(bR + i bI)."""
    return aR * bR - aI * bI, aR * bI + aI * bR


def _damp(aR, aI, eta):
    """Multiply a complex pair by (1 + i eta)."""
    return aR - eta * aI, aI + eta * aR


def _rm_constants(plate, nu, kappa):
    G = plate.E / (2.0 * (1.0 + nu))
    return plate.D, kappa * G * plate.h, plate.m * plate.h**2 / 12.0


def rm_pde_residuals(q6, omega, p, tops, interior, plate, nu, kappa):
    """Equilibrium residuals on the interior, each as (n, 2) [real, imag]."""
    rows = torch.as_tensor(interior, device=q6.device, dtype=torch.long)
    wR, wI, txR, txI, tyR, tyI = (q6[:, j] for j in range(6))
    wscale, thscale = rm_scale(plate)
    p_i = p[rows]
    D, S, Ih = _rm_constants(plate, nu, kappa)
    et = plate.eta
    om2 = omega**2
    tx_i = thscale * txR[rows]
    tx_I = thscale * txI[rows]
    ty_i = thscale * tyR[rows]
    ty_I = thscale * tyI[rows]

    def d(k, v):
        return tops.apply(k, v, interior)

    # displacement and rotation derivatives (physical scale)
    wxR, wxI = wscale * d("dx", wR), wscale * d("dx", wI)
    wyR, wyI = wscale * d("dy", wR), wscale * d("dy", wI)
    txxR, txxI = thscale * d("dx", txR), thscale * d("dx", txI)
    txyR, txyI = thscale * d("dy", txR), thscale * d("dy", txI)
    tyxR, tyxI = thscale * d("dx", tyR), thscale * d("dx", tyI)
    tyyR, tyyI = thscale * d("dy", tyR), thscale * d("dy", tyI)
    wxxR, wxxI = wscale * d("dxx", wR), wscale * d("dxx", wI)
    wyyR, wyyI = wscale * d("dyy", wR), wscale * d("dyy", wI)
    txxxR, txxxI = thscale * d("dxx", txR), thscale * d("dxx", txI)
    txxyR, txxyI = thscale * d("dxy", txR), thscale * d("dxy", txI)
    txyyR, txyyI = thscale * d("dyy", txR), thscale * d("dyy", txI)
    tyxxR, tyxxI = thscale * d("dxx", tyR), thscale * d("dxx", tyI)
    tyxyR, tyxyI = thscale * d("dxy", tyR), thscale * d("dxy", tyI)
    tyyyR, tyyyI = thscale * d("dyy", tyR), thscale * d("dyy", tyI)

    # constitutive relations with structural damping (1 + i eta)
    QxR, QxI = S * torch.stack(_damp(wxR - tx_i, wxI - tx_I, et))
    QyR, QyI = S * torch.stack(_damp(wyR - ty_i, wyI - ty_I, et))
    MxxR, MxxI = D * torch.stack(_damp(txxR + nu * tyyR, txxI + nu * tyyI, et))
    MyyR, MyyI = D * torch.stack(_damp(tyyR + nu * txxR, tyyI + nu * txxI, et))
    cxy = D * (1.0 - nu) / 2.0
    MxyR, MxyI = cxy * torch.stack(_damp(txyR + tyxR, txyI + tyxI, et))

    # derivatives of shear and moment resultants
    QxxR, QxxI = S * torch.stack(_damp(wxxR - txxxR, wxxI - txxxI, et))
    QyyR, QyyI = S * torch.stack(_damp(wyyR - tyyyR, wyyI - tyyyI, et))
    MxxxR, MxxxI = D * torch.stack(_damp(txxxR + nu * tyxyR, txxxI + nu * tyxyI, et))
    MyyyR, MyyyI = D * torch.stack(_damp(tyyyR + nu * txxyR, tyyyI + nu * txxyI, et))
    MxyxR, MxyxI = cxy * torch.stack(_damp(txxyR + tyxxR, txxyI + tyxxI, et))
    MxyyR, MxyyI = cxy * torch.stack(_damp(txyyR + tyxyR, txyyI + tyxyI, et))

    m = plate.m * om2
    rwR = QxxR + QyyR + m * wscale * wR[rows] + p_i
    rwI = QxxI + QyyI + m * wscale * wI[rows]
    rtxR = MxxxR + MxyyR - QxR + Ih * om2 * tx_i
    rtxI = MxxxI + MxyyI - QxI + Ih * om2 * tx_I
    rtyR = MxyxR + MyyyR - QyR + Ih * om2 * ty_i
    rtyI = MxyxI + MyyyI - QyI + Ih * om2 * ty_I

    return [
        torch.stack([rwR, rwI], dim=1),
        torch.stack([rtxR, rtxI], dim=1),
        torch.stack([rtyR, rtyI], dim=1),
    ]


def rm_natural_residuals(q6, cloud, tops, plate, nu, kappa):
    """Natural BC residuals (Mnn, Mns, Qn) as scaled (n, 2) tensors."""
    wR, wI, txR, txI, tyR, tyI = (q6[:, j] for j in range(6))
    wscale, thscale = rm_scale(plate)
    D, S, _ = _rm_constants(plate, nu, kappa)
    et = plate.eta
    ps = plate.p_scale
    L = plate.L
    out = []
    for edge in cloud.boundary:
        rows, n, _ = _rows_for_edge(cloud, edge)
        if len(rows) == 0:
            continue
        bc = cloud.bc[edge]
        if bc == "clamped":
            continue
        nx = torch.as_tensor(n[:, 0], device=q6.device, dtype=q6.dtype)
        ny = torch.as_tensor(n[:, 1], device=q6.device, dtype=q6.dtype)

        def d(k, v):
            return tops.apply(k, v, rows)

        wxR, wxI = wscale * d("dx", wR), wscale * d("dx", wI)
        wyR, wyI = wscale * d("dy", wR), wscale * d("dy", wI)
        txxR, txxI = thscale * d("dx", txR), thscale * d("dx", txI)
        txyR, txyI = thscale * d("dy", txR), thscale * d("dy", txI)
        tyxR, tyxI = thscale * d("dx", tyR), thscale * d("dx", tyI)
        tyyR, tyyI = thscale * d("dy", tyR), thscale * d("dy", tyI)

        QxR, QxI = S * torch.stack(_damp(wxR - thscale * txR[rows], wxI - thscale * txI[rows], et))
        QyR, QyI = S * torch.stack(_damp(wyR - thscale * tyR[rows], wyI - thscale * tyI[rows], et))
        MxxR, MxxI = D * torch.stack(_damp(txxR + nu * tyyR, txxI + nu * tyyI, et))
        MyyR, MyyI = D * torch.stack(_damp(tyyR + nu * txxR, tyyI + nu * txxI, et))
        cxy = D * (1.0 - nu) / 2.0
        MxyR, MxyI = cxy * torch.stack(_damp(txyR + tyxR, txyI + tyxI, et))

        MnnR = nx**2 * MxxR + 2 * nx * ny * MxyR + ny**2 * MyyR
        MnnI = nx**2 * MxxI + 2 * nx * ny * MxyI + ny**2 * MyyI
        MnsR = nx * ny * (MyyR - MxxR) + (ny**2 - nx**2) * MxyR
        MnsI = nx * ny * (MyyI - MxxI) + (ny**2 - nx**2) * MxyI
        QnR = nx * QxR + ny * QyR
        QnI = nx * QxI + ny * QyI
        out.append(torch.stack([MnnR, MnnI], dim=1) / (ps * L**2))
        if bc == "free":
            out.append(torch.stack([MnsR, MnsI], dim=1) / (ps * L**2))
            out.append(torch.stack([QnR, QnI], dim=1) / (ps * L))
    return out


def rm_essential_constraint(cloud, plate):
    """Legacy three-field RM essential constraints.

    Real and imaginary channels are constrained independently.  A clamped RM
    edge fixes both rotations, not only their normal component.  The active
    mixed first-order backend lives in :mod:`fsnn.rm_mixed`; this function is
    retained so historical ``RMTrainer`` runs are no longer mathematically
    under-constrained.
    """
    n = len(cloud.xy)
    rows = []
    seen_w = set()
    for edge in cloud.boundary:
        b_rows, nvec, _ = _rows_for_edge(cloud, edge)
        if len(b_rows) == 0:
            continue
        bc = cloud.bc[edge]
        for node in b_rows:
            if bc in ("clamped", "simply_supported") and int(node) not in seen_w:
                seen_w.add(int(node))
                for channel in (0, 1):
                    r = np.zeros(6 * n)
                    r[6 * node + channel] = 1.0
                    rows.append(r)
            if bc == "clamped":
                for channel in (2, 3, 4, 5):
                    r = np.zeros(6 * n)
                    r[6 * node + channel] = 1.0
                    rows.append(r)
    if not rows:
        return None
    return np.vstack(rows)


class RMProjector:
    """q6 -> q6 - C^T (C C^T)^-1 C q6 for the RM essential constraints."""

    def __init__(self, C):
        C = np.asarray(C, float)
        self.C = torch.as_tensor(C, dtype=torch.float64)
        CCt = C @ C.T + 1e-24 * np.eye(C.shape[0])
        self.inv = torch.as_tensor(np.linalg.inv(CCt), dtype=torch.float64)

    def to(self, device, dtype):
        self.C = self.C.to(device, dtype)
        self.inv = self.inv.to(device, dtype)
        return self

    def apply(self, q6):
        shape = q6.shape
        qv = q6.reshape(-1)
        x = self.inv @ (self.C @ qv)
        return (qv - self.C.T @ x).reshape(shape)
