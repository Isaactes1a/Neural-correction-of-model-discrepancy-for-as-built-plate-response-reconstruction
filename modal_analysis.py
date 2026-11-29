"""Stable discrete modal analysis for fixed-pole rational support.

Modes are extracted from the BC-consistent direct RBF-FD FRF (never from the
neural network): a local sweep around each target frequency is solved with the
consistent solver, peaks are detected, and the near-resonance complex field
provides the mode shape.  The poles and shapes are then frozen and only the
modal participation amplitudes are projected onto the reference fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh

from .boundary import essential_matrices, natural_blocks
from .direct import _null_basis
from .direct import solve_consistent
from .peaks import detect
from .solver import problem, _obs


def local_consistent_sweep(cfg, model, center, half=15.0, step=0.5):
    """BC-consistent direct RBF-FD solve on a local frequency grid."""
    cloud, plate, bundle = problem(cfg, model)
    freqs = np.arange(center - half, center + half + 0.5 * step, step)
    rows = []
    fields = {}
    for f in freqs:
        z, _ = solve_consistent(float(f), cfg, cloud, plate, bundle)
        fields[float(f)] = z
        rows.append({"frequency_hz": float(f), **_obs(z, cloud, cfg)})
    return cloud, plate, pd.DataFrame(rows), fields


def dominant_modes(cfg, model, targets, half=12.0, step=1.0, k=2, prominence=0.02, refine_step=None):
    """Top-k dominant modes near each target frequency.

    Returns (modes, cloud, plate) where modes is a list of (f_hz, phi) with phi
    the L2-normalized near-resonance complex field of the consistent solver.
    """
    modes = []
    seen = set()
    for t in targets:
        cloud, plate, frf, fields = local_consistent_sweep(cfg, model, t, half, step)
        pk = detect(frf.frequency_hz.to_numpy(), frf.global_rms.to_numpy(), prominence=prominence)
        if len(pk) == 0:
            i = int(np.argmax(frf.global_rms.to_numpy()))
            pk = frf.iloc[[i]].reset_index(drop=True)
            pk = pk.rename(columns={"global_rms": "amplitude"})
        pk = pk.sort_values("amplitude", ascending=False).head(k)
        for r in pk.itertuples():
            f_peak = float(r.frequency_hz)
            if refine_step is not None:
                # fine refinement of the pole around the coarse peak
                _, _, frf_fine, fields_fine = local_consistent_sweep(
                    cfg, model, f_peak, half=0.6, step=refine_step
                )
                i = int(np.argmax(frf_fine.global_rms.to_numpy()))
                f_peak = float(frf_fine.frequency_hz.iloc[i])
                z = fields_fine[f_peak]
            else:
                z = fields[f_peak]
            key = round(f_peak, 4)
            if key in seen:
                continue
            seen.add(key)
            phi = z / max(np.linalg.norm(z), 1e-30)
            modes.append((f_peak, phi))
    return modes, cloud, plate


def rbf_fd_eigenmodes(cfg, model, n_modes=12, freq_max=None, form="laplacian"):
    """Natural frequencies and mode shapes of the RBF-FD discretized plate.

    The biharmonic stiffness matrix and the lumped mass matrix are assembled
    with the same PHS-RBF-FD operators used by the network.  Essential boundary
    degrees of freedom are eliminated by the null-space projector, natural
    boundary rows are enforced by a second projection, and the reduced
    generalized eigenvalue problem
        K_eff v = omega^2 M_eff v
    is solved.  The resulting frequencies and mode shapes fix the poles of the
    modal-rational support, so no analytic solution or FRF sweep is required.
    """
    cloud, plate, bundle = problem(cfg, model)
    C = essential_matrices(cloud, bundle, plate)
    Z = _null_basis(C.toarray()) if C is not None else np.eye(cloud.n)
    # Ritz form with the complete plate strain-energy bilinear form
    C = essential_matrices(cloud, bundle, plate)
    Z1 = _null_basis(C.toarray()) if C is not None else np.eye(cloud.n)
    nat = natural_blocks(cloud, bundle, plate)
    if nat and form == "laplacian":
        Bn = sparse.vstack([B for _, B in nat]).tocsr()
        Z2 = _null_basis(np.asarray(Bn @ Z1))
        Z = Z1 @ Z2
    else:
        Z = Z1
    if form == "laplacian":
        # Weak (Galerkin) form with the discrete Laplacian Gram, whose squared
        # eigenvalues equal those of the biharmonic operator.  Valid when the
        # boundary terms of the plate bilinear form vanish (simply supported /
        # clamped edges); free edges are handled by the natural projection.
        L2 = bundle.matrix("dxx") + bundle.matrix("dyy")
        Kred = float(plate.D) * np.asarray((L2 @ Z).T @ (L2 @ Z))
    elif form == "strain":
        # Complete strain-energy bilinear form; free-edge natural conditions
        # follow from the variational principle.
        nu = float(cfg["material"]["nu"])
        Dxx = bundle.matrix("dxx")
        Dyy = bundle.matrix("dyy")
        Dxy = bundle.matrix("dxy")
        Bmat = (
            Dxx.T @ Dxx + Dyy.T @ Dyy
            + nu * (Dxx.T @ Dyy + Dyy.T @ Dxx)
            + 2.0 * (1.0 - nu) * Dxy.T @ Dxy
        )
        Kred = float(plate.D) * np.asarray(Z.T @ Bmat @ Z)
    else:
        raise ValueError(form)
    Mred = float(plate.m) * np.asarray(Z.T @ Z)
    w2, V = eigh(Kred, Mred, check_finite=False)
    w2 = np.maximum(w2, 0.0)
    freqs = np.sqrt(w2) / (2.0 * np.pi)
    modes = []
    for j in range(min(n_modes, len(freqs))):
        if freq_max is not None and freqs[j] > freq_max:
            break
        phi = Z @ V[:, j]
        nrm = np.linalg.norm(phi)
        if nrm > 1e-30:
            phi = phi / nrm
        modes.append((float(freqs[j]), phi))
    return modes, cloud, plate
