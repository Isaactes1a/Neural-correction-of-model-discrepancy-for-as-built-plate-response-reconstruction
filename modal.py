from __future__ import annotations
import numpy as np


def navier_modes(cloud, nmax=8):
    """Navier mode shapes sin(m*pi*x/Lx)*sin(n*pi*y/Ly) on the square cloud."""
    x, y = cloud.xy[:, 0], cloud.xy[:, 1]
    Lx = float(cloud.metadata.get("Lx", 1.0))
    Ly = float(cloud.metadata.get("Ly", 1.0))
    modes = []
    cols = []
    for m in range(1, nmax + 1):
        for n in range(1, nmax + 1):
            cols.append(np.sin(m * np.pi * x / Lx) * np.sin(n * np.pi * y / Ly))
            modes.append((m, n))
    return modes, np.column_stack(cols)


def participation(z, cloud, nmax=8, top=5):
    """Modal participation of the field z against the Navier modes.

    Returns a dict with the fraction of total energy captured by the top modes,
    the mode indices and their complex coefficients.  Only valid for the
    simply supported square plate (Model 1); empty dict otherwise.
    """
    if cloud.metadata.get("type") != "square":
        return {}
    if any(b != "simply_supported" for b in cloud.bc.values()):
        return {}
    modes, Phi = navier_modes(cloud, nmax)
    norms = np.sum(np.abs(Phi) ** 2, axis=0)
    c = (Phi.T.conj() @ z) / np.maximum(norms, 1e-30)
    energy = float(np.sum(np.abs(c) ** 2 * norms))
    total = float(np.sum(np.abs(z) ** 2))
    order = np.argsort(-np.abs(c))
    top_idx = order[:top]
    return {
        "modal_energy_fraction": energy / max(total, 1e-30),
        "modal_top_modes": ";".join(f"{modes[i][0]}{modes[i][1]}" for i in top_idx),
        "modal_top_coeff": ";".join(f"{c[i]:.4e}" for i in top_idx),
    }
