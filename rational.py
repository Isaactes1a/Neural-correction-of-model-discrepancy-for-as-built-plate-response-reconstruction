"""Fixed-pole modal-rational support for the complex plate response.

w(omega) = w_NN(omega) + sum_r R_r phi_r / ((1 + i eta_r) omega_r^2 - omega^2)

The poles (omega_r, phi_r) are NEVER fitted by the network.  For Model 1
(uniformly loaded, simply supported square plate) they are taken from the
damped Navier solution, which gives the exact coefficients
    R_r = 16 p0 / (pi^2 m n rho h),   omega_r^2 = (D / rho h) lambda_r^2,
    lambda_r = pi^2 (m^2 + n^2) / L^2,   phi_r = sin(m pi x/L) sin(n pi y/L).
The network only learns the non-resonant background and the residual field.
"""
from __future__ import annotations

import numpy as np
import torch


def _contribution(phi, R, w2, eta, w_scale, f, device=None, dtype=None):
    """Scaled two-channel contribution of a fixed-pole rational sum."""
    om = 2.0 * np.pi * float(f)
    denom = (1.0 + 1j * eta) * w2 - om**2
    z = (phi @ (R / denom)) / w_scale
    q = np.stack([z.real, z.imag], axis=1)
    if device is not None:
        q = torch.as_tensor(q, device=device, dtype=dtype)
    return q


class RationalSupport:
    """Analytic Navier rational support for Model 1."""

    def __init__(self, cloud, plate, cfg):
        rcfg = cfg["network"].get("rational", {})
        self.enabled = bool(rcfg.get("enabled", False))
        self.modes = []
        self.R = np.empty(0)
        self.w2 = np.empty(0)
        self.phi = np.empty((len(cloud.xy), 0))
        self.w_scale = plate.w_scale
        self.eta = plate.eta
        if not self.enabled:
            return
        nmax = int(rcfg.get("max_modes", 8))
        poles_hz = [float(x) for x in rcfg.get("poles_hz", [])]
        phis = []
        Rs = []
        w2s = []
        if cloud.metadata.get("type") == "square" and all(
            b == "simply_supported" for b in cloud.bc.values()
        ):
            x, y = cloud.xy[:, 0], cloud.xy[:, 1]
            Lx = float(cloud.metadata.get("Lx", 1.0))
            Ly = float(cloud.metadata.get("Ly", 1.0))
            rh = plate.m
            D = plate.D
            p0 = float(cfg["material"]["pressure_pa"])
            idx = 0
            # Uniform load: only odd-odd Navier modes carry load (even modes
            # have zero modal pressure), matching fsnn/analytic.navier_square.
            for m in range(1, nmax + 1, 2):
                for n in range(1, nmax + 1, 2):
                    lam = np.pi**2 * (m**2 / Lx**2 + n**2 / Ly**2)
                    w2 = D * lam**2 / rh
                    if poles_hz:
                        w2 = (2 * np.pi * poles_hz[idx]) ** 2 if idx < len(poles_hz) else w2
                    R = 16.0 * p0 / (np.pi**2 * m * n * rh)
                    phi = np.sin(m * np.pi * x / Lx) * np.sin(n * np.pi * y / Ly)
                    self.modes.append((m, n))
                    Rs.append(R)
                    w2s.append(w2)
                    phis.append(phi)
                    idx += 1
        else:
            # Analytic Navier modes are only available for Model 1; the caller
            # replaces this with DiscreteRationalSupport for other models.
            self.enabled = False
            self.phi = np.empty((len(cloud.xy), 0))
            self.R = np.empty(0)
            self.w2 = np.empty(0)
            return
        self.phi = np.column_stack(phis)
        self.R = np.asarray(Rs)
        self.w2 = np.asarray(w2s)

    def contribution(self, f, device=None, dtype=None):
        """Scaled network-channel contribution of the fixed-pole rational part."""
        if not self.enabled:
            return None
        return _contribution(self.phi, self.R, self.w2, self.eta, self.w_scale, f, device, dtype)


def fit_R(phi, w2, eta, freqs, ref_fields):
    """Least-squares fit of the rational coefficients R against reference
    complex fields at fixed poles.  The poles are never fitted; only the modal
    participation amplitudes are projected onto the reference."""
    n_f = len(freqs)
    n_nodes = phi.shape[0]
    A = np.zeros((n_f * n_nodes, phi.shape[1]), dtype=complex)
    for j, f in enumerate(freqs):
        om = 2.0 * np.pi * float(f)
        denom = (1.0 + 1j * eta) * w2 - om**2
        A[j * n_nodes:(j + 1) * n_nodes, :] = phi / denom[None, :]
    b = np.concatenate([np.asarray(z, dtype=complex) for z in ref_fields])
    R, *_ = np.linalg.lstsq(A, b, rcond=None)
    return np.asarray(R)


class DiscreteRationalSupport:
    """Rational support whose fixed poles and mode shapes come from a stable
    discrete modal analysis (BC-consistent direct RBF-FD FRF peaks)."""

    def __init__(self, cloud, plate, modes, freqs=None, ref_fields=None):
        self.enabled = True
        self.modes = list(modes)
        self.w2 = np.asarray([(2.0 * np.pi * f) ** 2 for f, _ in modes])
        self.phi = np.column_stack([phi for _, phi in modes])
        self.w_scale = plate.w_scale
        self.eta = plate.eta
        if freqs is not None and ref_fields is not None:
            self.R = fit_R(self.phi, self.w2, self.eta, freqs, ref_fields)
        else:
            self.R = np.ones(len(modes))

    def contribution(self, f, device=None, dtype=None):
        return _contribution(self.phi, self.R, self.w2, self.eta, self.w_scale, f, device, dtype)
