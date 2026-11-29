"""Model-form error carried by a local stiffness-multiplier field.

The uncertainty stage represents the model-form error as a zero-mean random
field on the constitutive stiffness,

    s(x) = 1 + eta(x),   D_c(x) = D_c0 (1 + eta(x)),   S_c(x) = S_c0 (1 + eta(x)),

with eta a Gaussian field of exponential covariance, and propagates it to the
response by *first-order sensitivity of the condensed discrete system* (direct
differentiation).  Mass and rotary inertia stay nominal, so the family carries
the stiffness signature of a local deviation and leaves the inertial signature
to the prediction-error term.

Nothing here is a new estimator: the field is discretised by its Karhunen-Loeve
expansion, the response map is linearised at the calibrated state, and the
resulting covariance is the standard first-order (FOSM) one.  The reduction of
the calibration stage is *not* used for this propagation: its basis was built
from global-scale snapshots and does not span local perturbations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu

from .rm_mixed import MXX, MYY, MXY, QX, QY, W

CONSTITUTIVE = [QX, QY, MXX, MYY, MXY]
PRIMARY = [W, 1, 2]


# ------------------------------------------------------------------ random field
def exponential_covariance(xy, ell):
    """Stationary exponential covariance on the nodal cloud."""
    points = np.asarray(xy, float)
    diff = points[:, None, :] - points[None, :, :]
    distance = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    return np.exp(-distance / max(float(ell), 1e-12))


def build_kle(system, ell, energy=0.95, max_modes=120):
    """Karhunen-Loeve modes of the exponential-covariance field.

    Returns ``(values, modes, cumulative)``; ``modes`` has shape ``(n, M)`` with
    orthonormal columns and each column sign-fixed at its largest entry.  The pair
    satisfies ``sum_i values[i] * modes[:, i]**2 == diag(kernel) == 1`` at every
    node, so a field ``sum_i sqrt(values[i]) * modes[:, i] * xi_i`` has unit
    pointwise variance before the amplitude ``sigma`` is applied.
    """
    covariance = exponential_covariance(np.asarray(system.cloud.xy, float), ell)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values = np.clip(values[order], 0.0, None)
    vectors = np.array(vectors[:, order])
    cumulative = np.cumsum(values) / max(float(values.sum()), 1e-300)
    count = int(np.searchsorted(cumulative, float(energy)) + 1)
    count = max(1, min(count, int(max_modes)))
    vectors = vectors[:, :count]
    for i in range(count):
        if vectors[int(np.argmax(np.abs(vectors[:, i]))), i] < 0.0:
            vectors[:, i] *= -1.0
    return values[:count], vectors, cumulative[:count]


# --------------------------------------------------------------------- response
@dataclass
class ResponseTerms:
    """First-order model-form covariance, quadratic in the field amplitude."""

    frequencies_hz: np.ndarray
    node_real: np.ndarray        # (nf, n, 8)  sum_i (Re S_i)^2
    node_imag: np.ndarray        # (nf, n, 8)  sum_i (Im S_i)^2
    node_cross: np.ndarray       # (nf, n, 8)  sum_i Re S_i Im S_i
    sensor_real: np.ndarray      # (nf, ns)    same over the w channel at sensors
    sensor_imag: np.ndarray
    sensor_cross: np.ndarray
    base_states: np.ndarray      # (nf, n, 8)  calibrated baseline
    eigenvalues: np.ndarray
    mode_count: int
    ell: float
    mode_energies: np.ndarray    # (M,) fraction of the pointwise variance per mode

    def node_covariance(self, sigma):
        factor = float(sigma) ** 2
        return self.node_real * factor, self.node_imag * factor, self.node_cross * factor

    def sensor_covariance(self, sigma):
        factor = float(sigma) ** 2
        return self.sensor_real * factor, self.sensor_imag * factor, self.sensor_cross * factor


class StiffnessFieldResponse:
    """First-order response of the condensed system to a stiffness field."""

    def __init__(self, system, frequencies_hz, alpha, chunk=4, verbose=False):
        self.system = system
        self.n = int(system.n)
        self.freq = np.asarray(frequencies_hz, float)
        self.E = float(alpha["E_scale"])
        self.eta = float(alpha["eta_scale"])
        self.load = float(alpha.get("load_scale", 1.0))
        self.chunk = max(1, int(chunk))
        self.verbose = bool(verbose)
        K, M, self.Dc0, self.Sc0 = system._build_condensed_blocks(
            self.E, self.eta, np.ones(self.n), None, None)
        self.K, self.M = sparse.csr_matrix(K), sparse.csr_matrix(M)
        self.omega2 = (2.0 * np.pi * self.freq) ** 2
        self._loads = [system.assemble_condensed(
            float(f), E_scale=self.E, eta_scale=self.eta, load_scale=self.load)[1]
            for f in self.freq]

    # -- operators ---------------------------------------------------------
    def system_matrix(self, index):
        return sparse.csr_matrix(self.K - self.omega2[index] * self.M)

    def scaled_system(self, index):
        """Row-scaled condensed matrix and its row scales.

        Scaling leaves the solution unchanged, so the same factorisation serves the
        baseline and every perturbation: ``(S A) dq = -S dA q_hat`` is the scaled
        form of ``A dq = -dA q_hat``.  The production solver uses this scaling, and
        the unscaled factorisation was measured to lose accuracy near resonance.
        """
        matrix = self.system_matrix(index)
        norms = np.sqrt(np.asarray(matrix.multiply(matrix.conjugate()).sum(axis=1)).ravel().real)
        norms = np.where(norms > 1e-30, norms, 1.0)
        scales = 1.0 / norms
        return (sparse.diags(scales, format="csr") @ matrix).tocsr(), scales

    def stiffness_perturbation(self, field):
        """Condensed stiffness change produced by a nodal multiplier field.

        The condensed stiffness is affine in the nodal multiplier values, so the
        difference below is the exact directional derivative in the direction of
        ``field`` and no finite-difference step is involved.
        """
        scale = 1.0 + np.asarray(field, float)
        if np.any(scale <= 0.0):
            raise ValueError("stiffness field must keep 1 + eta > 0 at every node")
        perturbed = self.system._build_condensed_blocks(
            self.E, self.eta, np.ones(self.n), None, scale)[0]
        return sparse.csr_matrix(perturbed - self.K)

    @staticmethod
    def _primary(state):
        return np.concatenate([state[:, W], state[:, 1], state[:, 2]])

    def _reconstruct(self, primary):
        return self.system._reconstruct_state(primary, self.Dc0, self.Sc0)

    # -- one pass over the frequency grid ---------------------------------
    def run(self, modes, ell=float("nan"), sensors=None, mode_energies=None):
        """Accumulate the first-order covariance over the supplied field modes.

        ``modes`` are unit-amplitude nodal fields: each KLE mode multiplied by the
        square root of its eigenvalue.  ``sensors`` is an optional ``(ns, n)``
        interpolation matrix; the w-channel covariance is then also accumulated at
        the sensor positions.
        """
        fields = [np.asarray(m, float) for m in modes]
        nf, n = len(self.freq), self.n
        node_real = np.zeros((nf, n, 8))
        node_imag = np.zeros((nf, n, 8))
        node_cross = np.zeros((nf, n, 8))
        H = None if sensors is None else np.asarray(sensors, float)
        ns = 0 if H is None else int(H.shape[0])
        sensor_real = np.zeros((nf, ns))
        sensor_imag = np.zeros((nf, ns))
        sensor_cross = np.zeros((nf, ns))
        base = np.zeros((nf, n, 8), complex)

        for start in range(0, nf, self.chunk):
            stop = min(start + self.chunk, nf)
            systems = [self.scaled_system(j) for j in range(start, stop)]
            factors = [splu(systems[slot][0].tocsc()) for slot in range(stop - start)]
            for slot, j in enumerate(range(start, stop)):
                base[j] = self._reconstruct(factors[slot].solve(systems[slot][1] * self._loads[j]))
            for field in fields:
                delta = self.stiffness_perturbation(field)
                for slot, j in enumerate(range(start, stop)):
                    reference = base[j]
                    rhs = -(delta @ self._primary(reference))
                    delta_state = self._reconstruct(
                        factors[slot].solve(systems[slot][1] * rhs))
                    delta_state[:, CONSTITUTIVE] += (
                        field[:, None] * reference[:, CONSTITUTIVE])
                    node_real[j] += delta_state.real ** 2
                    node_imag[j] += delta_state.imag ** 2
                    node_cross[j] += delta_state.real * delta_state.imag
                    if H is not None:
                        projected = H @ delta_state[:, W]
                        sensor_real[j] += projected.real ** 2
                        sensor_imag[j] += projected.imag ** 2
                        sensor_cross[j] += projected.real * projected.imag
            if self.verbose:
                print(f"[stiffness-field] frequencies {stop}/{nf}", flush=True)

        return ResponseTerms(
            frequencies_hz=self.freq,
            node_real=node_real, node_imag=node_imag, node_cross=node_cross,
            sensor_real=sensor_real if H is not None else None,
            sensor_imag=sensor_imag if H is not None else None,
            sensor_cross=sensor_cross if H is not None else None,
            base_states=base, eigenvalues=np.array([]), mode_count=len(fields),
            ell=float(ell),
            mode_energies=np.array([]) if mode_energies is None else mode_energies,
        )

    def base_states(self):
        """Calibrated baseline states on the nodal cloud, shape ``(nf, n, 8)``."""
        out = np.zeros((len(self.freq), self.n, 8), complex)
        for index in range(len(self.freq)):
            matrix, scales = self.scaled_system(index)
            primary = splu(matrix.tocsc()).solve(scales * self._loads[index])
            out[index] = self._reconstruct(primary)
        return out

    def exact_states(self, field, indices):
        """States of the fully re-solved field; verification only, one factorisation each."""
        scale = 1.0 + np.asarray(field, float)
        K, M, Dc, Sc = self.system._build_condensed_blocks(
            self.E, self.eta, np.ones(self.n), None, scale)
        out = []
        for j in np.asarray(indices, int):
            matrix = sparse.csr_matrix(K - self.omega2[j] * M)
            norms = np.sqrt(np.asarray(matrix.multiply(matrix.conjugate()).sum(axis=1)).ravel().real)
            norms = np.where(norms > 1e-30, norms, 1.0)
            scaled = (sparse.diags(1.0 / norms, format="csr") @ matrix).tocsr()
            primary = splu(scaled.tocsc()).solve(self._loads[j] / norms)
            out.append(self.system._reconstruct_state(primary, Dc, Sc))
        return np.asarray(out)
