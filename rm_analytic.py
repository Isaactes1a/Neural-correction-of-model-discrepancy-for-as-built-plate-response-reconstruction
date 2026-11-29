"""Hard-simply-supported Reissner--Mindlin modal reference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .rm_mixed import FIELD_NAMES


@dataclass
class RMAnalyticReference:
    plate: object
    Lx: float = 1.0
    Ly: float = 1.0
    kappa: float = 5.0 / 6.0
    max_mode: int = 15

    def _matrices(self, m: int, n: int, E_scale=1.0, eta_scale=1.0):
        E = self.plate.E * float(E_scale)
        nu, h, rho = self.plate.nu, self.plate.h, self.plate.rho
        D = E * h**3 / (12.0 * (1.0 - nu**2))
        G = E / (2.0 * (1.0 + nu))
        S = self.kappa * G * h
        a, b = m * np.pi / self.Lx, n * np.pi / self.Ly
        c = 0.5 * (1.0 - nu)
        K = np.array(
            [
                [S * (a * a + b * b), -S * a, -S * b],
                [-S * a, D * (a * a + c * b * b) + S, D * 0.5 * (1.0 + nu) * a * b],
                [-S * b, D * 0.5 * (1.0 + nu) * a * b, D * (b * b + c * a * a) + S],
            ],
            dtype=float,
        )
        M = np.diag([rho * h, rho * h**3 / 12.0, rho * h**3 / 12.0])
        return (1.0 + 1j * self.plate.eta * float(eta_scale)) * K, M, a, b, D, S

    def eigenfrequencies(self, count=12, E_scale=1.0):
        rows = []
        for m in range(1, self.max_mode + 1):
            for n in range(1, self.max_mode + 1):
                Kc, M, *_ = self._matrices(m, n, E_scale, 0.0)
                vals = eigh(Kc.real, M, eigvals_only=True)
                for branch, value in enumerate(vals):
                    if value > 0:
                        rows.append((np.sqrt(value) / (2.0 * np.pi), m, n, branch))
        return sorted(rows)[: int(count)]

    def solve(
        self,
        xy,
        frequency_hz: float,
        *,
        E_scale=1.0,
        eta_scale=1.0,
        load_scale=1.0,
    ) -> np.ndarray:
        xy = np.asarray(xy, float)
        x, y = xy[:, 0], xy[:, 1]
        state = np.zeros((len(xy), len(FIELD_NAMES)), dtype=complex)
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        pressure = self.plate.pressure * float(load_scale)
        nu = self.plate.nu
        for m in range(1, self.max_mode + 1, 2):
            for n in range(1, self.max_mode + 1, 2):
                Kc, M, a, b, D, S = self._matrices(m, n, E_scale, eta_scale)
                p_mn = 16.0 * pressure / (m * n * np.pi**2)
                W, X, Y = np.linalg.solve(Kc - omega2 * M, np.array([p_mn, 0.0, 0.0]))
                sx, cx = np.sin(a * x), np.cos(a * x)
                sy, cy = np.sin(b * y), np.cos(b * y)
                w = W * sx * sy
                tx = X * cx * sy
                ty = Y * sx * cy
                damp = 1.0 + 1j * self.plate.eta * float(eta_scale)
                qx = S * damp * (a * W - X) * cx * sy
                qy = S * damp * (b * W - Y) * sx * cy
                mxx = -D * damp * (a * X + nu * b * Y) * sx * sy
                myy = -D * damp * (b * Y + nu * a * X) * sx * sy
                mxy = D * damp * 0.5 * (1.0 - nu) * (b * X + a * Y) * cx * cy
                state += np.column_stack([w, tx, ty, qx, qy, mxx, myy, mxy])
        return state

    def sweep(self, xy, frequencies_hz, **kwargs):
        return np.stack([self.solve(xy, float(f), **kwargs) for f in frequencies_hz])

