"""Mixed first-order Reissner--Mindlin RBF-FD formulation.

The active RM backend uses eight complex nodal fields, ordered as

    (w, theta_x, theta_y, Q_x, Q_y, M_xx, M_yy, M_xy).

Five constitutive equations are collocated at every node.  Three equilibrium
equations are collocated at interior nodes and are replaced by three boundary
conditions at boundary nodes.  Only first-order RBF-FD matrices are used.

The sign convention follows the Reissner--Mindlin energy with
gamma = grad(w) - theta.  With exp(i*omega*t), the strong equations are

    -div(Q) - rho*h*omega**2*w = p,
    -div(M)_x - Q_x - I_r*omega**2*theta_x = 0,
    -div(M)_y - Q_y - I_r*omega**2*theta_y = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr, spsolve

from .physics import Plate, load_numpy


FIELD_NAMES = ("w", "theta_x", "theta_y", "Q_x", "Q_y", "M_xx", "M_yy", "M_xy")
W, TX, TY, QX, QY, MXX, MYY, MXY = range(8)


def _embed(block: sparse.spmatrix, field: int, n: int) -> sparse.csr_matrix:
    """Place an m-by-n scalar-field block in an m-by-(8n) state matrix."""
    blocks = [None] * 8
    blocks[field] = block
    z = sparse.csr_matrix(block.shape)
    return sparse.hstack([b if b is not None else z for b in blocks], format="csr")


def _state_row(n: int, field: int, node: int, coefficient: float = 1.0) -> sparse.csr_matrix:
    return sparse.csr_matrix(
        ([coefficient], ([0], [field * n + int(node)])), shape=(1, 8 * n)
    )


def _linear_state_row(n: int, terms: Iterable[tuple[int, float]], node: int) -> sparse.csr_matrix:
    terms = [(f, float(c)) for f, c in terms if abs(float(c)) > 0]
    return sparse.csr_matrix(
        ([c for _, c in terms], ([0] * len(terms), [f * n + int(node) for f, _ in terms])),
        shape=(1, 8 * n),
    )


@dataclass
class RMMixedOperators:
    """Frequency-independent first-order operators and RM geometry metadata."""

    cloud: object
    bundle: object
    dx: sparse.csr_matrix
    dy: sparse.csr_matrix
    identity: sparse.csr_matrix

    @classmethod
    def from_bundle(cls, cloud, bundle) -> "RMMixedOperators":
        n = cloud.n
        return cls(
            cloud=cloud,
            bundle=bundle,
            dx=bundle.matrix("dx").tocsr(),
            dy=bundle.matrix("dy").tocsr(),
            identity=sparse.eye(n, format="csr"),
        )

    @property
    def n(self) -> int:
        return int(self.cloud.n)

    def diagnostics(self) -> dict[str, float]:
        """Polynomial reproduction and mixed-derivative commutator diagnostics."""
        xy = np.asarray(self.cloud.xy)
        x, y = xy[:, 0], xy[:, 1]
        # These are exact for a polynomial-augmented stencil up to roundoff.
        dx_x = self.dx @ x
        dy_y = self.dy @ y
        dx_y = self.dx @ y
        dy_x = self.dy @ x
        # The commutator is audited on a smooth non-polynomial field because
        # independent local RBF-FD operators are not a mimetic identity by construction.
        u = np.sin(np.pi * x) * np.sin(2.0 * np.pi * y)
        comm = self.dx @ (self.dy @ u) - self.dy @ (self.dx @ u)
        return {
            "dx_x_max_abs": float(np.max(np.abs(dx_x - 1.0))),
            "dy_y_max_abs": float(np.max(np.abs(dy_y - 1.0))),
            "dx_y_max_abs": float(np.max(np.abs(dx_y))),
            "dy_x_max_abs": float(np.max(np.abs(dy_x))),
            "commutator_rel_l2": float(np.linalg.norm(comm) / max(np.linalg.norm(u), 1e-30)),
        }


class RMMixedDirectSystem:
    """Reusable sparse direct frequency-domain RM system."""

    def __init__(self, cfg: dict, cloud, plate: Plate, operators: RMMixedOperators):
        self.cfg = cfg
        self.cloud = cloud
        self.plate = plate
        self.ops = operators
        self.n = cloud.n
        self.nu = float(plate.nu)
        self.kappa = float(cfg.get("physics", {}).get("shear_factor", 5.0 / 6.0))
        self._boundary_nodes = self._boundary_node_map()
        # Compositions are formed from the same first-order operators once.
        # They are not independently fitted higher-derivative RBF-FD stencils.
        self._dxx = (self.ops.dx @ self.ops.dx).tocsr()
        self._dyy = (self.ops.dy @ self.ops.dy).tocsr()
        self._dxy = (self.ops.dx @ self.ops.dy).tocsr()
        self._dyx = (self.ops.dy @ self.ops.dx).tocsr()
        self._full_boundary_cache = self._boundary_rows()
        self._constitutive_cache: dict[tuple[complex, complex], list[sparse.csr_matrix]] = {}
        self._condensed_block_cache: dict[tuple, tuple] = {}

    def _boundary_node_map(self) -> dict[int, list[tuple[str, np.ndarray, np.ndarray]]]:
        out: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for edge, nodes in self.cloud.boundary.items():
            normals = np.asarray(self.cloud.normals[edge])
            tangents = np.asarray(self.cloud.tangents[edge])
            for j, node in enumerate(nodes):
                out.setdefault(int(node), []).append((edge, normals[j], tangents[j]))
        return out

    def _material(self, E_scale: float, eta_scale: float) -> tuple[complex, complex, float]:
        E = self.plate.E * float(E_scale)
        eta = self.plate.eta * float(eta_scale)
        D = E * self.plate.h**3 / (12.0 * (1.0 - self.nu**2))
        G = E / (2.0 * (1.0 + self.nu))
        damp = 1.0 + 1j * eta
        return D * damp, self.kappa * G * self.plate.h * damp, self.plate.rho * self.plate.h**3 / 12.0

    def _material_fields(self, E_scale: float, eta_scale: float, thickness_scale=None,
                         stiffness_scale=None):
        """Return nodal coefficients for optional hidden thickness and stiffness fields.

        The thickness field is used to generate synthetic truth; the stiffness field
        carries the model-form error process of the uncertainty stage.  Both are nodal
        multipliers and default to unity, in which case every array below reduces to
        the original scalar expressions.
        """
        hs = np.ones(self.n) if thickness_scale is None else np.asarray(thickness_scale, float)
        if hs.shape != (self.n,):
            raise ValueError(f"thickness_scale must have shape ({self.n},), got {hs.shape}")
        if np.any(hs <= 0.0):
            raise ValueError("thickness_scale must be strictly positive")
        ss = np.ones(self.n) if stiffness_scale is None else np.asarray(stiffness_scale, float)
        if ss.shape != (self.n,):
            raise ValueError(f"stiffness_scale must have shape ({self.n},), got {ss.shape}")
        if np.any(ss <= 0.0):
            raise ValueError("stiffness_scale must be strictly positive")
        Dc0, Sc0, Ir0 = self._material(E_scale, eta_scale)
        return Dc0 * hs**3 * ss, Sc0 * hs * ss, Ir0 * hs**3, self.plate.m * hs

    def _constitutive_blocks(self, Dc, Sc) -> list[sparse.csr_matrix]:
        n, I, Dx, Dy = self.n, self.ops.identity, self.ops.dx, self.ops.dy
        zero = sparse.csr_matrix((n, n), dtype=complex)
        Dm = Dc * I if np.ndim(Dc) == 0 else sparse.diags(np.asarray(Dc), format="csr")
        Sm = Sc * I if np.ndim(Sc) == 0 else sparse.diags(np.asarray(Sc), format="csr")

        def row(blocks):
            return sparse.hstack([b if b is not None else zero for b in blocks], format="csr")

        # Qx - S(w,x - theta_x) = 0; Qy analogously.
        qx = row([-Sm @ Dx, Sm, None, I, None, None, None, None])
        qy = row([-Sm @ Dy, None, Sm, None, I, None, None, None])
        # Bending resultants from the symmetric rotation gradient.
        mxx = row([None, -Dm @ Dx, -self.nu * Dm @ Dy, None, None, I, None, None])
        myy = row([None, -self.nu * Dm @ Dx, -Dm @ Dy, None, None, None, I, None])
        c = 0.5 * (1.0 - self.nu)
        mxy = row([None, -c * Dm @ Dy, -c * Dm @ Dx, None, None, None, None, I])
        return [qx, qy, mxx, myy, mxy]

    def _equilibrium_blocks(self, frequency_hz: float, mass_scale, thickness_scale=None) -> list[sparse.csr_matrix]:
        n, I, Dx, Dy = self.n, self.ops.identity, self.ops.dx, self.ops.dy
        rows = np.asarray(self.cloud.interior, dtype=int)
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        ms = np.ones(n) if mass_scale is None else np.asarray(mass_scale, float)
        if ms.shape != (n,):
            raise ValueError(f"mass_scale must have shape ({n},), got {ms.shape}")
        _, _, Ir, mass = self._material_fields(1.0, 1.0, thickness_scale)
        Mw = sparse.diags(mass * ms * omega2, format="csr")
        Irm = sparse.diags(Ir, format="csr")
        zero = sparse.csr_matrix((n, n), dtype=complex)

        def row(blocks):
            full = sparse.hstack([b if b is not None else zero for b in blocks], format="csr")
            return full[rows]

        # -div(Q) - omega^2 M w = p
        rw = row([-Mw, None, None, -Dx, -Dy, None, None, None])
        rtx = row([None, -omega2 * Irm, None, -I, None, -Dx, None, -Dy])
        rty = row([None, None, -omega2 * Irm, None, -I, None, -Dy, -Dx])
        return [rw, rtx, rty]

    def _boundary_rows(self) -> list[sparse.csr_matrix]:
        """Three hard-SS/clamped/free equations per unique boundary node."""
        rows: list[sparse.csr_matrix] = []
        n = self.n
        for node in sorted(self._boundary_nodes):
            entries = self._boundary_nodes[node]
            # At a polygon corner use three independent essential conditions.
            if len(entries) > 1:
                rows.extend([_state_row(n, W, node), _state_row(n, TX, node), _state_row(n, TY, node)])
                continue
            edge, normal, tangent = entries[0]
            bc = self.cloud.bc[edge]
            nx, ny = map(float, normal)
            tx, ty = map(float, tangent)
            if bc == "clamped":
                rows.extend([_state_row(n, W, node), _state_row(n, TX, node), _state_row(n, TY, node)])
            elif bc == "simply_supported":
                rows.append(_state_row(n, W, node))
                rows.append(_linear_state_row(n, [(TX, tx), (TY, ty)], node))
                rows.append(
                    _linear_state_row(
                        n,
                        [(MXX, nx * nx), (MYY, ny * ny), (MXY, 2.0 * nx * ny)],
                        node,
                    )
                )
            elif bc == "free":
                rows.append(_linear_state_row(n, [(QX, nx), (QY, ny)], node))
                rows.append(
                    _linear_state_row(
                        n,
                        [(MXX, nx * nx), (MYY, ny * ny), (MXY, 2.0 * nx * ny)],
                        node,
                    )
                )
                rows.append(
                    _linear_state_row(
                        n,
                        [
                            (MXX, -nx * ny),
                            (MYY, nx * ny),
                            (MXY, nx * nx - ny * ny),
                        ],
                        node,
                    )
                )
            else:
                raise ValueError(f"Unsupported RM boundary type: {bc}")
        return rows

    def assemble(
        self,
        frequency_hz: float,
        *,
        E_scale: float = 1.0,
        eta_scale: float = 1.0,
        load_scale: float = 1.0,
        mass_scale=None,
        thickness_scale=None,
        load_spec: dict | None = None,
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        Dc, Sc, _, _ = self._material_fields(E_scale, eta_scale, thickness_scale)
        thickness_key = None if thickness_scale is None else np.asarray(thickness_scale, float).tobytes()
        key = (float(E_scale), float(eta_scale), thickness_key)
        if key not in self._constitutive_cache:
            self._constitutive_cache[key] = self._constitutive_blocks(Dc, Sc)
        blocks = list(self._constitutive_cache[key])
        blocks.extend(self._equilibrium_blocks(frequency_hz, mass_scale, thickness_scale))
        boundary = self._full_boundary_cache
        A = sparse.vstack(blocks + boundary, format="csr", dtype=complex)
        b = np.zeros(A.shape[0], dtype=complex)
        # Five N-node constitutive blocks precede the transverse equilibrium block.
        start = 5 * self.n
        interior = np.asarray(self.cloud.interior, dtype=int)
        spec = load_spec or {"type": "uniform", "amplitude": 1.0}
        pressure = load_numpy(self.cloud.xy, spec, self.plate.pressure * float(load_scale))
        b[start : start + len(interior)] = pressure[interior]
        if A.shape != (8 * self.n, 8 * self.n):
            raise RuntimeError(f"RM block system must be square, got {A.shape} for n={self.n}")
        return A, b

    def assemble_condensed(
        self,
        frequency_hz: float,
        *,
        E_scale: float = 1.0,
        eta_scale: float = 1.0,
        load_scale: float = 1.0,
        mass_scale=None,
        thickness_scale=None,
        stiffness_scale=None,
        load_spec: dict | None = None,
    ) -> tuple[sparse.csr_matrix, np.ndarray, complex, complex]:
        """Statically condense Q and M and assemble a 3N primary system.

        The formulation and reconstructed solution remain eight-field mixed RM;
        condensation only avoids factoring the five algebraic constitutive
        blocks at every frequency.  All second-order actions are compositions
        of the same production Dx/Dy matrices, never independently fitted
        higher-derivative stencils.
        """
        n = self.n
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        ms = np.ones(n) if mass_scale is None else np.asarray(mass_scale, float)
        if ms.shape != (n,):
            raise ValueError(f"mass_scale must have shape ({n},), got {ms.shape}")
        mass_key = None if mass_scale is None else ms.tobytes()
        hs = np.ones(n) if thickness_scale is None else np.asarray(thickness_scale, float)
        if hs.shape != (n,):
            raise ValueError(f"thickness_scale must have shape ({n},), got {hs.shape}")
        thickness_key = None if thickness_scale is None else hs.tobytes()
        ss = np.ones(n) if stiffness_scale is None else np.asarray(stiffness_scale, float)
        if ss.shape != (n,):
            raise ValueError(f"stiffness_scale must have shape ({n},), got {ss.shape}")
        stiffness_key = None if stiffness_scale is None else ss.tobytes()
        cache_key = (float(E_scale), float(eta_scale), mass_key, thickness_key, stiffness_key)
        if cache_key not in self._condensed_block_cache:
            self._condensed_block_cache[cache_key] = self._build_condensed_blocks(
                float(E_scale), float(eta_scale), ms, hs, ss
            )
        K, M, Dc, Sc = self._condensed_block_cache[cache_key]
        A = (K - omega2 * M).tocsr()
        rows = np.asarray(self.cloud.interior, dtype=int)
        b = np.zeros(3 * n, dtype=complex)
        spec = load_spec or {"type": "uniform", "amplitude": 1.0}
        pressure = load_numpy(self.cloud.xy, spec, self.plate.pressure * float(load_scale))
        b[: len(rows)] = pressure[rows]
        return A, b, Dc, Sc

    def _build_condensed_blocks(self, E_scale, eta_scale, mass_scale, thickness_scale,
                                stiffness_scale=None):
        """Build frequency-independent condensed stiffness and mass blocks once."""
        n, I, Dx, Dy = self.n, self.ops.identity, self.ops.dx, self.ops.dy
        Dc, Sc, Ir, mass = self._material_fields(
            E_scale, eta_scale, thickness_scale, stiffness_scale)
        Dm = sparse.diags(Dc, format="csr")
        Sm = sparse.diags(Sc, format="csr")
        Irm = sparse.diags(Ir, format="csr")
        c = 0.5 * (1.0 - self.nu)
        rows = np.asarray(self.cloud.interior, dtype=int)
        zero = sparse.csr_matrix((n, n), dtype=complex)

        def primary_row(blocks, selected=None):
            full = sparse.hstack([b if b is not None else zero for b in blocks], format="csr")
            return full if selected is None else full[selected]

        # Constitutive variables have been substituted into the three balances.
        rw = primary_row([-Dx @ Sm @ Dx - Dy @ Sm @ Dy, Dx @ Sm, Dy @ Sm], rows)
        rtx = primary_row(
            [
                -Sm @ Dx,
                -Dx @ Dm @ Dx - c * Dy @ Dm @ Dy + Sm,
                -self.nu * Dx @ Dm @ Dy - c * Dy @ Dm @ Dx,
            ],
            rows,
        )
        rty = primary_row(
            [
                -Sm @ Dy,
                -c * Dx @ Dm @ Dy - self.nu * Dy @ Dm @ Dx,
                -c * Dx @ Dm @ Dx - Dy @ Dm @ Dy + Sm,
            ],
            rows,
        )

        mass_w = sparse.diags(mass * mass_scale, format="csr")
        mw = primary_row([mass_w, None, None], rows)
        mtx = primary_row([None, Irm, None], rows)
        mty = primary_row([None, None, Irm], rows)

        def prow(field, node, coefficient=1.0):
            return sparse.csr_matrix(
                ([coefficient], ([0], [field * n + int(node)])), shape=(1, 3 * n)
            )

        boundary_rows = []
        for node in sorted(self._boundary_nodes):
            entries = self._boundary_nodes[node]
            if len(entries) > 1:
                boundary_rows.extend([prow(0, node), prow(1, node), prow(2, node)])
                continue
            edge, normal, tangent = entries[0]
            bc = self.cloud.bc[edge]
            nx, ny = map(float, normal); tx, ty = map(float, tangent)
            if bc == "clamped":
                boundary_rows.extend([prow(0, node), prow(1, node), prow(2, node)])
            elif bc == "simply_supported":
                boundary_rows.append(prow(0, node))
                boundary_rows.append(prow(1, node, tx) + prow(2, node, ty))
                # M_nn(theta) = 0 after constitutive substitution.
                mnn_tx = Dm @ (nx * nx * Dx + ny * ny * self.nu * Dx + 2.0 * nx * ny * c * Dy)
                mnn_ty = Dm @ (nx * nx * self.nu * Dy + ny * ny * Dy + 2.0 * nx * ny * c * Dx)
                boundary_rows.append(
                    sparse.hstack(
                        [sparse.csr_matrix((1, n)), mnn_tx.getrow(node), mnn_ty.getrow(node)],
                        format="csr",
                    )
                )
            elif bc == "free":
                # Free boundaries are supported by the full mixed solve.  A
                # condensed free-edge implementation needs derivative traction
                # rows and is intentionally not guessed here.
                raise NotImplementedError("Condensed solve currently supports hard-SS and clamped boundaries")
            else:
                raise ValueError(bc)

        K = sparse.vstack([rw, rtx, rty, *boundary_rows], format="csr", dtype=complex)
        boundary_mass = sparse.csr_matrix((3 * len(self._boundary_nodes), 3 * n), dtype=complex)
        M = sparse.vstack([mw, mtx, mty, boundary_mass], format="csr", dtype=complex)
        if K.shape != (3 * n, 3 * n) or M.shape != K.shape:
            raise RuntimeError(f"Condensed RM blocks must be square, got K={K.shape}, M={M.shape}")
        return K, M, Dc, Sc

    def _reconstruct_state(self, primary, Dc, Sc):
        n, Dx, Dy = self.n, self.ops.dx, self.ops.dy
        w = primary[:n]
        tx = primary[n : 2 * n]
        ty = primary[2 * n :]
        qx = np.asarray(Sc) * (Dx @ w - tx)
        qy = np.asarray(Sc) * (Dy @ w - ty)
        mxx = np.asarray(Dc) * (Dx @ tx + self.nu * (Dy @ ty))
        myy = np.asarray(Dc) * (Dy @ ty + self.nu * (Dx @ tx))
        mxy = np.asarray(Dc) * 0.5 * (1.0 - self.nu) * (Dy @ tx + Dx @ ty)
        return np.column_stack([w, tx, ty, qx, qy, mxx, myy, mxy])

    @staticmethod
    def _scale_rows(A: sparse.csr_matrix, b: np.ndarray):
        norms = np.sqrt(np.asarray(A.multiply(A.conjugate()).sum(axis=1)).ravel().real)
        norms = np.where(norms > 1e-30, norms, 1.0)
        S = sparse.diags(1.0 / norms, format="csr")
        return (S @ A).tocsr(), b / norms, norms

    def solve(self, frequency_hz: float, **kwargs) -> tuple[np.ndarray, dict]:
        method = self.cfg.get("rm_mixed", {}).get("linear_solver", "condensed")
        if method == "condensed":
            A, b, Dc, Sc = self.assemble_condensed(frequency_hz, **kwargs)
            As, bs, _ = self._scale_rows(A, b)
            primary = spsolve(As.tocsc(), bs)
            residual = float(np.linalg.norm(As @ primary - bs) / max(np.linalg.norm(bs), 1e-30))
            state = self._reconstruct_state(primary, Dc, Sc)
            return state, {
                "frequency_hz": float(frequency_hz),
                "relative_scaled_residual": residual,
                "iterations": 1,
                "solver_status": 0,
                "n_nodes": self.n,
                "n_unknowns": 3 * self.n,
                "reconstructed_fields": 8,
                "nnz": int(A.nnz),
                "static_condensation": True,
            }
        A, b = self.assemble(frequency_hz, **kwargs)
        As, bs, _ = self._scale_rows(A, b)
        if method == "lsmr":
            opts = self.cfg.get("rm_mixed", {})
            result = lsmr(
                As,
                bs,
                atol=float(opts.get("lsmr_atol", 1e-11)),
                btol=float(opts.get("lsmr_btol", 1e-11)),
                maxiter=int(opts.get("lsmr_maxiter", 20000)),
            )
            x, iterations, status = result[0], int(result[2]), int(result[1])
        else:
            x = spsolve(As.tocsc(), bs)
            iterations, status = 1, 0
        residual = float(np.linalg.norm(As @ x - bs) / max(np.linalg.norm(bs), 1e-30))
        state = np.column_stack([x[j * self.n : (j + 1) * self.n] for j in range(8)])
        return state, {
            "frequency_hz": float(frequency_hz),
            "relative_scaled_residual": residual,
            "iterations": iterations,
            "solver_status": status,
            "n_nodes": self.n,
            "n_unknowns": 8 * self.n,
            "nnz": int(A.nnz),
        }

    def sweep(self, frequencies_hz, **kwargs) -> tuple[np.ndarray, list[dict]]:
        states, infos = [], []
        for f in np.asarray(frequencies_hz, float):
            state, info = self.solve(float(f), **kwargs)
            states.append(state)
            infos.append(info)
        return np.stack(states), infos

    def residual_components(self, frequency_hz: float, state: np.ndarray, **kwargs) -> dict[str, float]:
        A, b = self.assemble(frequency_hz, **kwargs)
        x = np.concatenate([np.asarray(state)[:, j] for j in range(8)])
        r = A @ x - b
        n, ni = self.n, len(self.cloud.interior)
        slices = {
            "constitutive_shear": slice(0, 2 * n),
            "constitutive_moment": slice(2 * n, 5 * n),
            "equilibrium": slice(5 * n, 5 * n + 3 * ni),
            "boundary": slice(5 * n + 3 * ni, len(r)),
        }
        return {k: float(np.linalg.norm(r[s]) / max(np.sqrt(r[s].size), 1.0)) for k, s in slices.items()}
