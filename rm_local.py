"""Sensor-anchored local calibration fields.

The global calibration family multiplies the elastic modulus, the loss factor and
the pressure by three scalars.  This module replaces each scalar by a nodal field
expanded on sensor-anchored kernels,

    E(x) + i eta(x) ...  ->  m(x) = 1 + sum_i gamma_i phi_i(x)      (complex)
    p(x)                 ->  1 + sum_i theta_i phi_i(x)             (real)

with ``phi_i`` a unit-peak Gaussian centred on sensor ``i``.  ``phi_0 = 1`` is kept
as a constant term, so the parameterisation *nests* the three global scales: the
sub-model with ``gamma_i = theta_i = 0`` for ``i >= 1`` is exactly the present
calibration family.

Affinity
--------
Both hardening coefficients enter the condensed operator as nodal diagonals, and
both the hardening blocks and the pressure vector are linear in those diagonals.
Hence

    A(omega; gamma) = K_base + sum_i gamma_i K_i - omega^2 M,
    b(theta)        = b_0 + sum_i theta_i b_i,

with ``K_i`` the operator assembled from ``phi_i`` alone (no constraint rows) and
``b_i`` the pressure profile of ``phi_i``.  Sensitivities are therefore exact and
free of finite differences:

    dx/dgamma_i = -A^{-1} K_i x,        dx/dtheta_i = A^{-1} b_i.

The same affine blocks feed a reduced model of exactly the form used for the three
global scales, so one 3N-parameter calibration costs a handful of milliseconds once
the basis exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .physics import load_numpy


# --------------------------------------------------------------------------- #
# Sensor-anchored kernels
# --------------------------------------------------------------------------- #


@dataclass
class KernelBasis:
    """Unit-peak Gaussian kernels on the sensor positions, plus a constant term."""

    centres: np.ndarray
    width: float
    phi: np.ndarray          # (n_nodes, n_basis); column 0 is the constant 1
    local: np.ndarray        # boolean mask, True for the sensor-anchored columns

    @property
    def n_basis(self) -> int:
        return int(self.phi.shape[1])

    @property
    def n_local(self) -> int:
        return int(self.local.sum())


def gaussian_basis(system, centres, width: float) -> KernelBasis:
    """Column 0 is the constant field; columns 1..n are unit-peak Gaussians."""
    xy = np.asarray(system.cloud.xy, float)
    centres = np.asarray(centres, float)
    columns = [np.ones(len(xy))]
    for centre in centres:
        r2 = (xy[:, 0] - centre[0]) ** 2 + (xy[:, 1] - centre[1]) ** 2
        columns.append(np.exp(-r2 / (2.0 * float(width) ** 2)))
    phi = np.column_stack(columns)
    local = np.r_[False, np.ones(len(centres), bool)]
    return KernelBasis(centres=centres, width=float(width), phi=phi, local=local)


# --------------------------------------------------------------------------- #
# Condensed assembly with a nodal multiplier
# --------------------------------------------------------------------------- #


def assemble_condensed_nodal(system, multiplier, *, constraint_mode="full"):
    """Condensed 3N stiffness for a nodal complex multiplier field.

    Mirrors ``RMMixedDirectSystem._build_condensed_blocks`` at ``E_scale = eta_scale
    = 1`` but replaces the scalar hardening coefficients by
    ``D0 * (1 + i eta0) * multiplier`` and ``S0 * (1 + i eta0) * multiplier``.

    ``constraint_mode`` selects how the boundary block is treated:

    ``full``          every constraint row, including the ``M_nn`` row, which does
                      depend on the multiplier;
    ``moment_only``   the ``M_nn`` row alone, with zeros where the constant unit
                      rows (``w = 0`` and the tangential rotation) would sit.

    Because the operator is affine in the multiplier, ``full`` at ``m = 1`` plus
    ``sum_j gamma_j`` times ``moment_only`` at ``m = phi_j`` reproduces ``full`` at
    ``m = 1 + sum_j gamma_j phi_j`` exactly.
    """
    if constraint_mode not in ("full", "moment_only", "none"):
        raise ValueError(constraint_mode)
    n, Dx, Dy = system.n, system.ops.dx, system.ops.dy
    nu, c = system.nu, 0.5 * (1.0 - system.nu)
    plate = system.plate
    damp = 1.0 + 1j * float(plate.eta)
    D0 = plate.E * plate.h**3 / (12.0 * (1.0 - nu**2))
    S0 = system.kappa * (plate.E / (2.0 * (1.0 + nu))) * plate.h
    m = np.asarray(multiplier, complex)
    if m.shape != (n,):
        raise ValueError(f"multiplier must have shape ({n},), got {m.shape}")
    Dc, Sc = D0 * damp * m, S0 * damp * m
    Dm = sparse.diags(Dc, format="csr")
    Sm = sparse.diags(Sc, format="csr")
    rows = np.asarray(system.cloud.interior, dtype=int)
    zero = sparse.csr_matrix((n, n), dtype=complex)

    def primary_row(blocks, selected=None):
        full = sparse.hstack([b if b is not None else zero for b in blocks], format="csr")
        return full if selected is None else full[selected]

    rw = primary_row([-Dx @ Sm @ Dx - Dy @ Sm @ Dy, Dx @ Sm, Dy @ Sm], rows)
    rtx = primary_row(
        [-Sm @ Dx, -Dx @ Dm @ Dx - c * Dy @ Dm @ Dy + Sm, -nu * Dx @ Dm @ Dy - c * Dy @ Dm @ Dx], rows
    )
    rty = primary_row(
        [-Sm @ Dy, -c * Dx @ Dm @ Dy - nu * Dy @ Dm @ Dx, -c * Dx @ Dm @ Dx - Dy @ Dm @ Dy + Sm], rows
    )
    blocks = [rw, rtx, rty]
    n_boundary = 3 * len(system._boundary_nodes)
    if constraint_mode == "none":
        blocks.append(sparse.csr_matrix((n_boundary, 3 * n), dtype=complex))
    else:
        unit = sparse.csr_matrix((3 * n, 3 * n), dtype=complex) if constraint_mode == "moment_only" else None
        for node in sorted(system._boundary_nodes):
            entries = system._boundary_nodes[node]
            if len(entries) > 1:
                blocks.extend(_rows_or_zero(unit, [_prow(n, 0, node), _prow(n, 1, node), _prow(n, 2, node)]))
                continue
            edge, normal, tangent = entries[0]
            bc = system.cloud.bc[edge]
            nx, ny = map(float, normal)
            tx, ty = map(float, tangent)
            if bc == "clamped":
                blocks.extend(_rows_or_zero(unit, [_prow(n, 0, node), _prow(n, 1, node), _prow(n, 2, node)]))
            elif bc == "simply_supported":
                blocks.extend(_rows_or_zero(unit, [_prow(n, 0, node)]))
                blocks.extend(_rows_or_zero(unit, [_prow(n, 1, node, tx) + _prow(n, 2, node, ty)]))
                mnn_tx = Dm @ (nx * nx * Dx + ny * ny * nu * Dx + 2.0 * nx * ny * c * Dy)
                mnn_ty = Dm @ (nx * nx * nu * Dy + ny * ny * Dy + 2.0 * nx * ny * c * Dx)
                blocks.append(
                    sparse.hstack(
                        [sparse.csr_matrix((1, n)), mnn_tx.getrow(node), mnn_ty.getrow(node)],
                        format="csr",
                    )
                )
            elif bc == "free":
                raise NotImplementedError("condensed free edges are not supported")
            else:
                raise ValueError(bc)
    return sparse.vstack(blocks, format="csr", dtype=complex)


def _rows_or_zero(zero_block, rows):
    """Return ``rows`` for a full assembly and matching zero rows for a partial one."""
    if zero_block is None:
        return rows
    width = zero_block.shape[1]
    return [sparse.csr_matrix((1, width), dtype=complex) for _ in rows]


def _prow(n: int, field_index: int, node: int, coefficient: float = 1.0) -> sparse.csr_matrix:
    return sparse.csr_matrix(
        ([coefficient], ([0], [field_index * n + int(node)])), shape=(1, 3 * n)
    )


def base_blocks(system):
    """(K at multiplier 1 with every constraint row, M)."""
    n = system.n
    ones = np.ones(n, complex)
    K = assemble_condensed_nodal(system, ones, constraint_mode="full")
    _, M = system._build_condensed_blocks(1.0, 0.0, np.ones(n), np.ones(n))[:2]
    return K, sparse.csr_matrix(M)


# --------------------------------------------------------------------------- #
# Affine model
# --------------------------------------------------------------------------- #


@dataclass
class LocalAffineModel:
    """Condensed operator and load vector affine in the kernel coefficients."""

    system: object
    basis: KernelBasis
    stiffness_blocks: list          # [K_0 = base, K_1..K_n]
    load_blocks: list               # [b_0, b_1..b_n]
    mass: sparse.csr_matrix
    reduced_basis: np.ndarray | None = None
    reduced_stiffness: list | None = None
    reduced_load: list | None = None
    reduced_mass: np.ndarray | None = None
    singular_values: np.ndarray | None = None
    fit_summary: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, system, basis: KernelBasis, *, load_spec=None, verbose=True) -> "LocalAffineModel":
        n = system.n
        K_base, M = base_blocks(system)
        stiffness = [K_base]
        for j in range(1, basis.n_basis):
            stiffness.append(
                assemble_condensed_nodal(system, basis.phi[:, j].astype(complex),
                                         constraint_mode="moment_only")
            )
        spec = load_spec or {"type": "uniform", "amplitude": 1.0}
        rows = np.asarray(system.cloud.interior, dtype=int)
        pressure = load_numpy(system.cloud.xy, spec, system.plate.pressure)
        load = []
        for j in range(basis.n_basis):
            b = np.zeros(3 * n, complex)
            b[: len(rows)] = pressure[rows] * basis.phi[:, j][rows]
            load.append(b)
        if verbose:
            print(f"[local] affine model: {basis.n_basis} kernels x 3 fields = "
                  f"{3 * basis.n_basis} real parameters, {len(stiffness)} stiffness blocks", flush=True)
        return cls(system=system, basis=basis, stiffness_blocks=stiffness, load_blocks=load, mass=M)

    # --------------------------------------------------------------- assemble
    def operator(self, gamma, frequency_hz: float) -> sparse.csr_matrix:
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        A = self.stiffness_blocks[0].copy()
        for j, value in enumerate(np.asarray(gamma, complex)):
            if value != 0.0:
                A = A + value * self.stiffness_blocks[j]
        return (A - omega2 * self.mass).tocsr()

    def rhs(self, theta) -> np.ndarray:
        b = np.array(self.load_blocks[0], complex)
        for j, value in enumerate(np.asarray(theta, float)):
            if value != 0.0:
                b = b + value * self.load_blocks[j]
        return b

    def multiplier(self, gamma) -> np.ndarray:
        """Nodal complex stiffness multiplier ``1 + sum_j gamma_j phi_j``."""
        gamma = np.asarray(gamma, complex)
        m = np.ones(self.system.n, complex)
        for j, value in enumerate(gamma):
            if value != 0.0:
                m = m + value * self.basis.phi[:, j]
        return m

    def material_fields(self, gamma):
        """Nodal hardening coefficients consistent with :meth:`operator`."""
        plate = self.system.plate
        nu = self.system.nu
        D0 = plate.E * plate.h**3 / (12.0 * (1.0 - nu**2))
        S0 = self.system.kappa * (plate.E / (2.0 * (1.0 + nu))) * plate.h
        damp = 1.0 + 1j * float(plate.eta)
        m = self.multiplier(gamma)
        return D0 * damp * m, S0 * damp * m

    def solve(self, frequency_hz: float, gamma, theta) -> np.ndarray:
        A, b = self.operator(gamma, frequency_hz), self.rhs(theta)
        scaled_A, scaled_b, _ = self.system._scale_rows(A, b)
        primary = spsolve(scaled_A.tocsc(), scaled_b)
        Dc, Sc = self.material_fields(gamma)
        return self.system._reconstruct_state(primary, Dc, Sc)

    def sweep(self, frequencies_hz, gamma, theta) -> np.ndarray:
        return np.stack([self.solve(float(f), gamma, theta) for f in np.asarray(frequencies_hz, float)])

    # -------------------------------------------------------------- reduced
    def build_reduced(self, alpha_samples, frequencies_hz, *, rank=None,
                      energy_tolerance=1e-12, threads=1, verbose=True) -> None:
        """Snapshot basis over the supplied (gamma, theta) samples."""
        frequencies = np.asarray(frequencies_hz, float)
        tasks = [(sample[0], sample[1], float(f)) for sample in alpha_samples for f in frequencies]
        if verbose:
            print(f"[local] sampling {len(tasks)} direct solutions "
                  f"({len(alpha_samples)} parameter points x {len(frequencies)} frequencies)", flush=True)
        columns = _solve_snapshots(self, tasks, threads=threads, verbose=verbose)
        snapshots = np.column_stack(columns)
        del columns
        left, singular_values, _ = np.linalg.svd(snapshots, full_matrices=False)
        energy = singular_values**2
        cumulative = np.cumsum(energy) / max(float(energy.sum()), 1e-300)
        if rank is None:
            within = np.nonzero(1.0 - cumulative <= float(energy_tolerance))[0]
            order = int(within[0]) + 1 if within.size else int(singular_values.size)
        else:
            order = int(rank)
        order = max(1, min(order, int(singular_values.size)))
        V = np.ascontiguousarray(left[:, :order])
        del left
        self.reduced_basis = V
        self.singular_values = singular_values
        self.reduced_stiffness = [
            V.conj().T @ (block @ V) for block in self.stiffness_blocks
        ]
        self.reduced_load = [V.conj().T @ b for b in self.load_blocks]
        self.reduced_mass = V.conj().T @ (self.mass @ V)
        if verbose:
            head = np.array2string(singular_values[:8], precision=3, floatmode="unique")
            print(f"[local] reduced rank {order}/{singular_values.size}, "
                  f"energy deficit {1.0 - cumulative[order - 1]:.3e}, sigma {head}", flush=True)

    def reduced_operator(self, gamma, frequency_hz: float) -> np.ndarray:
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        A = self.reduced_stiffness[0].copy()
        for j, value in enumerate(np.asarray(gamma, complex)):
            if value != 0.0:
                A = A + value * self.reduced_stiffness[j]
        return A - omega2 * self.reduced_mass

    def reduced_rhs(self, theta) -> np.ndarray:
        b = np.array(self.reduced_load[0], complex)
        for j, value in enumerate(np.asarray(theta, float)):
            if value != 0.0:
                b = b + value * self.reduced_load[j]
        return b

    def solve_reduced(self, frequency_hz: float, gamma, theta) -> np.ndarray:
        coefficients = np.linalg.solve(self.reduced_operator(gamma, frequency_hz), self.reduced_rhs(theta))
        primary = self.reduced_basis @ coefficients
        Dc, Sc = self.material_fields(gamma)
        return self.system._reconstruct_state(primary, Dc, Sc)

    def sweep_reduced(self, frequencies_hz, gamma, theta, operator) -> np.ndarray:
        nodal = [self.solve_reduced(float(f), gamma, theta) for f in np.asarray(frequencies_hz, float)]
        return np.stack([operator.apply(state) for state in nodal])

    # ------------------------------------------------------------ sensitivity
    def sensitivities(self, frequency_hz: float, gamma, theta, operator):
        """Exact d(sensor response)/d(parameter) at one frequency.

        Uses the affine structure: no finite differences and no extra factorisation
        beyond one reduced solve per sensor row.
        """
        m = self.reduced_basis.shape[1]
        Ared = self.reduced_operator(gamma, frequency_hz)
        bred = self.reduced_rhs(theta)
        coefficients = np.linalg.solve(Ared, bred)
        H = operator.matrix @ self.reduced_basis[: self.system.n, :]   # (n_sensor, m)
        n_observations = H.shape[0]
        # row_i of ``adjoint`` is e_i^H H Ared^{-1}: one transposed solve per sensor row.
        # Ared is not symmetric, so the plain transpose (not the conjugate transpose)
        # is what turns A^{-1} into a solve on the left.
        adjoint = np.linalg.solve(Ared.T, H.T).T                        # (n_sensor, m)
        jac_gamma = np.empty((n_observations, self.basis.n_basis), complex)
        for j in range(self.basis.n_basis):
            jac_gamma[:, j] = -(adjoint @ (self.reduced_stiffness[j] @ coefficients))
        jac_theta = np.empty((n_observations, self.basis.n_basis), complex)
        for j in range(self.basis.n_basis):
            jac_theta[:, j] = adjoint @ self.reduced_load[j]
        return jac_gamma, jac_theta


def _solve_snapshots(model: LocalAffineModel, tasks, *, threads: int = 1, verbose: bool = True):
    def work(task):
        gamma, theta, frequency = task
        A, b = model.operator(gamma, frequency), model.rhs(theta)
        scaled_A, scaled_b, _ = model.system._scale_rows(A, b)
        return spsolve(scaled_A.tocsc(), scaled_b)

    if threads and int(threads) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=int(threads)) as pool:
            return list(pool.map(work, tasks, chunksize=1))
    columns = []
    step = max(1, len(tasks) // 10)
    for index, task in enumerate(tasks):
        columns.append(work(task))
        if verbose and (index + 1) % step == 0:
            print(f"[local]   snapshot {index + 1}/{len(tasks)}", flush=True)
    return columns
