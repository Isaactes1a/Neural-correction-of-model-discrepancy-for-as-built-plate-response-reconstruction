"""Forward-model interface for the calibration stage.

The calibration stage needs exactly one thing from the uniform plate: the
sensor-space response as a function of the three scales.  Any object that
implements

    sweep(xy, frequencies_hz, *, E_scale, eta_scale, load_scale)
        -> ndarray of shape (n_frequency, n_point, 8)

can serve as that reference; the calibrated full-field prior and the
correction residual are evaluated by the RBF-FD system independently of it.
This module supplies three implementations of the same signature:

    analytic_modal  RMAnalyticReference   closed-form Navier series (rm_analytic)
    direct_rbffd    RMDirectReference     the production RBF-FD system itself
    rom             RMRomReference        reduced model of that same system

``resolve_forward_reference`` selects one from a calibration settings block, so
a calibrator names a response rather than a solver.

Reduced model
-------------
The condensed calibration operator is exactly affine in the two material
scales.  Both hardening coefficients are proportional to ``E_scale`` and to the
damping factor ``1 + i*eta*eta_scale``, while the essential-constraint rows and
the mass matrix carry neither:

    A(omega; E_s, eta_s) = E_s * (1 + i*eta*eta_s) * A_stiff + A_const
                           - omega**2 * M

The load scale multiplies only the right-hand side.  The modes therefore change
amplitude and damping with the scales but not shape, so the response of the
restricted family lives in a low-dimensional subspace.  ``RMRomReference``
samples direct solutions over a box of scales and a frequency band, forms the
subspace from their singular value decomposition, and solves the projected
``m``-by-``m`` system online.  It returns the same eight fields as the direct
solver because it reuses that solver's reconstruction step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .observations import ObservationOperator
from .rm_mixed import RMMixedDirectSystem

SOLVERS = ("analytic_modal", "direct_rbffd", "rom")


class RMDirectReference:
    """The production RBF-FD system exposed as a calibration reference."""

    def __init__(self, system: RMMixedDirectSystem):
        self.system = system
        self._operators: dict[bytes, ObservationOperator] = {}

    def operator(self, xy) -> ObservationOperator:
        xy = np.ascontiguousarray(np.asarray(xy, float))
        key = xy.tobytes()
        operator = self._operators.get(key)
        if operator is None:
            operator = ObservationOperator.from_coordinates(self.system.cloud.xy, xy)
            self._operators[key] = operator
        return operator

    def sweep(self, xy, frequencies_hz, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0):
        states, _ = self.system.sweep(
            frequencies_hz,
            E_scale=float(E_scale),
            eta_scale=float(eta_scale),
            load_scale=float(load_scale),
        )
        operator = self.operator(xy)
        return np.stack([operator.apply(state) for state in states])


def resolve_forward_reference(
    settings: dict,
    system: RMMixedDirectSystem,
    *,
    analytic_reference=None,
    rom_reference=None,
    default: str = "analytic_modal",
):
    """Return the reference named by ``settings['solver']``.

    Each implementation is checked only when it is requested, so a missing
    object is reported against its own name.
    """
    kind = str(settings.get("solver", default))
    if kind == "analytic_modal":
        if analytic_reference is None:
            raise ValueError("analytic_modal calibration requires analytic_reference")
        return analytic_reference
    if kind == "rom":
        if rom_reference is None:
            raise ValueError("rom calibration requires rom_reference (see RMRomReference.build)")
        return rom_reference
    if kind == "direct_rbffd":
        return RMDirectReference(system)
    raise ValueError(f"Unknown calibration forward model '{kind}'; expected one of {SOLVERS}")


@dataclass
class RMRomReference:
    """Affine-parametric reduced model of the mixed RBF-FD calibration system."""

    system: RMMixedDirectSystem
    basis: np.ndarray
    reduced_stiff: np.ndarray
    reduced_constraint: np.ndarray
    reduced_mass: np.ndarray
    reduced_load: np.ndarray
    singular_values: np.ndarray
    alpha_box: dict
    build_frequencies: np.ndarray
    build_alpha: np.ndarray
    retained_energy_deficit: float
    stiff_operator: sparse.csr_matrix = field(default=None, repr=False)
    constraint_operator: sparse.csr_matrix = field(default=None, repr=False)
    mass_operator: sparse.csr_matrix = field(default=None, repr=False)
    load_vector: np.ndarray = field(default=None, repr=False)
    operators: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        system: RMMixedDirectSystem,
        *,
        frequencies_hz: Sequence[float],
        E_scale_grid: Sequence[float],
        eta_scale_grid: Sequence[float],
        alpha_box: dict | None = None,
        rank: int | None = None,
        energy_tolerance: float = 1e-14,
        threads: int = 1,
        verbose: bool = True,
        snapshots_out: dict | None = None,
    ) -> "RMRomReference":
        """Sample direct solutions and form the reduced basis.

        ``E_scale_grid`` and ``eta_scale_grid`` are crossed.  The load scale is
        not sampled: it multiplies only the right-hand side, so the reduced
        model is exact in it for any value.
        """
        frequencies = np.asarray(frequencies_hz, float)
        E_grid = np.asarray(E_scale_grid, float)
        eta_grid = np.asarray(eta_scale_grid, float)

        stiff, constraint, mass = _affine_operators(system)
        load_vector = system.assemble_condensed(float(frequencies.min()), load_scale=1.0)[1]

        alphas = np.array([[float(e), float(t)] for e in E_grid for t in eta_grid])
        tasks = [
            (float(alphas[i, 0]), float(alphas[i, 1]), float(f))
            for i in range(len(alphas))
            for f in frequencies
        ]
        if verbose:
            print(
                f"[rom] sampling {len(tasks)} direct solutions "
                f"({len(alphas)} scale points x {len(frequencies)} frequencies)",
                flush=True,
            )
        columns = _solve_snapshots(system, tasks, threads=threads, verbose=verbose)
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
        deficit = float(1.0 - cumulative[order - 1])
        basis = np.ascontiguousarray(left[:, :order])
        del left

        reduced_stiff = basis.conj().T @ (stiff @ basis)
        reduced_constraint = basis.conj().T @ (constraint @ basis)
        reduced_mass = basis.conj().T @ (mass @ basis)
        reduced_load = basis.conj().T @ load_vector

        if verbose:
            head = np.array2string(singular_values[:8], precision=3, floatmode="unique")
            print(
                f"[rom] basis rank {order}/{singular_values.size}, retained energy deficit {deficit:.3e}, "
                f"leading singular values {head}",
                flush=True,
            )
        if snapshots_out is not None:
            snapshots_out["singular_values"] = singular_values
            snapshots_out["snapshot_count"] = int(singular_values.size)

        box = alpha_box or {
            "E_scale": [float(E_grid.min()), float(E_grid.max())],
            "eta_scale": [float(eta_grid.min()), float(eta_grid.max())],
        }
        return cls(
            system=system,
            basis=basis,
            reduced_stiff=reduced_stiff,
            reduced_constraint=reduced_constraint,
            reduced_mass=reduced_mass,
            reduced_load=reduced_load,
            singular_values=singular_values,
            alpha_box=box,
            build_frequencies=frequencies,
            build_alpha=alphas,
            retained_energy_deficit=deficit,
            stiff_operator=stiff,
            constraint_operator=constraint,
            mass_operator=mass,
            load_vector=load_vector,
        )

    # ---------------------------------------------------------------- variants
    def truncate(self, rank: int) -> "RMRomReference":
        """Return the same model projected onto its leading ``rank`` directions."""
        rank = max(1, min(int(rank), int(self.basis.shape[1])))
        basis = np.ascontiguousarray(self.basis[:, :rank])
        cumulative = np.cumsum(self.singular_values**2)
        cumulative /= max(float(cumulative[-1]), 1e-300)
        return RMRomReference(
            system=self.system,
            basis=basis,
            reduced_stiff=basis.conj().T @ (self.stiff_operator @ basis),
            reduced_constraint=basis.conj().T @ (self.constraint_operator @ basis),
            reduced_mass=basis.conj().T @ (self.mass_operator @ basis),
            reduced_load=basis.conj().T @ self.load_vector,
            singular_values=self.singular_values,
            alpha_box=self.alpha_box,
            build_frequencies=self.build_frequencies,
            build_alpha=self.build_alpha,
            retained_energy_deficit=float(1.0 - cumulative[rank - 1]),
            stiff_operator=self.stiff_operator,
            constraint_operator=self.constraint_operator,
            mass_operator=self.mass_operator,
            load_vector=self.load_vector,
        )

    # ----------------------------------------------------------------- online
    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    def damping(self, eta_scale: float) -> complex:
        return 1.0 + 1j * float(self.system.plate.eta) * float(eta_scale)

    def reduced_system(self, frequency_hz: float, E_scale: float, eta_scale: float) -> np.ndarray:
        omega2 = (2.0 * np.pi * float(frequency_hz)) ** 2
        gain = float(E_scale) * self.damping(eta_scale)
        return gain * self.reduced_stiff + self.reduced_constraint - omega2 * self.reduced_mass

    def primary(self, frequency_hz: float, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0) -> np.ndarray:
        """Reduced primary solution (w, theta_x, theta_y) on the nodal cloud."""
        coefficients = np.linalg.solve(self.reduced_system(frequency_hz, E_scale, eta_scale), self.reduced_load)
        return float(load_scale) * (self.basis @ coefficients)

    def solve_nodes(self, frequency_hz: float, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0) -> np.ndarray:
        """Reduced solution reconstructed to the eight mixed fields on the cloud."""
        primary = self.primary(frequency_hz, E_scale=E_scale, eta_scale=eta_scale, load_scale=load_scale)
        Dc, Sc, _ = self.system._material(float(E_scale), float(eta_scale))
        return self.system._reconstruct_state(primary, Dc, Sc)

    def sweep_nodes(self, frequencies_hz, **scales) -> np.ndarray:
        return np.stack([self.solve_nodes(float(f), **scales) for f in np.asarray(frequencies_hz, float)])

    def solve(self, xy, frequency_hz: float, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0) -> np.ndarray:
        """Single-frequency entry point, matching ``RMAnalyticReference.solve``."""
        state = self.solve_nodes(
            float(frequency_hz), E_scale=E_scale, eta_scale=eta_scale, load_scale=load_scale
        )
        return self.operator(xy).apply(state)

    def operator(self, xy) -> ObservationOperator:
        xy = np.ascontiguousarray(np.asarray(xy, float))
        key = xy.tobytes()
        operator = self.operators.get(key)
        if operator is None:
            operator = ObservationOperator.from_coordinates(self.system.cloud.xy, xy)
            self.operators[key] = operator
        return operator

    def sweep(self, xy, frequencies_hz, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0) -> np.ndarray:
        """Calibration-interface entry point: eight fields interpolated at ``xy``."""
        nodal = self.sweep_nodes(frequencies_hz, E_scale=E_scale, eta_scale=eta_scale, load_scale=load_scale)
        operator = self.operator(xy)
        return np.stack([operator.apply(state) for state in nodal])

    # ----------------------------------------------------------- certificates
    def certificate(self, frequencies_hz, *, E_scale=1.0, eta_scale=1.0, load_scale=1.0) -> dict:
        """Defect of the reduced solution in the full discrete system.

        ``relative_residual`` is the row-scaled norm of ``A x_rom - b`` against
        ``b``, measured in the same scaling the direct solver uses.  It is
        available without a direct solve, so it can be monitored at run time.
        """
        frequencies = np.asarray(frequencies_hz, float)
        rows = []
        for f in frequencies:
            primary = self.primary(f, E_scale=E_scale, eta_scale=eta_scale, load_scale=load_scale)
            A, b = self.system.assemble_condensed(
                float(f), E_scale=float(E_scale), eta_scale=float(eta_scale), load_scale=float(load_scale)
            )[:2]
            residual = A @ primary - b
            scaled_A, scaled_b, _ = self.system._scale_rows(A, b)
            rows.append(
                {
                    "frequency_hz": float(f),
                    "relative_residual": float(
                        np.linalg.norm(scaled_A @ primary - scaled_b) / max(np.linalg.norm(scaled_b), 1e-30)
                    ),
                    "raw_relative_residual": float(
                        np.linalg.norm(residual) / max(np.linalg.norm(b), 1e-30)
                    ),
                }
            )
        values = np.array([r["relative_residual"] for r in rows])
        return {
            "frequencies_hz": [float(f) for f in frequencies],
            "relative_residual": [float(v) for v in values],
            "relative_residual_max": float(values.max()) if values.size else 0.0,
            "relative_residual_median": float(np.median(values)) if values.size else 0.0,
            "out_of_box": self.out_of_box(E_scale, eta_scale),
            "rank": self.rank,
            "per_frequency": rows,
        }

    def out_of_box(self, E_scale: float, eta_scale: float) -> list[str]:
        flags = []
        for name, value in (("E_scale", E_scale), ("eta_scale", eta_scale)):
            lo, hi = self.alpha_box.get(name, (-np.inf, np.inf))
            if float(value) < float(lo) or float(value) > float(hi):
                flags.append(f"{name}={float(value):.4f} outside [{lo}, {hi}]")
        return flags

    def describe(self) -> dict:
        return {
            "solver": "rom",
            "rank": self.rank,
            "snapshot_count": int(self.singular_values.size),
            "scale_points": int(len(self.build_alpha)),
            "build_frequencies_hz": [float(f) for f in np.asarray(self.build_frequencies, float)],
            "alpha_box": self.alpha_box,
            "retained_energy_deficit": self.retained_energy_deficit,
            "singular_values": [float(s) for s in self.singular_values[:16]],
            "n_nodes": int(self.system.n),
        }

    # ------------------------------------------------------------ persistence
    def save(self, path) -> None:
        np.savez_compressed(
            Path(path),
            basis=self.basis,
            singular_values=self.singular_values,
            build_frequencies_hz=np.asarray(self.build_frequencies, float),
            build_alpha=np.asarray(self.build_alpha, float),
            retained_energy_deficit=np.asarray(self.retained_energy_deficit, float),
            E_box=np.asarray(self.alpha_box["E_scale"], float),
            eta_box=np.asarray(self.alpha_box["eta_scale"], float),
        )

    @classmethod
    def load(cls, system: RMMixedDirectSystem, path) -> "RMRomReference":
        """Rebuild the reduced matrices from a saved basis and the live operators."""
        with np.load(Path(path)) as handle:
            basis = np.asarray(handle["basis"])
            singular_values = np.asarray(handle["singular_values"])
            build_frequencies = np.asarray(handle["build_frequencies_hz"], float)
            build_alpha = np.asarray(handle["build_alpha"], float)
            deficit = float(handle["retained_energy_deficit"])
            box = {
                "E_scale": [float(v) for v in np.atleast_1d(handle["E_box"])],
                "eta_scale": [float(v) for v in np.atleast_1d(handle["eta_box"])],
            }
        stiff, constraint, mass = _affine_operators(system)
        load_vector = system.assemble_condensed(float(build_frequencies.min()), load_scale=1.0)[1]
        return cls(
            system=system,
            basis=basis,
            reduced_stiff=basis.conj().T @ (stiff @ basis),
            reduced_constraint=basis.conj().T @ (constraint @ basis),
            reduced_mass=basis.conj().T @ (mass @ basis),
            reduced_load=basis.conj().T @ load_vector,
            singular_values=singular_values,
            alpha_box=box,
            build_frequencies=build_frequencies,
            build_alpha=build_alpha,
            retained_energy_deficit=deficit,
            stiff_operator=stiff,
            constraint_operator=constraint,
            mass_operator=mass,
            load_vector=load_vector,
        )


# --------------------------------------------------------------------- helpers


def _affine_operators(system: RMMixedDirectSystem):
    """Split the condensed operator into stiffness, constraint and mass blocks.

    ``E_scale = 0`` zeroes both hardening coefficients, so the surviving rows
    are exactly the essential-constraint rows; subtracting them from the
    unit-scale operator leaves the part that carries the two scalar gains.
    """
    ones = np.ones(system.n, float)
    zero_K = system._build_condensed_blocks(0.0, 0.0, ones, ones)[0]
    unit_K, unit_M = system._build_condensed_blocks(1.0, 0.0, ones, ones)[:2]
    constraint = sparse.csr_matrix(zero_K)
    return sparse.csr_matrix(unit_K - constraint), constraint, sparse.csr_matrix(unit_M)


def _solve_snapshots(system, tasks, *, threads: int = 1, verbose: bool = True):
    """Solve one right-hand side per ``(E_scale, eta_scale, frequency)`` task."""
    for E, eta in sorted({(t[0], t[1]) for t in tasks}):
        system.assemble_condensed(tasks[0][2], E_scale=E, eta_scale=eta)

    def work(task):
        E, eta, f = task
        A, b = system.assemble_condensed(f, E_scale=E, eta_scale=eta, load_scale=1.0)[:2]
        scaled_A, scaled_b, _ = system._scale_rows(A, b)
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
            print(f"[rom]   snapshot {index + 1}/{len(tasks)}", flush=True)
    return columns


def rom_cache_key(system: RMMixedDirectSystem, calibration: dict, band, scale_points: int, rank) -> str:
    """Identity of a reduced basis: cloud, material, parameter box, band and sampling."""
    import hashlib
    import json as _json

    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(system.cloud.xy, float).tobytes())
    plate = system.plate
    digest.update(
        np.asarray([plate.E, plate.h, plate.rho, plate.nu, plate.eta, system.kappa], float).tobytes()
    )
    bounds = calibration.get("bounds", {})
    payload = {
        "bounds": {k: [float(v[0]), float(v[1])] for k, v in bounds.items()},
        "band": band,
        "scale_points": int(scale_points),
        "rank": rank,
        "energy_tolerance": float((calibration.get("rom") or {}).get("energy_tolerance", 1e-14)),
        "n_nodes": int(system.n),
    }
    digest.update(_json.dumps(payload, sort_keys=True, default=str).encode())
    return digest.hexdigest()[:16]


def rom_reference_for(
    system: RMMixedDirectSystem,
    settings: dict,
    *,
    cache_dir=None,
    default: str = "analytic_modal",
    verbose: bool = True,
):
    """Return the reduced reference named by ``settings``, or ``None``.

    The basis is cached on disk because it costs one direct solve per snapshot
    while the model itself is cheap; a second run over the same parameter box
    and band rebuilds only the reduced projections.
    """
    if str(settings.get("solver", default)) != "rom":
        return None
    rom_settings = dict(settings.get("rom", {}) or {})
    bounds = settings.get("bounds", {})
    E_lo, E_hi = bounds.get("E_scale", [0.9, 1.1])
    eta_lo, eta_hi = bounds.get("eta_scale", [0.5, 2.0])
    count = int(rom_settings.get("scale_points", 3))
    rank = rom_settings.get("rank")
    band = rom_settings.get("band_hz")
    if band is None and rom_settings.get("frequencies_hz") is None and settings.get("frequencies_hz"):
        band = {"frequencies_hz": list(settings["frequencies_hz"])}

    key = rom_cache_key(system, settings, band, count, rank)
    if cache_dir is None:
        reference = RMRomReference.build(
            system,
            frequencies_hz=np.asarray(
                rom_settings.get("frequencies_hz", settings.get("frequencies_hz", [])), float
            ),
            E_scale_grid=np.unique(np.r_[np.linspace(float(E_lo), float(E_hi), count), 1.0]),
            eta_scale_grid=np.unique(np.r_[np.linspace(float(eta_lo), float(eta_hi), count), 1.0]),
            alpha_box={"E_scale": [float(E_lo), float(E_hi)], "eta_scale": [float(eta_lo), float(eta_hi)]},
            rank=rank,
            energy_tolerance=float(rom_settings.get("energy_tolerance", 1e-14)),
            threads=int(rom_settings.get("threads", 1)),
            verbose=verbose,
        )
        return reference

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"rom_{key}.npz"
    if path.exists():
        if verbose:
            print(f"[rom] loading cached basis {path.name}", flush=True)
        return RMRomReference.load(system, path)

    reference = build_rom_reference(
        system,
        settings,
        band=band if isinstance(band, dict) and "min_hz" in band else None,
        scale_points=count,
        threads=int(rom_settings.get("threads", 8)),
        rank=rank,
        energy_tolerance=float(rom_settings.get("energy_tolerance", 1e-14)),
        verbose=verbose,
    )
    reference.save(path)
    if verbose:
        print(f"[rom] cached basis written to {path}", flush=True)
    return reference


def build_rom_reference(
    system,
    calibration: dict,
    *,
    band: dict | None = None,
    scale_points: int = 3,
    threads: int = 8,
    rank: int | None = None,
    energy_tolerance: float = 1e-14,
    verbose: bool = True,
    snapshots_out: dict | None = None,
) -> RMRomReference:
    """Build a ROM reference from a calibration settings block.

    The scale grid crosses ``scale_points`` levels of each material scale with
    the nominal point, and the frequency grid is either the calibration
    frequencies or the response band, so the reduced model covers exactly the
    interval the calibration reads.
    """
    settings = dict(calibration.get("rom", {}) or {})
    bounds = calibration.get("bounds", {})
    E_lo, E_hi = bounds.get("E_scale", [0.9, 1.1])
    eta_lo, eta_hi = bounds.get("eta_scale", [0.5, 2.0])
    count = int(settings.get("scale_points", scale_points))
    E_grid = np.unique(np.r_[np.linspace(float(E_lo), float(E_hi), count), 1.0])
    eta_grid = np.unique(np.r_[np.linspace(float(eta_lo), float(eta_hi), count), 1.0])

    band = settings.get("band_hz", band)
    if band:
        bands = band if isinstance(band, (list, tuple)) else [band]
        pieces = []
        for item in bands:
            step = float(item.get("step_hz", 2.5))
            pieces.append(np.arange(float(item["min_hz"]), float(item["max_hz"]) + 1e-9, step))
        frequencies = np.unique(np.concatenate(pieces))
    else:
        frequencies = np.asarray(settings.get("frequencies_hz", calibration.get("frequencies_hz", [])), float)
    if frequencies.size == 0:
        raise ValueError("ROM build needs at least one frequency")

    return RMRomReference.build(
        system,
        frequencies_hz=frequencies,
        E_scale_grid=E_grid,
        eta_scale_grid=eta_grid,
        alpha_box={"E_scale": [float(E_lo), float(E_hi)], "eta_scale": [float(eta_lo), float(eta_hi)]},
        rank=rank if rank is not None else settings.get("rank"),
        energy_tolerance=float(settings.get("energy_tolerance", energy_tolerance)),
        threads=int(settings.get("threads", threads)),
        verbose=verbose,
        snapshots_out=snapshots_out,
    )
