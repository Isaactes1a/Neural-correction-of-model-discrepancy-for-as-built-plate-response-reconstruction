"""Bayesian parameter/noise calibration for mixed RM sensor FRFs."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp

from .observations import ObservationOperator, ObservationSet, convert_response_type
from .rm_forward import resolve_forward_reference


PARAMETER_NAMES = ("E_scale", "eta_scale", "load_scale")


def circular_complex_gaussian_nll(residual, sigma):
    """Negative log likelihood up to the constant pi term.

    ``sigma`` is complex RMS, so each Cartesian component has variance
    sigma**2 / 2 and E[|epsilon|**2] = sigma**2.
    """
    residual = np.asarray(residual, complex)
    sigma = np.maximum(np.asarray(sigma, float), 1e-30)
    return float(np.sum(np.abs(residual) ** 2 / sigma**2 + 2.0 * np.log(sigma)))


def circular_complex_excess_variance_ratio(mean_abs_rho_squared):
    """Estimate ``tau**2`` when ``rho`` is scaled by its complex RMS.

    For circular complex measurement noise, ``E[|rho|**2] = 1``.  An
    independent circular complex discrepancy with RMS ratio ``tau`` therefore
    gives ``E[|rho|**2] = 1 + tau**2``.
    """
    second_moment = float(mean_abs_rho_squared)
    if not np.isfinite(second_moment) or second_moment < 0.0:
        raise ValueError("mean_abs_rho_squared must be finite and non-negative")
    return max(0.0, second_moment - 1.0)


def log_normal_prior_nll(log_values, log_means, log_std):
    """Negative log-density up to constants for independent log parameters."""
    values = np.asarray(log_values, float)
    means = np.asarray(log_means, float)
    std = np.asarray(log_std, float)
    if np.any(std <= 0):
        raise ValueError("Log-prior standard deviations must be positive")
    return 0.5 * float(np.sum(((values - means) / std) ** 2))


def laplace_covariance_from_inverse_hessian(inverse_hessian, floor=1e-10):
    covariance = np.asarray(inverse_hessian, float)
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    clipped = np.maximum(values, float(floor))
    return (vectors * clipped) @ vectors.T, values


@dataclass
class ParameterPosterior:
    parameter_names: list[str]
    sensor_ids: list[str]
    map_transformed: np.ndarray
    mean_transformed: np.ndarray
    covariance_transformed: np.ndarray
    samples_transformed: np.ndarray
    diagnostics: dict[str, Any]
    measurement_ids: list[str]

    @property
    def map_parameters(self):
        values = np.exp(self.map_transformed[:3])
        return dict(zip(PARAMETER_NAMES, map(float, values)))

    @property
    def mean_parameters(self):
        values = np.mean(np.exp(self.samples_transformed[:, :3]), axis=0)
        return dict(zip(PARAMETER_NAMES, map(float, values)))

    @property
    def noise_map(self):
        return dict(zip(self.sensor_ids, map(float, np.exp(self.map_transformed[3:]))))

    def credible_intervals(self, probability=0.95):
        tail = 0.5 * (1.0 - float(probability))
        physical = np.exp(self.samples_transformed)
        lower, upper = np.quantile(physical, [tail, 1.0 - tail], axis=0)
        names = list(PARAMETER_NAMES) + [f"noise:{sid}" for sid in self.sensor_ids]
        return {name: [float(lo), float(hi)] for name, lo, hi in zip(names, lower, upper)}

    def as_dict(self):
        return {
            "map_parameters": self.map_parameters,
            "mean_parameters": self.mean_parameters,
            "noise_map": self.noise_map,
            "credible_intervals_95": self.credible_intervals(),
            "diagnostics": self.diagnostics,
            "n_samples": int(len(self.samples_transformed)),
            "measurement_count": int(len(self.measurement_ids)),
        }


class BayesianRMCalibrator:
    """MAP/Laplace RM calibration with a transparent MCMC fallback."""

    def __init__(self, system, settings: dict, analytic_reference=None, seed=1201, rom_reference=None):
        self.system = system
        self.settings = settings
        self.analytic = analytic_reference
        self.rom = rom_reference
        self.seed = int(seed)
        self._observations: ObservationSet | None = None
        self._reference = None
        self.posterior: ParameterPosterior | None = None

    def reference(self):
        """Resolve the calibration forward model named by the settings."""
        if self._reference is None:
            self._reference = resolve_forward_reference(
                self.settings,
                self.system,
                analytic_reference=self.analytic,
                rom_reference=self.rom,
                default="analytic_modal",
            )
        return self._reference

    def _prepare(self, observations):
        d = convert_response_type(observations.table, "displacement")
        d = d[(d.split == "train") & (d.quality_flag.str.lower().isin(["good", "ok", "use"]))].copy()
        requested = self.settings.get("frequencies_hz")
        if requested:
            requested = np.asarray(requested, float)
            d = d[[np.any(np.isclose(f, requested)) for f in d.frequency_hz.to_numpy(float)]]
        if d.empty:
            raise ValueError("No usable training observations for Bayesian calibration")
        sensor_ids = sorted(d.sensor_id.unique())
        coords = np.array(
            [[d.loc[d.sensor_id == sid, "x"].iloc[0], d.loc[d.sensor_id == sid, "y"].iloc[0]] for sid in sensor_ids]
        )
        frequencies = np.sort(d.frequency_hz.unique())
        sid_index = {sid: i for i, sid in enumerate(sensor_ids)}
        f_index = {float(f): i for i, f in enumerate(frequencies)}
        row_sensor = np.array([sid_index[sid] for sid in d.sensor_id], int)
        row_frequency = np.array([f_index[float(f)] for f in d.frequency_hz], int)
        measured = d.real_response.to_numpy(float) + 1j * d.imag_response.to_numpy(float)
        base_noise = np.empty(len(sensor_ids), float)
        for i, sid in enumerate(sensor_ids):
            g = d[d.sensor_id == sid]
            finite = g.noise_std.to_numpy(float)
            finite = finite[np.isfinite(finite) & (finite > 0)]
            signal_rms = np.sqrt(np.mean(g.real_response.to_numpy() ** 2 + g.imag_response.to_numpy() ** 2))
            base_noise[i] = float(np.median(finite)) if len(finite) else 0.03 * max(signal_rms, 1e-30)
        return d, sensor_ids, coords, frequencies, row_sensor, row_frequency, measured, base_noise

    def _predict_grid(self, coords, frequencies, physical):
        return self.reference().sweep(coords, frequencies, **physical)[:, :, 0]

    def fit(self, observations: ObservationSet):
        prepared = self._prepare(observations)
        d, sensor_ids, coords, frequencies, row_sensor, row_frequency, measured, base_noise = prepared
        priors = self.settings.get("priors", {})
        prior_sd = np.array(
            [
                float(priors.get("E_log_sd", 0.05)),
                float(priors.get("eta_log_sd", 0.35)),
                float(priors.get("load_log_sd", 0.10)),
            ]
        )
        noise_log_sd = float(priors.get("noise_log_sd", 0.5))
        bounds_cfg = self.settings.get("bounds", {})
        physical_bounds = [
            bounds_cfg.get("E_scale", [0.9, 1.1]),
            bounds_cfg.get("eta_scale", [0.5, 2.0]),
            bounds_cfg.get("load_scale", [0.8, 1.2]),
        ]
        bounds = [(np.log(lo), np.log(hi)) for lo, hi in physical_bounds]
        infer_noise = bool(self.settings.get("infer_noise", True))
        if infer_noise:
            noise_factor = float(self.settings.get("noise_bound_factor", 2.0))
            bounds += [(np.log(s / noise_factor), np.log(s * noise_factor)) for s in base_noise]
        else:
            bounds += [(np.log(s) - 1e-9, np.log(s) + 1e-9) for s in base_noise]
        z0 = np.r_[np.zeros(3), np.log(base_noise)]

        def joint_objective(z):
            physical = dict(zip(PARAMETER_NAMES, np.exp(z[:3])))
            predicted = self._predict_grid(coords, frequencies, physical)
            row_prediction = predicted[row_frequency, row_sensor]
            sigma = np.exp(z[3:])[row_sensor]
            nll = circular_complex_gaussian_nll(row_prediction - measured, sigma)
            nll += log_normal_prior_nll(z[:3], np.zeros(3), prior_sd)
            nll += log_normal_prior_nll(z[3:], np.log(base_noise), noise_log_sd)
            return nll

        # Modular/cut posterior: infer structural parameters with the supplied
        # noise estimate fixed, then infer sensor noise conditional on the
        # structural MAP.  This prevents model-form discrepancy from being
        # traded wholesale for inflated sensor noise.
        def parameter_objective(z_parameter):
            return joint_objective(np.r_[z_parameter, np.log(base_noise)])

        # Parameter MAP in physical scale.  Direct L-BFGS-B on the log-scale NLL
        # is numerically unstable at paper scale: from the nominal start it can
        # take one overshooting step to the bound and terminate with a
        # projected-gradient message, leaving the MAP at the prior boundary.
        # The sigma-normalized least-squares problem in physical scale has the
        # same parameter dependence (the log-sigma terms are constant w.r.t.
        # parameters) and is well conditioned; log-normal priors are appended
        # as extra rows.  The log-domain objective is kept for Laplace/MCMC.
        sigma_row = base_noise[row_sensor]
        lower = np.asarray([lo for lo, _ in physical_bounds], float)
        upper = np.asarray([hi for _, hi in physical_bounds], float)

        def parameter_residual(x):
            physical = dict(zip(PARAMETER_NAMES, map(float, x)))
            predicted = self._predict_grid(coords, frequencies, physical)
            row_prediction = predicted[row_frequency, row_sensor]
            z = (row_prediction - measured) / sigma_row
            prior_rows = np.log(np.maximum(x, 1e-12)) / prior_sd
            return np.r_[z.real, z.imag, prior_rows]

        parameter_result = least_squares(
            parameter_residual,
            x0=np.ones(3),
            bounds=(lower, upper),
            max_nfev=int(self.settings.get("maxiter", 100)),
            xtol=1e-10,
            ftol=1e-12,
            gtol=1e-10,
        )
        parameter_log = np.log(np.clip(parameter_result.x, lower, upper))
        physical_map = dict(zip(PARAMETER_NAMES, map(float, parameter_result.x)))
        map_grid = self._predict_grid(coords, frequencies, physical_map)
        map_residual = map_grid[row_frequency, row_sensor] - measured
        noise_modes = np.log(base_noise).copy()
        noise_objectives = []
        for sensor_index in range(len(sensor_ids)):
            residual_sensor = map_residual[row_sensor == sensor_index]
            center = np.log(base_noise[sensor_index])

            def noise_objective(value, residual_sensor=residual_sensor, center=center):
                znoise = float(np.atleast_1d(value)[0])
                sigma = np.exp(znoise)
                return circular_complex_gaussian_nll(residual_sensor, sigma) + log_normal_prior_nll(
                    znoise, center, noise_log_sd
                )

            noise_objectives.append(noise_objective)
            if infer_noise:
                nr = minimize(
                    noise_objective,
                    np.array([center]),
                    method="L-BFGS-B",
                    bounds=[bounds[3 + sensor_index]],
                    options={"maxiter": 50, "ftol": 1e-10},
                )
                noise_modes[sensor_index] = float(nr.x[0])

        mode = np.r_[parameter_log, noise_modes]

        def objective(z):
            value = parameter_objective(z[:3])
            value += sum(fn(z[3 + i]) for i, fn in enumerate(noise_objectives))
            return float(value)

        result = SimpleNamespace(
            x=mode,
            success=bool(parameter_result.success),
            message=f"cut posterior (physical-scale least squares): {parameter_result.message}",
            fun=objective(mode),
        )
        hessian = self._structured_hessian(objective, result.x, bounds, infer_noise)
        hessian_values, hessian_vectors = np.linalg.eigh(0.5 * (hessian + hessian.T))
        clipped_hessian = np.maximum(hessian_values, 1e-8)
        covariance = (hessian_vectors * (1.0 / clipped_hessian)) @ hessian_vectors.T
        raw_eigenvalues = 1.0 / np.maximum(hessian_values, 1e-30)
        rng = np.random.default_rng(self.seed)
        n_draws = int(self.settings.get("posterior_samples", 256))
        samples = self._bounded_gaussian_samples(rng, result.x, covariance, bounds, n_draws)
        log_target = -np.array([objective(z) for z in samples])
        centered = samples - result.x
        precision = np.linalg.pinv(covariance)
        log_proposal = -0.5 * np.einsum("ni,ij,nj->n", centered, precision, centered)
        log_weights = log_target - log_proposal
        weights = np.exp(log_weights - logsumexp(log_weights))
        ess_fraction = float(1.0 / np.sum(weights**2) / len(weights))
        ranges = np.array([hi - lo for lo, hi in bounds])
        boundary_distances = np.minimum(result.x - np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds]) - result.x) / ranges
        boundary_fraction = float(np.min(boundary_distances[:3]))
        profile_deviations = []
        for index in range(3):
            curvature = float(hessian[index, index])
            if curvature <= 0:
                profile_deviations.append(float("inf"))
                continue
            lower_room = result.x[index] - bounds[index][0]
            upper_room = bounds[index][1] - result.x[index]
            step = min(1.0 / np.sqrt(curvature), 0.5 * lower_room, 0.5 * upper_room)
            direction = np.zeros_like(result.x)
            direction[index] = step
            quadratic_rise = 0.5 * curvature * step**2
            profile_rise = 0.5 * (
                objective(result.x + direction) + objective(result.x - direction)
            ) - result.fun
            profile_deviations.append(
                float(abs(profile_rise - quadratic_rise) / max(abs(quadratic_rise), 1e-30))
            )
        maximum_profile_deviation = float(np.max(profile_deviations))
        diagnostics = {
            "method": "laplace",
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
            "objective": float(result.fun),
            "raw_covariance_min_eigenvalue": float(np.min(raw_eigenvalues)),
            "raw_hessian_min_eigenvalue": float(np.min(hessian_values)),
            "importance_ess_fraction": ess_fraction,
            "minimum_relative_boundary_distance": boundary_fraction,
            "direction_profile_relative_deviations": profile_deviations,
            "maximum_direction_profile_deviation": maximum_profile_deviation,
            "fallback_used": False,
        }
        failure = (
            not result.success
            or np.min(hessian_values) <= 0
            or ess_fraction < float(self.settings.get("laplace_min_ess_fraction", 0.05))
            or boundary_fraction < float(self.settings.get("laplace_min_boundary_fraction", 0.01))
            or maximum_profile_deviation > float(self.settings.get("laplace_max_profile_deviation", 0.5))
        )
        if failure and bool(self.settings.get("mcmc_on_failure", True)):
            samples, mcmc_diag = self._mcmc(objective, result.x, covariance, bounds, rng)
            diagnostics.update(mcmc_diag)
            diagnostics["method"] = "mcmc_fallback"
            diagnostics["fallback_used"] = True
            diagnostics["posterior_valid"] = bool(mcmc_diag["mcmc_converged"])
            if not diagnostics["posterior_valid"]:
                raise RuntimeError(
                    "Laplace diagnostics failed and MCMC fallback did not converge: "
                    f"acceptance={mcmc_diag['mcmc_acceptance_rate']:.3f}, "
                    f"split-Rhat={mcmc_diag['mcmc_max_split_rhat']:.3f}"
                )
            mean = np.mean(samples, axis=0)
            covariance = np.cov(samples, rowvar=False)
        else:
            diagnostics["posterior_valid"] = True
            mean = np.sum(samples * weights[:, None], axis=0)
        posterior = ParameterPosterior(
            parameter_names=list(PARAMETER_NAMES),
            sensor_ids=sensor_ids,
            map_transformed=np.asarray(result.x, float),
            mean_transformed=np.asarray(mean, float),
            covariance_transformed=np.asarray(covariance, float),
            samples_transformed=np.asarray(samples, float),
            diagnostics=diagnostics,
            measurement_ids=d.measurement_id.astype(str).tolist(),
        )
        self._observations = observations
        self.posterior = posterior
        return posterior

    @staticmethod
    def _structured_hessian(objective, mode, bounds, infer_noise):
        """Full 3-parameter Hessian plus diagonal sensor-noise curvature."""
        mode = np.asarray(mode, float)
        d = len(mode)
        H = np.zeros((d, d), float)
        f0 = objective(mode)
        steps = np.empty(d)
        for i, (lo, hi) in enumerate(bounds):
            distance = max(min(mode[i] - lo, hi - mode[i]), 0.0)
            steps[i] = min(1e-3, 0.25 * distance) if distance > 1e-8 else 1e-6
        active = range(d) if infer_noise else range(3)
        for i in active:
            hi = steps[i]
            ep = mode.copy(); em = mode.copy(); ep[i] += hi; em[i] -= hi
            H[i, i] = max((objective(ep) - 2.0 * f0 + objective(em)) / hi**2, 1e-8)
        for i in range(3):
            for j in range(i + 1, 3):
                hi, hj = steps[i], steps[j]
                pp = mode.copy(); pm = mode.copy(); mp = mode.copy(); mm = mode.copy()
                pp[i] += hi; pp[j] += hj
                pm[i] += hi; pm[j] -= hj
                mp[i] -= hi; mp[j] += hj
                mm[i] -= hi; mm[j] -= hj
                H[i, j] = H[j, i] = (objective(pp) - objective(pm) - objective(mp) + objective(mm)) / (4.0 * hi * hj)
        if not infer_noise:
            for i in range(3, d):
                H[i, i] = 1e18
        return H

    @staticmethod
    def _bounded_gaussian_samples(rng, mean, covariance, bounds, count):
        rows = []
        attempts = 0
        while len(rows) < count and attempts < 100:
            candidates = rng.multivariate_normal(mean, covariance, size=max(count - len(rows), 32))
            valid = np.ones(len(candidates), bool)
            for j, (lo, hi) in enumerate(bounds):
                valid &= (candidates[:, j] >= lo) & (candidates[:, j] <= hi)
            rows.extend(candidates[valid])
            attempts += 1
        if len(rows) < count:
            clipped = np.clip(
                rng.multivariate_normal(mean, covariance, size=count - len(rows)),
                [b[0] for b in bounds],
                [b[1] for b in bounds],
            )
            rows.extend(clipped)
        return np.asarray(rows[:count])

    def _mcmc(self, objective, mode, covariance, bounds, rng):
        """Affine-invariant ensemble (stretch-move) sampler on the bounded domain.

        An ensemble of walkers is required because a single-chain random walk
        cannot mix in the joint parameter--noise space: the noise coordinates
        have a much smaller scale than the log-parameter coordinates.  The
        stretch move is affine invariant, so it adapts to that disparity
        without hand-tuned step sizes, provided the ensemble is large enough;
        the walker count is therefore at least ``2d + 2``.
        """
        steps = int(self.settings.get("mcmc_steps", 400))
        burn = int(self.settings.get("mcmc_burn", 200))
        d = len(mode)
        ranges = np.asarray([hi - lo for lo, hi in bounds])
        lower = np.asarray([b[0] for b in bounds])
        upper = np.asarray([b[1] for b in bounds])
        walkers = max(int(self.settings.get("mcmc_chains", 4)), 2 * d + 2)
        scale = np.sqrt(np.clip(np.diag(np.asarray(covariance, float)), 0.0, None))
        spread = np.minimum(scale, 0.1 * ranges)
        states = mode[None, :] + rng.normal(size=(walkers, d)) * (0.05 * spread)[None, :]
        states = np.clip(states, lower + 1e-9 * ranges, upper - 1e-9 * ranges)
        energies = np.array([objective(z) for z in states])
        stretch = 2.0
        draws = np.empty((walkers, steps, d))
        accepted = np.zeros(walkers)
        for step in range(burn + steps):
            for c in range(walkers):
                partner = int(rng.integers(0, walkers - 1))
                if partner >= c:
                    partner += 1
                z = ((stretch - 1.0) * rng.random() + 1.0) ** 2 / stretch
                candidate = states[partner] + z * (states[c] - states[partner])
                if np.all(candidate >= lower) and np.all(candidate <= upper):
                    energy = objective(candidate)
                    log_accept = (d - 1.0) * np.log(z) + energies[c] - energy
                    if np.log(rng.random()) < min(0.0, log_accept):
                        states[c], energies[c] = candidate, energy
                        if step >= burn:
                            accepted[c] += 1
            if step >= burn:
                draws[:, step - burn] = states
        rhat = self._split_rhat(draws)
        acceptance = float(np.mean(accepted / steps))
        max_rhat = float(np.max(rhat))
        return draws.reshape(-1, d), {
            "mcmc_acceptance_rate": acceptance,
            "mcmc_max_split_rhat": max_rhat,
            "mcmc_converged": bool(0.02 <= acceptance <= 0.9 and max_rhat < 1.2),
            "mcmc_chains": walkers,
            "mcmc_steps_per_chain": steps,
            "mcmc_kernel": "affine_invariant_stretch",
        }

    @staticmethod
    def _split_rhat(draws):
        chains, steps, d = draws.shape
        half = steps // 2
        split = np.concatenate([draws[:, :half], draws[:, -half:]], axis=0)
        n = split.shape[1]
        chain_means = split.mean(axis=1)
        between = n * chain_means.var(axis=0, ddof=1)
        within = split.var(axis=1, ddof=1).mean(axis=0)
        estimate = ((n - 1.0) / n) * within + between / n
        return np.sqrt(estimate / np.maximum(within, 1e-30))

    def update(self, observations: ObservationSet):
        if self._observations is None:
            return self.fit(observations)
        old = set(self._observations.table.measurement_id.astype(str))
        new = set(observations.table.measurement_id.astype(str))
        duplicate = sorted(old & new)
        if duplicate:
            raise ValueError(f"Measurement already assimilated: {duplicate[0]}")
        combined = ObservationSet(pd.concat([self._observations.table, observations.table], ignore_index=True))
        return self.fit(combined)
