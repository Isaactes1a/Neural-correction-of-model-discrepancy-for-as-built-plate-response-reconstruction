"""Conditional empirical-Bayes last-layer posterior for mixed RM fields."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .observations import ObservationOperator, ObservationSet, convert_response_type
from .rm_mixed import W, TX, TY, QX, QY, MXX, MYY, MXY


def complex_component_covariance(sigma_real, sigma_imag, corr_real_imag=0.0):
    sr, si, rho = float(sigma_real), float(sigma_imag), float(corr_real_imag)
    if sr <= 0 or si <= 0 or abs(rho) >= 1:
        raise ValueError("Invalid real/imag noise covariance parameters")
    return np.array([[sr * sr, rho * sr * si], [rho * sr * si, si * si]])


def linear_gaussian_update(mean, covariance, design, target, noise_covariance):
    """Closed-form Gaussian conditioning used by manufactured tests/updates."""
    mean = np.asarray(mean, float)
    covariance = np.asarray(covariance, float)
    design = np.asarray(design, float)
    target = np.asarray(target, float)
    noise_covariance = np.asarray(noise_covariance, float)
    precision = np.linalg.inv(covariance)
    noise_precision = np.linalg.inv(noise_covariance)
    posterior_precision = precision + design.T @ noise_precision @ design
    posterior_covariance = np.linalg.inv(posterior_precision)
    information = precision @ mean + design.T @ noise_precision @ target
    return posterior_covariance @ information, posterior_covariance


@dataclass
class BayesianFieldPosterior:
    frequencies_hz: np.ndarray
    coordinates: np.ndarray
    map_state: np.ndarray
    mean_state: np.ndarray
    std_real: np.ndarray
    std_imag: np.ndarray
    amplitude_q025: np.ndarray
    amplitude_q975: np.ndarray
    phase_q025: np.ndarray
    phase_q975: np.ndarray
    head_mean: np.ndarray
    head_covariance_blocks: np.ndarray
    diagnostics: dict
    parameter_posterior: object | None = None

    def save_npz(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            frequencies_hz=self.frequencies_hz,
            coordinates=self.coordinates,
            map_state=self.map_state,
            mean_state=self.mean_state,
            std_real=self.std_real,
            std_imag=self.std_imag,
            amplitude_q025=self.amplitude_q025,
            amplitude_q975=self.amplitude_q975,
            phase_q025=self.phase_q025,
            phase_q975=self.phase_q975,
            head_mean=self.head_mean,
            head_covariance_blocks=self.head_covariance_blocks,
        )

    def save_h5(self, path):
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            for name in (
                "frequencies_hz", "coordinates", "map_state", "mean_state", "std_real", "std_imag",
                "amplitude_q025", "amplitude_q975", "phase_q025", "phase_q975",
                "head_mean", "head_covariance_blocks",
            ):
                handle.create_dataset(name, data=getattr(self, name), compression="gzip")


class BayesianResidualHead:
    """Block last-layer Laplace posterior with exact incremental data updates.

    The MAP trunk/head is learned with the fully coupled deterministic RM loss.
    The covariance uses a channel-block Gauss--Newton approximation so that the
    paper grid remains tractable; this limitation is reported explicitly.
    """

    def __init__(
        self,
        system,
        frequencies_hz,
        prior_states,
        observations: ObservationSet,
        trainer,
        parameter_posterior,
        settings,
        seed=1201,
    ):
        self.system = system
        self.cloud = system.cloud
        self.plate = system.plate
        self.freq = np.asarray(frequencies_hz, float)
        self.prior = np.asarray(prior_states, complex)
        self.observations = observations
        self.parameter_posterior = parameter_posterior
        self.settings = settings
        self.seed = int(seed)
        self.scales = np.asarray(trainer.scales_np, float)
        # Relative model-discrepancy scale.  A value of zero reproduces the
        # discrepancy-free posterior exactly; a positive value declares that the
        # parameterised correction leaves a residual discrepancy of that size,
        # measured as a fraction of each field's own scale.  It enters the
        # conditional posterior and the reported intervals only: the MAP point
        # estimate, and therefore every deterministic result, is unchanged.
        self.discrepancy_relative_scale = float(
            settings.get("discrepancy_relative_scale", 0.0)
        )
        if self.discrepancy_relative_scale < 0:
            raise ValueError("discrepancy_relative_scale must be non-negative")
        self.discrepancy_sigma = self.discrepancy_relative_scale * self.scales
        self.discrepancy_sigma_sensor = float(self.discrepancy_sigma[W])
        self.features = self._extract_features(trainer)
        self.feature_dim = self.features.shape[-1]
        self.masks = self._essential_masks(trainer)
        self.map_coefficients = self._head_coefficients(trainer)
        self.mean_coefficients = self.map_coefficients.copy()
        self.precision_blocks = None
        self.covariance_blocks = None
        self.information = None
        self.measurement_ids: set[str] = set()
        self.batch_statistics = []
        self._batch_observations = []
        self._sensor_row_cache: dict = {}
        self._fit_initial()

    def set_discrepancy_scale(self, kappa):
        """Re-derive the last-layer posterior for a new declared discrepancy scale.

        Only the data weights and the additive discrepancy variance depend on
        ``kappa``; the frozen features, the physics Gram blocks, and the MAP
        coefficients are reused, so this refresh costs a fraction of a full fit.
        The posterior mean is unchanged by construction, because the head is
        anchored at the deterministic MAP solution.
        """
        self.discrepancy_relative_scale = float(kappa)
        if self.discrepancy_relative_scale < 0:
            raise ValueError("discrepancy_relative_scale must be non-negative")
        self.discrepancy_sigma = self.discrepancy_relative_scale * self.scales
        self.discrepancy_sigma_sensor = float(self.discrepancy_sigma[W])
        self.precision_blocks = self._base_precision_blocks.copy()
        self.measurement_ids = set()
        before = self.precision_blocks.copy()
        self._add_data_precision(self.observations, update_information=False)
        self.batch_statistics = [
            {
                "measurement_ids": sorted(self.measurement_ids),
                "precision": self.precision_blocks - before,
                "information": self._data_information(self.observations),
            }
        ]
        ridge = float(self.settings.get("precision_jitter", 1e-9))
        self.covariance_blocks = np.asarray(
            [np.linalg.inv(block + ridge * np.eye(self.feature_dim)) for block in self.precision_blocks]
        )
        # The posterior is anchored at the deterministic MAP head, so the mean is
        # unchanged by the declared discrepancy scale and only the covariance moves.
        self.information = np.einsum("cij,cj->ci", self.precision_blocks, self.map_coefficients)
        self.mean_coefficients = self.map_coefficients.copy()
        return self

    @classmethod
    def fit(cls, system, frequencies_hz, prior_states, observations, trainer,
            parameter_posterior, settings, seed=1201):
        """Fit the conditional last-layer posterior around a trained MAP model."""
        return cls(
            system, frequencies_hz, prior_states, observations, trainer,
            parameter_posterior, settings, seed=seed,
        )

    def _extract_features(self, trainer):
        import torch

        rows = []
        with torch.no_grad():
            for i in range(len(self.freq)):
                hidden = trainer.net.features(trainer._inputs(i)).detach().cpu().numpy()
                rows.append(np.column_stack([hidden, np.ones(len(hidden))]))
        return np.asarray(rows, float)

    def _essential_masks(self, trainer):
        masks = np.ones((8, self.cloud.n), float)
        masks[W, trainer.boundary.detach().cpu().numpy()] = 0.0
        masks[TX, trainer.y_non.detach().cpu().numpy()] = 0.0
        masks[TY, trainer.x_non.detach().cpu().numpy()] = 0.0
        corners = trainer.corners.detach().cpu().numpy()
        masks[TX, corners] = 0.0
        masks[TY, corners] = 0.0
        return masks

    @staticmethod
    def _head_coefficients(trainer):
        weight = trainer.net.head.weight.detach().cpu().numpy()
        bias = trainer.net.head.bias.detach().cpu().numpy()[:, None]
        return np.concatenate([weight, bias], axis=1)

    def _field_features(self, frequency_index, field):
        return self.features[frequency_index] * (self.masks[field] * self.scales[field])[:, None]

    def _fit_initial(self):
        d = self.feature_dim
        alpha = float(self.settings.get("head_prior_precision", 1e-3))
        self.precision_blocks = np.repeat((alpha * np.eye(d))[None, :, :], 16, axis=0)
        self._add_physics_precision()
        self._base_precision_blocks = self.precision_blocks.copy()
        self._assimilated_observations = self.observations
        before = self.precision_blocks.copy()
        self._add_data_precision(self.observations, update_information=False)
        self.batch_statistics.append({
            "measurement_ids": sorted(self.measurement_ids),
            "precision": self.precision_blocks - before,
            "information": self._data_information(self.observations),
        })
        self._batch_observations.append(self.observations)
        ridge = float(self.settings.get("precision_jitter", 1e-9))
        self.covariance_blocks = np.asarray(
            [np.linalg.inv(block + ridge * np.eye(d)) for block in self.precision_blocks]
        )
        # This is the empirical-Bayes Laplace posterior centered at the fully
        # coupled deterministic MAP solution.
        self.information = np.einsum("cij,cj->ci", self.precision_blocks, self.map_coefficients)
        self.mean_coefficients = self.map_coefficients.copy()

    def _add_matrix_curvature(self, field, matrix, coefficient, normalizer, weight):
        if matrix.shape[0] == 0:
            return
        base = np.asarray(matrix, float) * (abs(complex(coefficient)) / max(float(normalizer), 1e-30))
        gram = base.T @ base
        self.precision_blocks[field] += float(weight) * gram
        self.precision_blocks[8 + field] += float(weight) * gram

    def _add_physics_precision(self):
        if bool(self.settings.get("no_physics", False)):
            return
        Dx, Dy, I = self.system.ops.dx, self.system.ops.dy, self.system.ops.identity
        interior = np.asarray(self.cloud.interior, int)
        ni = max(len(interior), 1)
        weights = self.settings.get("loss_weights", {})
        wc = float(weights.get("constitutive", 1.0))
        we = float(weights.get("equilibrium", 1.0))
        wb = float(weights.get("boundary", 1.0))
        for fi, frequency in enumerate(self.freq):
            physical = self.parameter_posterior.map_parameters
            Dc, Sc, Ir = self.system._material(physical["E_scale"], physical["eta_scale"])
            omega2 = (2.0 * np.pi * frequency) ** 2
            F = [self._field_features(fi, field) for field in range(8)]

            constitutive = [
                [(QX, I, 1.0), (W, Dx, -Sc), (TX, I, Sc)],
                [(QY, I, 1.0), (W, Dy, -Sc), (TY, I, Sc)],
                [(MXX, I, 1.0), (TX, Dx, -Dc), (TY, Dy, -Dc * self.plate.nu)],
                [(MYY, I, 1.0), (TY, Dy, -Dc), (TX, Dx, -Dc * self.plate.nu)],
                [(MXY, I, 1.0), (TX, Dy, -Dc * 0.5 * (1.0 - self.plate.nu)), (TY, Dx, -Dc * 0.5 * (1.0 - self.plate.nu))],
            ]
            for terms in constitutive:
                normalizer = self.scales[QX] if terms[0][0] in (QX, QY) else self.scales[MXX]
                for field, operator, coefficient in terms:
                    self._add_matrix_curvature(
                        field, operator @ F[field], coefficient, normalizer,
                        wc / (5.0 * max(operator.shape[0], 1)),
                    )

            mass = self.plate.m
            equilibrium = [
                [(W, I, -mass * omega2), (QX, Dx, -1.0), (QY, Dy, -1.0)],
                [(TX, I, -Ir * omega2), (QX, I, -1.0), (MXX, Dx, -1.0), (MXY, Dy, -1.0)],
                [(TY, I, -Ir * omega2), (QY, I, -1.0), (MYY, Dy, -1.0), (MXY, Dx, -1.0)],
            ]
            for eq_index, terms in enumerate(equilibrium):
                normalizer = self.plate.p_scale if eq_index == 0 else self.plate.p_scale * self.plate.L
                for field, operator, coefficient in terms:
                    matrix = (operator @ F[field])[interior]
                    self._add_matrix_curvature(field, matrix, coefficient, normalizer, we / (3.0 * ni))

            x_nodes = trainer_indices(self.cloud, "x")
            y_nodes = trainer_indices(self.cloud, "y")
            boundary_terms = [(MXX, x_nodes), (MYY, y_nodes)]
            for field, nodes in boundary_terms:
                if len(nodes):
                    self._add_matrix_curvature(
                        field, F[field][nodes], 1.0, self.scales[MXX], wb / (2.0 * len(nodes))
                    )

    def _observation_rows(self, observations):
        d = convert_response_type(observations.table, "displacement")
        return d[(d.split == "train") & d.quality_flag.str.lower().isin(["good", "ok", "use"])].copy()

    def _row_feature(self, frequency, x, y):
        matches = np.flatnonzero(np.isclose(self.freq, float(frequency)))
        if not len(matches):
            raise ValueError(f"Observation frequency {frequency:g} is not in the posterior grid")
        fi = int(matches[0])
        # The training sensors are the same at every frequency, so the
        # barycentric observation row is cached instead of being rebuilt (a
        # Delaunay triangulation of the whole cloud) for every observation.
        key = (round(float(x), 12), round(float(y), 12))
        H = self._sensor_row_cache.get(key)
        if H is None:
            H = ObservationOperator.from_coordinates(self.cloud.xy, np.array([[x, y]])).matrix
            self._sensor_row_cache[key] = H
        return fi, np.asarray(H @ self._field_features(fi, W)).ravel(), H

    def _noise_for_row(self, row):
        if self.parameter_posterior and row.sensor_id in self.parameter_posterior.noise_map:
            return self.parameter_posterior.noise_map[row.sensor_id]
        value = float(row.noise_std)
        if np.isfinite(value) and value > 0:
            return value
        return 0.03 * max(abs(complex(row.real_response, row.imag_response)), 1e-30)

    def _effective_noise_for_row(self, row):
        """Observation noise plus the declared model-discrepancy scale.

        The discrepancy is a nodal field error; its sensor image is treated here
        as an independent additive term of the same magnitude (the barycentric
        averaging of the sensor operator is neglected, which is conservative).
        """
        sigma = self._noise_for_row(row)
        return float(np.sqrt(sigma**2 + self.discrepancy_sigma_sensor**2))

    def _add_data_precision(self, observations, update_information):
        rows = self._observation_rows(observations)
        for row in rows.itertuples(index=False):
            mid = str(row.measurement_id)
            if mid in self.measurement_ids:
                raise ValueError(f"Measurement already assimilated: {mid}")
            fi, feature, H = self._row_feature(row.frequency_hz, row.x, row.y)
            sigma = self._effective_noise_for_row(row)
            weight = 2.0 / max(sigma**2, 1e-30)
            gram = weight * np.outer(feature, feature)
            self.precision_blocks[W] += gram
            self.precision_blocks[8 + W] += gram
            if update_information:
                prior_w = complex((H @ self.prior[fi, :, W])[0])
                self.information[W] += weight * feature * (float(row.real_response) - prior_w.real)
                self.information[8 + W] += weight * feature * (float(row.imag_response) - prior_w.imag)
            self.measurement_ids.add(mid)

    def _data_information(self, observations):
        information = np.zeros((16, self.feature_dim), float)
        for row in self._observation_rows(observations).itertuples(index=False):
            fi, feature, H = self._row_feature(row.frequency_hz, row.x, row.y)
            weight = 2.0 / max(self._effective_noise_for_row(row) ** 2, 1e-30)
            prior_w = complex((H @ self.prior[fi, :, W])[0])
            information[W] += weight * feature * (float(row.real_response) - prior_w.real)
            information[8 + W] += weight * feature * (float(row.imag_response) - prior_w.imag)
        return information

    def update(self, observations: ObservationSet, parameter_posterior=None):
        incoming = set(observations.table.measurement_id.astype(str))
        duplicate = sorted(incoming & self.measurement_ids)
        if duplicate:
            raise ValueError(f"Measurement already assimilated: {duplicate[0]}")
        if parameter_posterior is not None:
            self.parameter_posterior = parameter_posterior
            self.precision_blocks = self._base_precision_blocks.copy()
            self.measurement_ids = set()
            # Rebuild the historical likelihood from the physics/prior base so
            # changed sensor-noise posteriors genuinely reweight every batch.
            self.information = np.einsum(
                "cij,cj->ci", self.precision_blocks, self.map_coefficients
            )
            self.batch_statistics = []
            for batch in self._batch_observations:
                before = self.precision_blocks.copy()
                self._add_data_precision(batch, update_information=True)
                self.batch_statistics.append({
                    "measurement_ids": sorted(set(batch.table.measurement_id.astype(str))),
                    "precision": self.precision_blocks - before,
                    "information": self._data_information(batch),
                })
        else:
            self.information = np.einsum(
                "cij,cj->ci", self.precision_blocks, self.mean_coefficients
            )
        before = self.precision_blocks.copy()
        self._add_data_precision(observations, update_information=True)
        self.batch_statistics.append({
            "measurement_ids": sorted(set(observations.table.measurement_id.astype(str))),
            "precision": self.precision_blocks - before,
            "information": self._data_information(observations),
        })
        self._batch_observations.append(observations)
        ridge = float(self.settings.get("precision_jitter", 1e-9))
        self.covariance_blocks = np.asarray(
            [np.linalg.inv(block + ridge * np.eye(self.feature_dim)) for block in self.precision_blocks]
        )
        self.mean_coefficients = np.einsum("cij,cj->ci", self.covariance_blocks, self.information)
        self._assimilated_observations = ObservationSet(
            pd.concat([self._assimilated_observations.table, observations.table], ignore_index=True)
        )
        return self.posterior()

    def save_sufficient_statistics(self, path):
        """Persist per-batch precision/Gram blocks and information vectors."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            precision=np.asarray([item["precision"] for item in self.batch_statistics]),
            information=np.asarray([item["information"] for item in self.batch_statistics]),
            measurement_ids=np.asarray(
                ["|".join(item["measurement_ids"]) for item in self.batch_statistics], dtype=str
            ),
        )
        return path

    def _state_from_coefficients(self, coefficients):
        state = self.prior.copy()
        for fi in range(len(self.freq)):
            for field in range(8):
                F = self._field_features(fi, field)
                state[fi, :, field] += F @ coefficients[field] + 1j * (F @ coefficients[8 + field])
        return state

    def posterior(self, parameter_jacobian=None, parameter_covariance=None, with_quantiles=True):
        map_state = self._state_from_coefficients(self.map_coefficients)
        mean_state = self._state_from_coefficients(self.mean_coefficients)
        shape = mean_state.shape
        var_real = np.zeros(shape, float)
        var_imag = np.zeros(shape, float)
        for fi in range(len(self.freq)):
            for field in range(8):
                F = self._field_features(fi, field)
                var_real[fi, :, field] = np.einsum("ni,ij,nj->n", F, self.covariance_blocks[field], F)
                var_imag[fi, :, field] = np.einsum("ni,ij,nj->n", F, self.covariance_blocks[8 + field], F)
                if self.discrepancy_sigma[field] > 0.0:
                    # Additive model-discrepancy variance, shared by the real and
                    # imaginary components and masked so that essential degrees of
                    # freedom stay exact.
                    var_real[fi, :, field] += (
                        self.discrepancy_sigma[field] ** 2
                    ) * self.masks[field]
                    var_imag[fi, :, field] += (
                        self.discrepancy_sigma[field] ** 2
                    ) * self.masks[field]
        if parameter_jacobian is not None and parameter_covariance is not None:
            jac = np.asarray(parameter_jacobian)
            cov = np.asarray(parameter_covariance)[:3, :3]
            var_real += np.einsum("kfnc,kl,lfnc->fnc", jac.real, cov, jac.real)
            var_imag += np.einsum("kfnc,kl,lfnc->fnc", jac.imag, cov, jac.imag)
        std_real = np.sqrt(np.maximum(var_real, 0.0))
        std_imag = np.sqrt(np.maximum(var_imag, 0.0))
        samples = int(self.settings.get("posterior_field_samples", 128))
        rng = np.random.default_rng(self.seed)
        amp_lo = np.empty(shape, float); amp_hi = np.empty(shape, float)
        phase_lo = np.empty(shape, float); phase_hi = np.empty(shape, float)
        if not with_quantiles:
            # Fast path for scale sweeps: componentwise moments only.
            amp_lo.fill(np.nan); amp_hi.fill(np.nan)
            phase_lo.fill(np.nan); phase_hi.fill(np.nan)
        else:
            for fi in range(len(self.freq)):
                real = mean_state[fi].real[None] + rng.normal(size=(samples,) + shape[1:]) * std_real[fi][None]
                imag = mean_state[fi].imag[None] + rng.normal(size=(samples,) + shape[1:]) * std_imag[fi][None]
                z = real + 1j * imag
                amp_lo[fi], amp_hi[fi] = np.quantile(np.abs(z), [0.025, 0.975], axis=0)
                center = np.angle(mean_state[fi])
                relative = np.angle(z * np.exp(-1j * center)[None])
                qlo, qhi = np.quantile(relative, [0.025, 0.975], axis=0)
                phase_lo[fi] = np.angle(np.exp(1j * (center + qlo)))
                phase_hi[fi] = np.angle(np.exp(1j * (center + qhi)))
        conditions = [np.linalg.cond(block) for block in self.precision_blocks]
        return BayesianFieldPosterior(
            frequencies_hz=self.freq,
            coordinates=np.asarray(self.cloud.xy),
            map_state=map_state,
            mean_state=mean_state,
            std_real=std_real,
            std_imag=std_imag,
            amplitude_q025=amp_lo,
            amplitude_q975=amp_hi,
            phase_q025=phase_lo,
            phase_q975=phase_hi,
            head_mean=self.mean_coefficients.copy(),
            head_covariance_blocks=self.covariance_blocks.copy(),
            diagnostics={
                "approximation": "channel-block last-layer Gauss-Newton Laplace",
                "feature_dim_with_bias": int(self.feature_dim),
                "assimilated_measurements": int(len(self.measurement_ids)),
                "measurement_ids": sorted(self.measurement_ids),
                "max_precision_condition": float(np.max(conditions)),
                "discrepancy_relative_scale": float(self.discrepancy_relative_scale),
                "discrepancy_sigma_by_field": [float(v) for v in self.discrepancy_sigma],
                "discrepancy_sigma_sensor": float(self.discrepancy_sigma_sensor),
            },
            parameter_posterior=self.parameter_posterior,
        )

    def predict(self, parameter_jacobian=None, parameter_covariance=None):
        """Return the full-field posterior; alias kept as the public API."""
        return self.posterior(parameter_jacobian, parameter_covariance)

    def predict_observations(self, sensor_xy):
        """Posterior displacement prediction with last-layer covariance."""
        sensor_xy = np.asarray(sensor_xy, float)
        H = ObservationOperator.from_coordinates(self.cloud.xy, sensor_xy).matrix
        mean = np.empty((len(self.freq), len(sensor_xy)), complex)
        std_real = np.empty(mean.shape, float)
        std_imag = np.empty(mean.shape, float)
        for fi in range(len(self.freq)):
            feature = np.asarray(H @ self._field_features(fi, W))
            prior = np.asarray(H @ self.prior[fi, :, W]).ravel()
            mean[fi] = prior + feature @ self.mean_coefficients[W] + 1j * (feature @ self.mean_coefficients[8 + W])
            var_r = np.einsum("ni,ij,nj->n", feature, self.covariance_blocks[W], feature)
            var_i = np.einsum("ni,ij,nj->n", feature, self.covariance_blocks[8 + W], feature)
            if self.discrepancy_sigma_sensor > 0.0:
                var_r = var_r + self.discrepancy_sigma_sensor**2
                var_i = var_i + self.discrepancy_sigma_sensor**2
            std_real[fi] = np.sqrt(np.maximum(var_r, 0.0))
            std_imag[fi] = np.sqrt(np.maximum(var_i, 0.0))
        return mean, std_real, std_imag


def trainer_indices(cloud, axis):
    boundary = sorted(set(np.concatenate(list(cloud.boundary.values())).tolist()))
    corners = {n for n in boundary if sum(n in set(v.tolist()) for v in cloud.boundary.values()) > 1}
    rows = []
    for edge, nodes in cloud.boundary.items():
        if edge.startswith(axis):
            rows.extend(int(n) for n in nodes if int(n) not in corners)
    return np.asarray(sorted(set(rows)), int)


def combine_field_posteriors(posteriors, sample_count=512, seed=1201):
    """Moment-match a feature-ensemble mixture and stream pointwise intervals."""
    if not posteriors:
        raise ValueError("At least one posterior is required")
    if len(posteriors) == 1:
        return posteriors[0]
    means = np.asarray([p.mean_state for p in posteriors])
    mean_state = means.mean(axis=0)
    var_real = np.mean(
        np.asarray([p.std_real**2 for p in posteriors]) + (means.real - mean_state.real) ** 2,
        axis=0,
    )
    var_imag = np.mean(
        np.asarray([p.std_imag**2 for p in posteriors]) + (means.imag - mean_state.imag) ** 2,
        axis=0,
    )
    std_real, std_imag = np.sqrt(var_real), np.sqrt(var_imag)
    coefficient_means = np.asarray([p.head_mean for p in posteriors])
    head_mean = coefficient_means.mean(axis=0)
    covariance = np.zeros_like(posteriors[0].head_covariance_blocks)
    for p, component_mean in zip(posteriors, coefficient_means):
        delta = component_mean - head_mean
        covariance += p.head_covariance_blocks + np.einsum("ci,cj->cij", delta, delta)
    covariance /= len(posteriors)

    shape = mean_state.shape
    amp_lo = np.empty(shape, float); amp_hi = np.empty(shape, float)
    phase_lo = np.empty(shape, float); phase_hi = np.empty(shape, float)
    rng = np.random.default_rng(int(seed))
    component_ids = np.arange(int(sample_count)) % len(posteriors)
    rng.shuffle(component_ids)
    for fi in range(shape[0]):
        z = np.empty((len(component_ids),) + shape[1:], complex)
        for component_index, posterior in enumerate(posteriors):
            select = np.flatnonzero(component_ids == component_index)
            z[select] = (
                posterior.mean_state[fi].real[None]
                + rng.normal(size=(len(select),) + shape[1:]) * posterior.std_real[fi][None]
                + 1j
                * (
                    posterior.mean_state[fi].imag[None]
                    + rng.normal(size=(len(select),) + shape[1:]) * posterior.std_imag[fi][None]
                )
            )
        amp_lo[fi], amp_hi[fi] = np.quantile(np.abs(z), [0.025, 0.975], axis=0)
        center = np.angle(mean_state[fi])
        relative = np.angle(z * np.exp(-1j * center)[None])
        qlo, qhi = np.quantile(relative, [0.025, 0.975], axis=0)
        phase_lo[fi] = np.angle(np.exp(1j * (center + qlo)))
        phase_hi[fi] = np.angle(np.exp(1j * (center + qhi)))
    diagnostics = {
        "approximation": "feature-ensemble mixture of channel-block last-layer Laplace posteriors",
        "feature_ensemble_size": len(posteriors),
        "interval_samples": int(sample_count),
        "component_diagnostics": [p.diagnostics for p in posteriors],
    }
    return BayesianFieldPosterior(
        frequencies_hz=posteriors[0].frequencies_hz,
        coordinates=posteriors[0].coordinates,
        map_state=posteriors[0].map_state,
        mean_state=mean_state,
        std_real=std_real,
        std_imag=std_imag,
        amplitude_q025=amp_lo,
        amplitude_q975=amp_hi,
        phase_q025=phase_lo,
        phase_q975=phase_hi,
        head_mean=head_mean,
        head_covariance_blocks=covariance,
        diagnostics=diagnostics,
        parameter_posterior=posteriors[0].parameter_posterior,
    )
