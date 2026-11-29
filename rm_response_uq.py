"""Response-level uncertainty quantification for the mixed-RM reconstruction.

The inference target here is the response of one as-built unit, ``q*(x, f)``.  The
three calibration scales are nuisance variables: they are sampled from their
posterior, pushed through the reduced forward model and through the frozen trained
representation, and integrated out.  No quantity reported by this module is a
property of the scales themselves; the scales appear only in the appendix
diagnostic returned by :meth:`ResponseUQ.diagnostic_parameters`.

Two differences from the linearised construction in
``rm_bayesian_head.BayesianResidualHead`` are deliberate.

*Transport of the parameter uncertainty.*  The head adds
``J S J^H`` to the field variance, a first-order term around the MAP scales.
Here each draw re-evaluates the forward model, so the response ensemble is exact
for the deployed network and needs no Jacobian.  At the parameter posterior width
of these benchmarks the two agree to about 20 %; the sampled form is used because
it stays valid for wider posteriors and needs no finite-difference step.

*Carrier of the discrepancy.*  The head declares one scalar inflation per field
channel, ``sigma_disc = kappa * s_q,c``, which is the same everywhere.  Here the
declared discrepancy is proportional to the reconstructed response,

    sigma_disc(x, f) = kappa(f) * |q_hat(x, f)|,

because a model-form discrepancy in the plate leaves a residual that follows the
mode shape.  It also lives in the *predictive* variance rather than in the data
precision, since it is a property of the field and not of the sensor.

The level ``kappa(f)`` is the only quantity that cannot be derived from the
reconstruction, and it is therefore reported as a declared input, in one of two
forms: a single multiplier (``level="scalar"``) or one per band
(``level="band"``), the latter calibrated by split conformal prediction on the
sensors held out of the field fit.  Everything the module reports is a
*consequence* of that declaration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from .observations import ObservationOperator
from .rm_forward import RMRomReference
from .rm_fusion import RMResidualNetwork
from .rm_mixed import W, TX, TY

Z95 = 1.959963984540054
CHI2_95 = 5.991464547107979        # chi^2_2 upper 5 % point, i.e. (2.4477)^2
ALPHA95 = 0.05
PARAMETER_NAMES = ("E_scale", "eta_scale", "load_scale")


# --------------------------------------------------------------------- helpers
def essential_masks(cloud):
    """Hard-constraint mask per field, matching the training-time projection."""
    boundary = sorted(set(np.concatenate(list(cloud.boundary.values())).tolist()))
    corners = {int(n) for n in boundary
               if sum(int(n) in set(v.tolist()) for v in cloud.boundary.values()) > 1}
    x_non, y_non = [], []
    for edge, nodes in cloud.boundary.items():
        (x_non if edge.startswith("x") else y_non).extend(
            [int(n) for n in nodes if int(n) not in corners])
    masks = np.ones((8, cloud.n))
    masks[W, np.asarray(boundary, int)] = 0.0
    masks[TX, np.asarray(sorted(set(y_non)), int)] = 0.0
    masks[TY, np.asarray(sorted(set(x_non)), int)] = 0.0
    masks[TX, np.asarray(sorted(corners), int)] = 0.0
    masks[TY, np.asarray(sorted(corners), int)] = 0.0
    return masks


def field_scales(prior_states, plate):
    """Frozen per-channel scales, exactly the normalisation the trainer used."""
    physical_floor = np.array([
        plate.w_scale, plate.w_scale / plate.L, plate.w_scale / plate.L,
        plate.p_scale * plate.L, plate.p_scale * plate.L,
        plate.p_scale * plate.L ** 2, plate.p_scale * plate.L ** 2,
        plate.p_scale * plate.L ** 2,
    ])
    rms = np.sqrt(np.mean(np.abs(prior_states) ** 2, axis=(0, 1)))
    return np.maximum(rms, physical_floor * 1e-3)


def load_network(path):
    state = torch.load(Path(path), map_location="cpu")
    width = int(state["head.weight"].shape[1])
    depth = sum(1 for key in state if key.startswith("trunk.") and key.endswith("weight"))
    net = RMResidualNetwork(input_dim=int(state["trunk.0.weight"].shape[1]),
                            hidden=tuple([width] * depth), activation="tanh").double()
    net.load_state_dict(state)
    net.eval()
    weight = state["head.weight"].detach().cpu().double().numpy()
    bias = state["head.bias"].detach().cpu().double().numpy()[:, None]
    return net, np.concatenate([weight, bias], axis=1)


def displacement_track(net, coefficients, prior, frequencies, cloud, plate, scales, masks):
    """Displacement field of the deployed model for one prior track.

    The trunk is frozen: only its input changes with the draw, which is what makes
    the transport affordable.  At the MAP scales this reproduces the trained model
    to the numerical precision of the forward model itself.
    """
    centre = 0.5 * (cloud.xy.min(0) + cloud.xy.max(0))
    xy = (cloud.xy - centre) / plate.L
    fmid = 0.5 * (frequencies.min() + frequencies.max())
    fhalf = max(0.5 * (frequencies.max() - frequencies.min()), 1e-12)
    gain = masks[W] * scales[W]
    out = np.empty((len(frequencies), cloud.n), complex)
    with torch.no_grad():
        for index, frequency in enumerate(frequencies):
            feature = np.concatenate([
                xy,
                np.full((cloud.n, 1), (frequency - fmid) / fhalf),
                (prior[index] / scales).real,
                (prior[index] / scales).imag,
            ], axis=1)
            hidden = net.features(torch.as_tensor(feature, dtype=torch.float64)).numpy()
            basis = np.concatenate([hidden, np.ones((cloud.n, 1))], axis=1) * gain[:, None]
            out[index] = prior[index, :, W] + basis @ coefficients[W] \
                + 1j * (basis @ coefficients[8 + W])
    return out


# ------------------------------------------------------------------ containers
@dataclass
class ResponseEnsemble:
    """Sampled response tracks and their two-way variance decomposition."""

    frequencies_hz: np.ndarray
    coordinates: np.ndarray
    alpha_draws: np.ndarray
    members: np.ndarray                 # (draw, initialisation, frequency, node)
    scales: np.ndarray
    masks: np.ndarray

    @property
    def mean(self):
        return self.members.mean(axis=(0, 1))

    def variance_components(self):
        """Return alpha, initialisation and interaction variances of the response.

        These are variances of the complex displacement, so each is already the
        sum of a real and an imaginary part.
        """
        mean = self.mean
        by_alpha = self.members.mean(axis=1)
        by_init = self.members.mean(axis=0)
        resid = self.members - by_alpha[:, None] - by_init[None, :] + mean[None, None]
        return {
            "alpha": np.mean(np.abs(by_alpha - mean) ** 2, axis=0),
            "initialisation": np.mean(np.abs(by_init - mean) ** 2, axis=0),
            "interaction": np.mean(np.abs(resid) ** 2, axis=(0, 1)),
            "by_alpha": by_alpha,
            "by_init": by_init,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, frequencies_hz=self.frequencies_hz,
                            coordinates=self.coordinates, alpha_draws=self.alpha_draws,
                            members=self.members, scales=self.scales)


@dataclass
class ResponsePosterior:
    """Predictive distribution of the response and the surfaces it is judged on."""

    frequencies_hz: np.ndarray
    coordinates: np.ndarray
    mean: np.ndarray
    sigma_real: np.ndarray
    sigma_imag: np.ndarray
    active: np.ndarray
    kappa: np.ndarray
    label: str

    @property
    def half_width(self):
        return Z95 * np.sqrt(0.5 * (self.sigma_real**2 + self.sigma_imag**2))

    def inclusion(self, truth):
        return _chi2(self, truth) <= CHI2_95

    def interval_score(self, truth):
        return _interval_score(self, truth)

    def surface(self, truth):
        """Frequency-wise and resonance-level reliability of this posterior."""
        return summarize(self, truth)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, frequencies_hz=self.frequencies_hz, coordinates=self.coordinates,
            mean=self.mean, sigma_real=self.sigma_real, sigma_imag=self.sigma_imag,
            half_width=self.half_width, kappa=self.kappa, active=self.active, label=self.label,
        )


def _chi2(posterior, truth):
    field = truth[:, :, 0] if truth.ndim == 3 else truth
    return ((field.real - posterior.mean.real) / np.maximum(posterior.sigma_real, 1e-300)) ** 2 \
        + ((field.imag - posterior.mean.imag) / np.maximum(posterior.sigma_imag, 1e-300)) ** 2


def _interval_score(posterior, truth):
    field = truth[:, :, 0] if truth.ndim == 3 else truth
    total = np.zeros(field.shape)
    for value, mu, sigma in ((field.real, posterior.mean.real,
                              np.maximum(posterior.sigma_real, 1e-300)),
                             (field.imag, posterior.mean.imag,
                              np.maximum(posterior.sigma_imag, 1e-300))):
        low, high = mu - Z95 * sigma, mu + Z95 * sigma
        total += 0.5 * ((high - low) + (2.0 / ALPHA95)
                        * (np.maximum(low - value, 0) + np.maximum(value - high, 0)))
    return total


# ---------------------------------------------------------------- the pipeline
class ResponseUQ:
    """Marginalise the calibration scales and report the response surface."""

    def __init__(self, rom: RMRomReference, networks: Sequence[tuple], frequencies_hz,
                 prior_at_map, masks=None):
        self.rom = rom
        self.system = rom.system
        self.cloud = self.system.cloud
        self.plate = self.system.plate
        self.frequencies = np.asarray(frequencies_hz, float)
        self.prior_at_map = np.asarray(prior_at_map)
        self.scales = field_scales(self.prior_at_map, self.plate)
        self.masks = essential_masks(self.cloud) if masks is None else masks
        self.networks = list(networks)
        if not self.networks:
            raise ValueError("at least one trained initialisation is required")

    # -- construction ------------------------------------------------------
    @classmethod
    def from_run(cls, rom, run_dir, seed, ensemble_size=3):
        """Rebuild the stage from a stored Bayesian run directory."""
        run_dir = Path(run_dir) / f"seed_{int(seed)}"
        posterior = run_dir / "parameter_posterior.json"
        import json

        parameters = json.loads(posterior.read_text(encoding="utf-8"))["map_parameters"]
        alpha = [float(parameters[name]) for name in PARAMETER_NAMES]
        frequencies = np.unique(pd.read_csv(run_dir / "observations.csv")
                                .frequency_hz.to_numpy(float))
        prior = rom.sweep_nodes(frequencies, E_scale=alpha[0], eta_scale=alpha[1],
                                load_scale=alpha[2])
        networks = []
        for index in range(1, int(ensemble_size) + 1):
            net, coefficients = load_network(
                run_dir / f"feature_model_{index:02d}" / "map_network.pt")
            networks.append((net, coefficients))
        return cls(rom, networks, frequencies, prior)

    # -- stage 2 and 3 -----------------------------------------------------
    def samples_from_posterior(self, samples_csv, count, seed=0):
        """Draw scale vectors from the stored Laplace posterior."""
        frame = pd.read_csv(samples_csv)
        draws = frame[list(PARAMETER_NAMES)].to_numpy(float)
        rng = np.random.default_rng(int(seed))
        if int(count) >= len(draws):
            return draws
        return draws[rng.choice(len(draws), int(count), replace=False)]

    def response_ensemble(self, draws, verbose=False):
        """Push each draw through the forward model and the frozen representation."""
        draws = np.atleast_2d(np.asarray(draws, float))
        members = np.empty((len(draws), len(self.networks), len(self.frequencies), self.cloud.n),
                           complex)
        for index, alpha in enumerate(draws):
            prior = self.rom.sweep_nodes(self.frequencies, E_scale=alpha[0],
                                         eta_scale=alpha[1], load_scale=alpha[2])
            for model, (net, coefficients) in enumerate(self.networks):
                members[index, model] = displacement_track(
                    net, coefficients, prior, self.frequencies, self.cloud, self.plate,
                    self.scales, self.masks)
            if verbose and (index + 1) % 8 == 0:
                print(f"[response-uq] {index + 1}/{len(draws)} draws", flush=True)
        return ResponseEnsemble(self.frequencies, np.asarray(self.cloud.xy), draws, members,
                                self.scales, self.masks)

    # -- stage 5 -----------------------------------------------------------
    def posterior(self, ensemble: ResponseEnsemble, within_real, within_imag,
                  kappa, label="response carrier"):
        """Predictive distribution: coefficient posterior plus the declared floor.

        ``within_real``/``within_imag`` are the representation variances of the
        reported conditional posterior (the last-layer blocks plus the spread
        across initialisations), with any linearised parameter term removed.
        """
        components = ensemble.variance_components()
        alpha = np.mean(np.abs(components["by_alpha"] - ensemble.mean) ** 2, axis=0)
        base_real = within_real + 0.5 * alpha
        base_imag = within_imag + 0.5 * alpha
        kappa = np.asarray(kappa, float)
        if kappa.ndim == 1:
            kappa = np.broadcast_to(kappa[:, None], ensemble.mean.shape)
        delta = (kappa * np.abs(ensemble.mean)) ** 2
        return ResponsePosterior(
            frequencies_hz=ensemble.frequencies_hz,
            coordinates=ensemble.coordinates,
            mean=ensemble.mean,
            sigma_real=np.sqrt(base_real + delta),
            sigma_imag=np.sqrt(base_imag + delta),
            active=base_real > 1e-24,
            kappa=kappa,
            label=label,
        )

    # -- conformal level ---------------------------------------------------
    def conformal_level(self, ensemble, within_real, within_imag, observations,
                        bands=None, shape=None, target=0.95):
        """Split-conformal multiplier on the sensors held out of the field fit.

        The sensors in ``observations`` flagged ``holdout`` were not used to fit the
        field, so their standardised residuals are exchangeable with a field point as
        far as the fitted representation is concerned.  The returned multiplier is the
        smallest one whose elliptic inclusion on those points reaches ``target``.
        """
        table = observations.table if hasattr(observations, "table") else observations
        sensors = table.drop_duplicates("sensor_id").sort_values("sensor_id")
        order = {sid: index for index, sid in enumerate(sensors.sensor_id)}
        design = ObservationOperator.from_coordinates(
            self.cloud.xy, sensors[["x", "y"]].to_numpy(float)).matrix
        hold = table[table.split == "holdout"]
        held = sorted(hold.sensor_id.unique())
        rows = [order[sid] for sid in held]
        mean = ensemble.mean
        alpha = np.mean(np.abs(ensemble.variance_components()["by_alpha"] - mean) ** 2, axis=0)
        sensor_mean = np.asarray(design[rows] @ mean.T).T
        sensor_real = np.asarray(design[rows] @ (within_real + 0.5 * alpha).T).T
        sensor_imag = np.asarray(design[rows] @ (within_imag + 0.5 * alpha).T).T
        amplitude = np.abs(sensor_mean)
        measured = np.zeros(sensor_mean.shape, complex)
        noise = np.zeros(sensor_mean.shape)
        for index, frequency in enumerate(self.frequencies):
            block = hold[np.isclose(hold.frequency_hz, frequency)].sort_values("sensor_id")
            if len(block) != len(held):
                continue
            slot = [held.index(sid) for sid in block.sensor_id]
            measured[index, slot] = block.real_response.to_numpy(float) \
                + 1j * block.imag_response.to_numpy(float)
            noise[index, slot] = block.noise_std.to_numpy(float)

        band = np.ones(len(self.frequencies), bool) if bands is None else np.asarray(bands, bool)
        shape = np.ones(len(self.frequencies)) if shape is None else np.asarray(shape, float)

        def inclusion(kappa):
            gain = (kappa * shape[band][:, None] * amplitude[band]) ** 2
            total = np.sqrt(sensor_real[band] ** 2 + gain + 0.5 * noise[band] ** 2)
            total_imag = np.sqrt(sensor_imag[band] ** 2 + gain + 0.5 * noise[band] ** 2)
            z = ((measured[band].real - sensor_mean[band].real) / total) ** 2 \
                + ((measured[band].imag - sensor_mean[band].imag) / total_imag) ** 2
            return float(np.mean(z <= CHI2_95))

        low, high = 0.0, 30.0
        if inclusion(high) < target:
            return high
        for _ in range(80):
            mid = 0.5 * (low + high)
            if inclusion(mid) >= target:
                high = mid
            else:
                low = mid
        return float(high)

    # -- appendix diagnostic ----------------------------------------------
    def diagnostic_parameters(self, samples_csv):
        """The scales, reported once, as a process variable and not as a result."""
        frame = pd.read_csv(samples_csv)
        summary = frame[list(PARAMETER_NAMES)].describe(percentiles=[0.025, 0.5, 0.975])
        return summary.T[["mean", "std", "2.5%", "50%", "97.5%"]]


# -------------------------------------------------------------------- surfaces
def summarize(posterior: ResponsePosterior, truth, bands=None):
    """Every reported reliability statement, on the response."""
    field = truth[:, :, 0] if truth.ndim == 3 else truth
    frequency = posterior.frequencies_hz
    half = posterior.half_width
    error = np.abs(posterior.mean - field)
    inside = posterior.inclusion(field)
    active = posterior.active
    if bands is None:
        bands = ((frequency <= 250.0), (frequency >= 1000.0))
    rows = []
    score = posterior.interval_score(field)
    offset = posterior.mean - field
    for index, value in enumerate(frequency):
        use = active[index]
        rows.append({
            "frequency_hz": float(value),
            "relative_error": float(np.linalg.norm(offset[index])
                                    / max(np.linalg.norm(field[index]), 1e-300)),
            "mean_error": float(np.mean(error[index][use])),
            "mean_half_width": float(np.mean(half[index][use])),
            "r_j": float(np.mean(error[index][use]) / np.mean(half[index][use])),
            "inclusion": float(np.mean(inside[index][use])),
            "interval_score": float(np.mean(score[index][use])),
        })
    frame = pd.DataFrame(rows)
    node_average = np.asarray([np.mean(half[:, n][active[:, n]]) for n in range(half.shape[1])
                               if active[:, n].any()])
    summary = {
        "label": posterior.label,
        "inclusion": float(np.mean(inside[active])),
        "inclusion_by_band": [float(np.mean(inside[mask][active[mask]])) for mask in bands],
        "r_j_median": float(np.median(frame.r_j)),
        "r_j_by_band": [float(np.median(frame.r_j[mask])) for mask in bands],
        "width_spread": float(node_average.max() / node_average.min()),
        "interval_score": float(np.mean(score[active])),
        "relative_error_mean": float(frame.relative_error.mean()),
    }
    return summary, frame


def resonance_profile(posterior: ResponsePosterior, truth, frequency_hz):
    """Standardised residual map and inclusion at one resonance."""
    field = truth[:, :, 0] if truth.ndim == 3 else truth
    index = int(np.flatnonzero(np.isclose(posterior.frequencies_hz, frequency_hz))[0])
    z = np.sqrt(_chi2(posterior, field)[index])
    active = posterior.active[index]
    node = int(np.argmax(np.where(active, z, -np.inf)))
    return {
        "frequency_hz": float(frequency_hz),
        "inclusion": float(np.mean(z[active] <= np.sqrt(CHI2_95))),
        "max_z": float(z[node]),
        "max_z_xy": [float(v) for v in posterior.coordinates[node]],
        "z": z,
    }
