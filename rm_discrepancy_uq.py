"""Response-level model-form discrepancy model for the mixed-RM reconstruction.

The inference target is the error field of one as-built unit,

    e(x, f) = q*(x, f) - q_hat(x, f),

not the calibration scales and not the sensor noise.  The diagnostics in
``scripts/diagnose_response_error_field.py`` fix the construction:

    e(x, f) = A(x, f) * z(x, f),
    z       ~ GP(0, K_x(lx) (x) K_f(lf_b)),          E|z|^2 = 1,
    A(x, f)^2 = a(f)^2 + (b(f) * |q_hat(x, f)|)^2.

Two amplitude terms are needed, and the relative one alone fails: the measured
error carries an additive floor on top of the component that follows the local
response.  A purely relative model has zero width wherever ``q_hat`` vanishes
and therefore under-covers every low-amplitude node (measured: 0.11 instead of
0.95), while it over-covers the antinodes.

The floor ``a(f)`` is an *absolute* scale in metres.  An earlier version tied it
to the response level of the frequency, ``a(f) = tau_u sigma_ref(f)`` with
``sigma_ref(f) = rms_x |q_hat(x, f)|``, which forces the spatial RMS of the
error to be exactly proportional to the response RMS.  Measured against the
Abaqus truth that proportionality fails: the log-log slope of error RMS against
response RMS is 0.55, not 1, because across the band the error RMS is nearly
constant while the response RMS changes by a factor of twenty-four.  The tie
therefore over-predicts the error where the response is weak and under-predicts
it where the response is strong, and it is the dominant miscalibration of the
first model.  ``response_tied_profile`` keeps that form available for the
before-and-after comparison; the default is the free absolute floor.

Both profiles are piecewise linear in log frequency with a small number of
knots, estimated from the sensors.  The two spatial and frequency length scales
are declared, not estimated: with nine sensors spaced wider than the coherence
length, the marginal likelihood is flat along them and the maximiser is not a
meaningful estimate (documented in the validation report).

Observations enter through the sensor operator

    r = y - H q_hat = H diag(A_f) z + noise,

which is linear in ``z``.  The barycentric operator ``H`` is sparse, so the
sensor covariance is assembled band by band and the marginal likelihood is exact
at O((n_s n_f)^2), with n_s n_f <= 700 for the present benchmarks.

Feeding the (benchmark-only) sensor-resolution error as a noise-free observation
gives the *ceiling*: the best any method that sees only the sensors can do at the
declared length scales.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.stats import chi2, ncx2

SQRT_3 = np.sqrt(3.0)


# --------------------------------------------------------------------- kernels
def matern32(distance, length):
    scaled = SQRT_3 * np.asarray(distance, float) / float(length)
    return (1.0 + scaled) * np.exp(-scaled)


def spatial_kernel(xy, xy_other, length):
    delta = np.asarray(xy, float)[:, None, :] - np.asarray(xy_other, float)[None, :, :]
    return matern32(np.linalg.norm(delta, axis=2), length)


def frequency_kernel(frequencies, length, low, high):
    """Exponential correlation inside one band; zero across the gap."""
    inside = (frequencies >= low - 1e-9) & (frequencies <= high + 1e-9)
    gap = np.abs(frequencies[inside][:, None] - frequencies[inside][None, :])
    return inside, np.exp(-gap / float(length))


# ------------------------------------------------------------------ containers
@dataclass
class Design:
    """One reconstruction run, reduced to what the discrepancy model needs."""

    frequencies: np.ndarray
    coordinates: np.ndarray
    reconstruction: np.ndarray      # complex (n_freq, n_node)
    operator: np.ndarray            # dense barycentric operator (n_sensor, n_node)
    residuals: np.ndarray           # complex (n_freq, n_sensor)
    noise_sd: np.ndarray            # (n_sensor,)
    bands: dict
    sensor_xy: np.ndarray = None
    sensor_ids: list = field(default_factory=list)

    def __post_init__(self):
        self.frequencies = np.asarray(self.frequencies, float)
        self.reconstruction = np.asarray(self.reconstruction, complex)
        self.operator = np.asarray(self.operator, float)
        self.residuals = np.asarray(self.residuals, complex)
        self.noise_sd = np.asarray(self.noise_sd, float)
        self.band = np.asarray([self.band_of(f) for f in self.frequencies])
        self.reference = np.sqrt(np.mean(np.abs(self.reconstruction) ** 2, axis=1))
        # Nodes whose reconstruction vanishes at every frequency are the essential
        # (hard-constrained) ones; the discrepancy cannot move them.
        self.node_mask = (np.abs(self.reconstruction).max(axis=0) > 0.0).astype(float)
        self.support, self.weights = self._support()

    def band_of(self, frequency):
        for index, (low, high) in enumerate(self.bands.values()):
            if low - 1e-9 <= frequency <= high + 1e-9:
                return index
        raise ValueError(f"frequency {frequency} outside every band")

    def _support(self):
        """Union of barycentric stencils and the (n_sensor, n_support) weights."""
        rows, cols = [], []
        for sensor in range(self.operator.shape[0]):
            index = np.flatnonzero(np.abs(self.operator[sensor]) > 1e-12)
            rows.append(index)
            cols.append(self.operator[sensor, index])
        unique = np.unique(np.concatenate(rows))
        position = {int(node): slot for slot, node in enumerate(unique)}
        weights = np.zeros((self.operator.shape[0], len(unique)))
        for sensor, (index, values) in enumerate(zip(rows, cols)):
            for node, value in zip(index, values):
                weights[sensor, position[int(node)]] = value
        return unique, weights

    def amplitude(self, floor, relative, nodes=None):
        """A(x, f)^2 = floor(f)^2 + (relative(f) |q_hat(x, f)|)^2 on a node subset.

        ``floor`` is in metres and ``relative`` is dimensionless; both are given
        per frequency (scalars are broadcast).

        Essential boundary degrees of freedom carry an exact hard constraint: the
        reconstruction is identically zero there at every frequency, so the
        response error is zero and the amplitude profile must vanish too.  The
        mask is read off the reconstruction rather than assumed (``node_mask``).
        """
        if nodes is None:
            reconstruction = self.reconstruction
            mask = self.node_mask
        else:
            reconstruction = self.reconstruction[:, nodes]
            mask = np.ones(len(nodes))
        absolute = np.broadcast_to(np.asarray(floor, float), self.frequencies.shape)[:, None]
        proportional = np.broadcast_to(np.asarray(relative, float),
                                       self.frequencies.shape)[:, None]
        return np.sqrt(absolute ** 2 + (proportional * np.abs(reconstruction)) ** 2) \
            * mask[None, :]


def response_tied_profile(design, tau_absolute, tau_relative):
    """The earlier amplitude model, kept for the before-and-after comparison.

    Returns ``(floor, relative)`` with ``floor(f) = tau_u,band(f) sigma_ref(f)``,
    which forces the spatial RMS of the error to be proportional to the response
    RMS of the frequency.
    """
    floor = np.asarray(tau_absolute, float)[design.band] * design.reference
    relative = np.asarray(tau_relative, float)[design.band]
    return floor, relative

# ------------------------------------------------------------------ the model
class DiscrepancyModel:
    """Marginal likelihood and posterior of the unit-variance discrepancy field."""

    def __init__(self, design: Design, spatial_length, frequency_length,
                 floor, relative, ridge=1e-12):
        self.design = design
        self.spatial_length = float(spatial_length)
        self.frequency_length = float(frequency_length)
        self.floor = np.broadcast_to(np.asarray(floor, float), design.frequencies.shape).copy()
        self.relative = np.broadcast_to(np.asarray(relative, float),
                                        design.frequencies.shape).copy()
        self.ridge = float(ridge)
        amplitude = design.amplitude(self.floor, self.relative)
        # W_f maps a unit-variance support field to sensor values at frequency f.
        self.projected = design.weights[None, :, :] * amplitude[:, design.support][:, None, :]

    # -- assembly ----------------------------------------------------------
    def _band_frequency(self):
        return [frequency_kernel(self.design.frequencies, self.frequency_length, low, high)
                for low, high in self.design.bands.values()]

    def covariance(self):
        """Sensor covariance K_r, shape (n_f, n_s, n_f, n_s), real symmetric."""
        design = self.design
        sensors = np.arange(design.operator.shape[0])
        spatial = spatial_kernel(design.coordinates[design.support],
                                 design.coordinates[design.support],
                                 self.spatial_length)
        folded = self.projected @ spatial
        projected = np.einsum("fia,gja->figj", folded, self.projected, optimize=True)

        n_frequency = len(design.frequencies)
        total = np.zeros((n_frequency, len(sensors), n_frequency, len(sensors)))
        for inside, correlation in self._band_frequency():
            index = np.flatnonzero(inside)
            block = projected[np.ix_(index, sensors, index, sensors)]
            total[np.ix_(index, sensors, index, sensors)] += correlation[:, None, :, None] * block
        diagonal = np.arange(n_frequency)
        total[diagonal[:, None], sensors[None, :], diagonal[:, None], sensors[None, :]] += \
            design.noise_sd ** 2
        return total

    def matrix(self):
        covariance = self.covariance()
        shape = covariance.shape
        matrix = covariance.reshape(shape[0] * shape[1], shape[2] * shape[3])
        ridge = self.ridge * np.trace(matrix) / matrix.shape[0]
        return matrix + ridge * np.eye(matrix.shape[0])

    def log_likelihood(self, residuals=None):
        residuals = self.design.residuals if residuals is None else residuals
        matrix = self.matrix()
        vector = np.asarray(residuals, complex).ravel()
        factor = np.linalg.cholesky(matrix)
        solved = solve_triangular(factor, vector, lower=True)
        logdet = 2.0 * float(np.sum(np.log(np.abs(np.diag(factor)))))
        return float(-np.sum(np.abs(solved) ** 2) - logdet - matrix.shape[0] * np.log(np.pi))


def hat_basis(frequencies, n_knot):
    """Piecewise-linear partition of unity on ``n_knot`` uniformly spaced knots.

    ``B @ theta`` with all ``theta`` equal reproduces that constant, so an
    independent prior on the coefficients shrinks the profile towards a constant
    one and ``n_knot = 1`` is exactly the band-constant model.
    """
    frequencies = np.asarray(frequencies, float)
    if n_knot == 1:
        return np.ones((frequencies.size, 1))
    knots = np.linspace(frequencies.min(), frequencies.max(), n_knot)
    basis = np.zeros((frequencies.size, n_knot))
    index = np.clip(np.searchsorted(knots, frequencies, side="right") - 1, 0, n_knot - 2)
    weight = (frequencies - knots[index]) / (knots[index + 1] - knots[index])
    basis[np.arange(frequencies.size), index] = 1.0 - weight
    basis[np.arange(frequencies.size), index + 1] += weight
    return basis


@dataclass
class ProfileBasis:
    """Maps coefficients to the two log-amplitude profiles of one band.

        log a(f) = log floor_shape(f) + floor_matrix @ theta[:n_floor]
        log b(f) = log relative_shape(f) + relative_matrix @ theta[n_floor:]

    Each coefficient carries an independent log-normal prior.  ``n_knot = 1``
    for both parts reproduces a band-constant amplitude.
    """

    floor_shape: np.ndarray
    floor_matrix: np.ndarray
    relative_shape: np.ndarray
    relative_matrix: np.ndarray
    floor_prior: np.ndarray
    relative_prior: np.ndarray
    label: str = ""

    @property
    def size(self):
        return self.floor_matrix.shape[1] + self.relative_matrix.shape[1]

    def prior_median(self):
        return np.concatenate([self.floor_prior, self.relative_prior])

    def profiles(self, theta):
        floor = np.exp(np.log(self.floor_shape) + self.floor_matrix @ theta[:self.floor_matrix.shape[1]])
        relative = np.exp(np.log(self.relative_shape)
                          + self.relative_matrix @ theta[self.floor_matrix.shape[1]:])
        return floor, relative


def free_basis(frequencies, n_floor, n_relative, floor_median, relative_median):
    """Free absolute floor and free relative fraction, piecewise linear in f."""
    m = len(frequencies)
    return ProfileBasis(
        floor_shape=np.ones(m), floor_matrix=hat_basis(frequencies, n_floor),
        relative_shape=np.ones(m), relative_matrix=hat_basis(frequencies, n_relative),
        floor_prior=np.full(n_floor, float(floor_median)),
        relative_prior=np.full(n_relative, float(relative_median)),
        label=f"free ({n_floor}+{n_relative})")


def tied_basis(frequencies, reference, n_relative, tau_median, relative_median):
    """Response-tied floor ``a(f) = tau sigma_ref(f)``, relative fraction free."""
    m = len(reference)
    return ProfileBasis(
        floor_shape=np.asarray(reference, float), floor_matrix=np.ones((m, 1)),
        relative_shape=np.ones(m), relative_matrix=hat_basis(frequencies, n_relative),
        floor_prior=np.full(1, float(tau_median)),
        relative_prior=np.full(n_relative, float(relative_median)),
        label=f"response-tied (1+{n_relative})")


FLOOR_BOUNDS = (np.log(1e-12), np.log(1e-2))
RELATIVE_BOUNDS = (np.log(1e-5), np.log(3.0))


def fit_profile_posterior(design: Design, band_index, spatial_length, frequency_length,
                          basis: ProfileBasis, prior_log_sd=0.7, starts=None,
                          verbose=False):
    """Laplace posterior of the amplitude profile of one band.

    The amplitudes are not identified from a residual whose variance is already
    at the noise floor, so the estimator is the posterior mean of the squared
    amplitude under a declared log-normal prior: informative data pull it in,
    uninformative data leave it at the prior.  Maximising the likelihood instead
    would return zero and produce intervals of zero width exactly where the error
    is largest.

    Returns the mode, the Laplace covariance of the coefficients, the posterior
    mean squares of the two profiles at every frequency of the band, and the
    contraction of each coefficient (posterior sd over prior sd).
    """
    names = list(design.bands)
    select = design.band == band_index
    low, high = list(design.bands.values())[band_index]
    band = Design(frequencies=design.frequencies[select], coordinates=design.coordinates,
                  reconstruction=design.reconstruction[select], operator=design.operator,
                  residuals=design.residuals[select], noise_sd=design.noise_sd,
                  bands={names[band_index]: (low, high)}, sensor_xy=design.sensor_xy,
                  sensor_ids=design.sensor_ids)
    median = np.log(np.asarray(basis.prior_median(), float))
    scale = np.full(basis.size, float(prior_log_sd))
    n_floor = basis.floor_matrix.shape[1]
    bounds = [FLOOR_BOUNDS] * n_floor + [RELATIVE_BOUNDS] * basis.relative_matrix.shape[1]

    def objective(theta):
        floor, relative = basis.profiles(theta)
        model = DiscrepancyModel(band, spatial_length, frequency_length, floor, relative)
        penalty = 0.5 * np.sum(((theta - median) / scale) ** 2)
        return -(model.log_likelihood() - penalty)

    if starts is None:
        starts = [median]
        for spread in (0.5, -0.5):
            starts.append(median + spread)
    best = None
    for start in starts:
        candidate = minimize(objective, np.clip(start, [lo for lo, _ in bounds],
                                                [hi for _, hi in bounds]),
                             method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": 400, "ftol": 1e-12})
        if best is None or candidate.fun < best.fun:
            best = candidate
    mode = np.asarray(best.x)
    size = basis.size

    step = 0.05
    hessian = np.zeros((size, size))
    base = objective(mode)
    diagonal = [objective(mode + step * np.eye(size)[i]) for i in range(size)]
    for i in range(size):
        for j in range(i, size):
            plus = mode.copy(); plus[i] += step; plus[j] += step
            value = (objective(plus) - diagonal[i] - diagonal[j] + base) / (step * step)
            hessian[i, j] = hessian[j, i] = value
    covariance = np.linalg.inv(0.5 * (hessian + hessian.T))
    # Posterior mean of the squared profiles: A^2 = a^2 + b^2 |q_hat|^2 and the
    # covariance of the coefficients acts on the log profiles, so
    # E[a(f)^2] = exp(2 log a(f) + 2 Var(log a(f))).
    floor_covariance = basis.floor_matrix @ covariance[:n_floor, :n_floor] \
        @ basis.floor_matrix.T
    relative_covariance = basis.relative_matrix @ covariance[n_floor:, n_floor:] \
        @ basis.relative_matrix.T
    floor_mode, relative_mode = basis.profiles(mode)
    floor_square = np.exp(2.0 * np.log(floor_mode) + 2.0 * np.diag(floor_covariance))
    relative_square = np.exp(2.0 * np.log(relative_mode) + 2.0 * np.diag(relative_covariance))
    contraction = np.sqrt(np.diag(covariance)) / scale
    if verbose:
        print(f"[discrepancy] band {names[band_index]}: floor "
              f"{np.round(floor_mode, 3)}, relative {np.round(relative_mode, 4)}, "
              f"contraction {np.round(contraction, 3)}")
    return {
        "band": names[band_index],
        "basis": basis.label,
        "coefficients": mode.tolist(),
        "coefficient_log_sd": np.sqrt(np.diag(covariance)).tolist(),
        "coefficient_covariance": covariance.tolist(),
        "floor": floor_mode.tolist(),
        "relative": relative_mode.tolist(),
        "floor_mean_square": floor_square.tolist(),
        "relative_mean_square": relative_square.tolist(),
        "frequencies": band.frequencies.tolist(),
        "contraction": contraction.tolist(),
        "contraction_min": float(contraction.min()),
        "log_sd_min": float(np.sqrt(np.diag(covariance)).min()),
        "prior_median": basis.prior_median().tolist(),
        "prior_log_sd": float(prior_log_sd),
        "band_count": len(list(design.bands)),
        "negative_log_posterior": float(best.fun),
    }


def assemble_profile(design: Design, records):
    """Per-frequency floor and relative arrays from the per-band records."""
    floor = np.zeros(len(design.frequencies))
    relative = np.zeros(len(design.frequencies))
    for index, record in enumerate(records):
        select = design.band == index
        floor[select] = record["floor_mean_square"]
        relative[select] = record["relative_mean_square"]
    return np.sqrt(floor), np.sqrt(relative)


@dataclass
class DiscrepancyPosterior:
    """Posterior of the response error through the amplitude profile."""

    frequencies: np.ndarray
    coordinates: np.ndarray
    reconstruction: np.ndarray
    amplitude: np.ndarray            # real (n_freq, n_point)
    field_mean: np.ndarray           # complex (n_freq, n_point), E[z | r]
    field_variance: np.ndarray       # real (n_freq, n_point), Var(z | r) <= 1
    label: str = ""

    def error_mean(self):
        return self.amplitude * self.field_mean

    def error_variance(self):
        return self.amplitude ** 2 * self.field_variance

    def centre(self):
        return self.reconstruction + self.error_mean()

    def half_width(self, level=0.95):
        return np.sqrt(chi2.ppf(level, 2) * 0.5 * self.error_variance())

    def inclusion(self, truth, level=0.95):
        statistic = np.abs(np.asarray(truth) - self.centre()) ** 2 \
            / np.maximum(0.5 * self.error_variance(), 1e-300)
        return statistic <= chi2.ppf(level, 2)

    def tolerance_probability(self, tolerance):
        variance = np.maximum(self.error_variance(), 1e-300)
        noncentrality = 2.0 * np.abs(self.error_mean()) ** 2 / variance
        return ncx2.cdf(2.0 * np.asarray(tolerance, float) ** 2 / variance, 2, noncentrality)


def posterior(model: DiscrepancyModel, residuals=None, points=None, reconstruction=None,
              chunk=64, label=""):
    """Condition the unit-variance discrepancy field on the sensor residuals."""
    design = model.design
    n_frequency = len(design.frequencies)
    n_sensor = design.operator.shape[0]
    if points is None:
        points = design.coordinates
        reconstruction = design.reconstruction
        mask = design.node_mask
    else:
        points = np.asarray(points, float)
        if reconstruction is None:
            raise ValueError("reconstruction is required when points are not the nodes")
        reconstruction = np.asarray(reconstruction, complex)
        mask = np.ones(reconstruction.shape[1])
    amplitude = np.sqrt(
        model.floor[:, None] ** 2
        + (model.relative[:, None] * np.abs(reconstruction)) ** 2
    ) * mask[None, :]

    matrix = model.matrix()
    factor = np.linalg.cholesky(matrix)
    vector = np.asarray(design.residuals if residuals is None else residuals, complex).ravel()
    solved = solve_triangular(factor, vector, lower=True)

    spatial = spatial_kernel(points, design.coordinates[design.support], model.spatial_length)
    frequency = np.zeros((n_frequency, n_frequency))
    for inside, correlation in model._band_frequency():
        index = np.flatnonzero(inside)
        frequency[np.ix_(index, index)] = correlation

    field_mean = np.zeros((n_frequency, len(points)), complex)
    explained = np.zeros((n_frequency, len(points)))
    for start in range(0, len(points), chunk):
        nodes = np.arange(start, min(start + chunk, len(points)))
        cross = np.einsum("fsa,na->nfs", model.projected, spatial[nodes])   # (n, n_f, n_s)
        block = np.einsum("ft,nts->nfts", frequency, cross)                 # (n, n_f, n_t, n_s)
        coupling = block.reshape(len(nodes) * n_frequency, n_frequency * n_sensor)
        solved_block = solve_triangular(factor, coupling.T, lower=True)
        field_mean[:, nodes] = (solved_block.conj().T @ solved).reshape(
            len(nodes), n_frequency).T
        explained[:, nodes] = np.sum(np.abs(solved_block) ** 2, axis=0).reshape(
            len(nodes), n_frequency).T

    field_variance = np.maximum(1.0 - explained, 0.0)
    return DiscrepancyPosterior(
        frequencies=design.frequencies,
        coordinates=points,
        reconstruction=reconstruction,
        amplitude=amplitude,
        field_mean=field_mean,
        field_variance=field_variance,
        label=label,
    )
