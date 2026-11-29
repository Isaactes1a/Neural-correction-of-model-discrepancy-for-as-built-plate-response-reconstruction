"""Low-dimensional calibration for the mixed RM physical prior."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .observations import ObservationOperator, ObservationSet, convert_response_type
from .rm_forward import resolve_forward_reference


@dataclass
class CalibrationResult:
    E_scale: float
    eta_scale: float
    load_scale: float
    cost: float
    optimality: float
    nfev: int
    success: bool
    message: str

    def as_dict(self):
        return self.__dict__.copy()


def _observation_grid(observations: ObservationSet):
    d = convert_response_type(observations.table, "displacement")
    d = d[d.split == "train"].copy()
    frequencies = np.sort(d.frequency_hz.unique())
    sensor_ids = sorted(d.sensor_id.unique())
    coords = np.array(
        [[d.loc[d.sensor_id == sid, "x"].iloc[0], d.loc[d.sensor_id == sid, "y"].iloc[0]] for sid in sensor_ids]
    )
    response = np.empty((len(frequencies), len(sensor_ids)), complex)
    sigma = np.empty_like(response.real)
    for i, f in enumerate(frequencies):
        g = d[d.frequency_hz == f].set_index("sensor_id")
        response[i] = g.loc[sensor_ids].real_response.to_numpy() + 1j * g.loc[sensor_ids].imag_response.to_numpy()
        sigma[i] = g.loc[sensor_ids].noise_std.to_numpy()
    return frequencies, sensor_ids, coords, response, sigma


def calibrate_rm_parameters(
    system,
    observations: ObservationSet,
    settings: dict,
    analytic_reference=None,
    rom_reference=None,
) -> CalibrationResult:
    frequencies, _, coords, measured, sigma = _observation_grid(observations)
    requested = settings.get("frequencies_hz")
    if requested:
        requested = np.asarray(requested, float)
        keep = np.array([np.any(np.isclose(f, requested)) for f in frequencies])
        frequencies, measured, sigma = frequencies[keep], measured[keep], sigma[keep]
    bounds = settings.get("bounds", {})
    lower = np.array([bounds.get("E_scale", [0.9, 1.1])[0], bounds.get("eta_scale", [0.5, 2.0])[0], bounds.get("load_scale", [0.8, 1.2])[0]])
    upper = np.array([bounds.get("E_scale", [0.9, 1.1])[1], bounds.get("eta_scale", [0.5, 2.0])[1], bounds.get("load_scale", [0.8, 1.2])[1]])
    sigma = np.maximum(sigma, 1e-30)
    reg = float(settings.get("regularization", 1e-2))
    # The forward model is named by the settings, not by the calibrator; the
    # response it returns is the only thing this stage requires of it.
    reference = resolve_forward_reference(
        settings,
        system,
        analytic_reference=analytic_reference,
        rom_reference=rom_reference,
        default="direct_rbffd",
    )

    def residual(x):
        states = reference.sweep(
            coords,
            frequencies,
            E_scale=float(x[0]),
            eta_scale=float(x[1]),
            load_scale=float(x[2]),
        )
        predicted = states[:, :, 0]
        z = (predicted - measured) / sigma
        return np.r_[z.real.ravel(), z.imag.ravel(), np.sqrt(reg) * (x - 1.0)]

    result = least_squares(
        residual,
        x0=np.ones(3),
        bounds=(lower, upper),
        max_nfev=int(settings.get("max_nfev", 30)),
        xtol=float(settings.get("xtol", 1e-5)),
        ftol=float(settings.get("ftol", 1e-5)),
        gtol=float(settings.get("gtol", 1e-5)),
    )
    return CalibrationResult(
        E_scale=float(result.x[0]),
        eta_scale=float(result.x[1]),
        load_scale=float(result.x[2]),
        cost=float(result.cost),
        optimality=float(result.optimality),
        nfev=int(result.nfev),
        success=bool(result.success),
        message=str(result.message),
    )
