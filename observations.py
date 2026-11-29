"""Sensor observation operators and canonical complex FRF data I/O."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat, savemat
from scipy.spatial import Delaunay, cKDTree


CANONICAL_COLUMNS = (
    "frequency_hz",
    "sensor_id",
    "x",
    "y",
    "real_response",
    "imag_response",
    "response_type",
    "noise_std",
    "split",
    "measurement_id",
    "replicate_id",
    "sigma_real",
    "sigma_imag",
    "corr_real_imag",
    "quality_flag",
)


@dataclass
class ObservationOperator:
    node_xy: np.ndarray
    sensor_xy: np.ndarray
    matrix: sparse.csr_matrix

    @classmethod
    def from_coordinates(cls, node_xy, sensor_xy, tolerance=1e-12):
        node_xy = np.asarray(node_xy, float)
        sensor_xy = np.asarray(sensor_xy, float)
        if sensor_xy.ndim != 2 or sensor_xy.shape[1] != 2:
            raise ValueError("sensor_xy must have shape (n_sensor, 2)")
        tree = cKDTree(node_xy)
        dist, nearest = tree.query(sensor_xy, k=1)
        tri = Delaunay(node_xy)
        rows, cols, vals = [], [], []
        for i, point in enumerate(sensor_xy):
            if dist[i] <= tolerance:
                rows.append(i); cols.append(int(nearest[i])); vals.append(1.0)
                continue
            simplex = int(tri.find_simplex(point))
            if simplex < 0:
                raise ValueError(f"Sensor {i} at {point.tolist()} lies outside the nodal convex hull")
            transform = tri.transform[simplex]
            bary = transform[:2] @ (point - transform[2])
            weights = np.r_[bary, 1.0 - bary.sum()]
            vertices = tri.simplices[simplex]
            for vertex, weight in zip(vertices, weights):
                rows.append(i); cols.append(int(vertex)); vals.append(float(weight))
        H = sparse.csr_matrix((vals, (rows, cols)), shape=(len(sensor_xy), len(node_xy)))
        return cls(node_xy, sensor_xy, H)

    def apply(self, nodal_values):
        values = np.asarray(nodal_values)
        if values.ndim == 1:
            return self.matrix @ values
        if values.shape[-1] == len(self.node_xy):
            return np.asarray([self.matrix @ row for row in values])
        if values.shape[0] == len(self.node_xy):
            return self.matrix @ values
        raise ValueError(f"Cannot apply observation matrix to shape {values.shape}")


@dataclass
class ObservationSet:
    table: pd.DataFrame

    def __post_init__(self):
        self.table = canonicalize_observation_table(self.table)

    @property
    def complex_response(self):
        return self.table.real_response.to_numpy() + 1j * self.table.imag_response.to_numpy()

    def subset(self, split: str):
        return ObservationSet(self.table[self.table.split == split].reset_index(drop=True))

    def to_file(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".csv":
            self.table.to_csv(path, index=False)
        elif path.suffix.lower() == ".mat":
            savemat(path, {c: self.table[c].to_numpy() for c in CANONICAL_COLUMNS})
        elif path.suffix.lower() in (".h5", ".hdf5"):
            import h5py

            with h5py.File(path, "w") as handle:
                for c in CANONICAL_COLUMNS:
                    values = self.table[c].to_numpy()
                    if values.dtype.kind in "OUS":
                        values = values.astype("S")
                    handle.create_dataset(c, data=values)
        else:
            raise ValueError(f"Unsupported observation format: {path.suffix}")

    @classmethod
    def from_file(cls, path):
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".csv":
            table = pd.read_csv(path)
        elif suffix == ".mat":
            raw = loadmat(path, squeeze_me=True)
            table = pd.DataFrame({c: np.atleast_1d(raw[c]) for c in CANONICAL_COLUMNS if c in raw})
        elif suffix in (".h5", ".hdf5"):
            import h5py

            with h5py.File(path, "r") as handle:
                data = {}
                for c in CANONICAL_COLUMNS:
                    if c in handle:
                        values = np.asarray(handle[c])
                        if values.dtype.kind == "S":
                            values = values.astype(str)
                        data[c] = values
                table = pd.DataFrame(data)
        else:
            raise ValueError(f"Unsupported observation format: {suffix}")
        return cls(table)


def canonicalize_observation_table(table: pd.DataFrame) -> pd.DataFrame:
    d = table.copy()
    if "real_response" not in d and {"amplitude", "phase_rad"}.issubset(d.columns):
        d["real_response"] = d.amplitude * np.cos(d.phase_rad)
        d["imag_response"] = d.amplitude * np.sin(d.phase_rad)
    required = {"frequency_hz", "sensor_id", "x", "y", "real_response", "imag_response"}
    missing = sorted(required - set(d.columns))
    if missing:
        raise ValueError(f"Missing observation columns: {missing}")
    defaults = {
        "response_type": "displacement",
        "noise_std": np.nan,
        "split": "train",
        "replicate_id": "r0",
        "corr_real_imag": 0.0,
        "quality_flag": "good",
    }
    for key, value in defaults.items():
        if key not in d:
            d[key] = value
    d["sensor_id"] = d.sensor_id.astype(str)
    d["response_type"] = d.response_type.astype(str)
    d["split"] = d.split.astype(str)
    d["replicate_id"] = d.replicate_id.astype(str)
    d["quality_flag"] = d.quality_flag.astype(str)
    base_numeric = ["frequency_hz", "x", "y", "real_response", "imag_response", "noise_std", "corr_real_imag"]
    for c in base_numeric:
        d[c] = pd.to_numeric(d[c], errors="raise")
    if "sigma_real" not in d:
        d["sigma_real"] = d.noise_std / np.sqrt(2.0)
    if "sigma_imag" not in d:
        d["sigma_imag"] = d.noise_std / np.sqrt(2.0)
    numeric = [
        "frequency_hz", "x", "y", "real_response", "imag_response", "noise_std",
        "sigma_real", "sigma_imag", "corr_real_imag",
    ]
    for c in numeric:
        d[c] = pd.to_numeric(d[c], errors="raise")
    missing_noise = ~np.isfinite(d.noise_std.to_numpy(float))
    component_noise = np.sqrt(d.sigma_real.to_numpy(float) ** 2 + d.sigma_imag.to_numpy(float) ** 2)
    d.loc[missing_noise, "noise_std"] = component_noise[missing_noise]
    if "measurement_id" not in d:
        d["measurement_id"] = [
            f"{sid}@{float(f):.12g}#{rep}"
            for sid, f, rep in zip(d.sensor_id, d.frequency_hz, d.replicate_id)
        ]
    d["measurement_id"] = d.measurement_id.astype(str)
    if (d.frequency_hz <= 0).any():
        raise ValueError("All frequencies must be positive")
    finite_sigma = np.isfinite(d[["sigma_real", "sigma_imag"]]).all(axis=1)
    if ((d.loc[finite_sigma, "sigma_real"] <= 0) | (d.loc[finite_sigma, "sigma_imag"] <= 0)).any():
        raise ValueError("Finite sigma_real and sigma_imag values must be positive")
    if (np.abs(d.corr_real_imag) >= 1.0).any():
        raise ValueError("corr_real_imag must lie strictly between -1 and 1")
    if d.measurement_id.duplicated().any():
        duplicated = d.loc[d.measurement_id.duplicated(), "measurement_id"].iloc[0]
        raise ValueError(f"Duplicate measurement_id: {duplicated}")
    return d.loc[:, CANONICAL_COLUMNS].sort_values(
        ["frequency_hz", "sensor_id", "replicate_id"]
    ).reset_index(drop=True)


def convert_response_type(table: pd.DataFrame, target="displacement") -> pd.DataFrame:
    d = canonicalize_observation_table(table)
    z = d.real_response.to_numpy() + 1j * d.imag_response.to_numpy()
    omega2 = (2.0 * np.pi * d.frequency_hz.to_numpy()) ** 2
    source = d.response_type.to_numpy()
    if target == "displacement":
        z = np.where(source == "acceleration", -z / omega2, z)
    elif target == "acceleration":
        z = np.where(source == "displacement", -omega2 * z, z)
    else:
        raise ValueError("target must be displacement or acceleration")
    d["real_response"], d["imag_response"] = z.real, z.imag
    d["response_type"] = target
    return d


def synthetic_observations(
    frequencies_hz,
    full_states,
    operator: ObservationOperator,
    sensor_ids,
    splits,
    *,
    noise_fraction=0.03,
    seed=1201,
    response_type="displacement",
    noise_model="circular_gaussian",
    frequency_correlation=0.6,
    student_t_df=3.0,
    missing_fraction=0.0,
) -> ObservationSet:
    frequencies = np.asarray(frequencies_hz, float)
    states = np.asarray(full_states)
    w = states[:, :, 0]
    clean = operator.apply(w)
    if response_type == "acceleration":
        clean = -(2.0 * np.pi * frequencies[:, None]) ** 2 * clean
    sensor_scale = np.sqrt(np.mean(np.abs(clean) ** 2, axis=0))
    sigma = float(noise_fraction) * np.maximum(sensor_scale, 1e-30)
    rng = np.random.default_rng(int(seed))
    if noise_model == "circular_gaussian":
        unit = (rng.normal(size=clean.shape) + 1j * rng.normal(size=clean.shape)) / np.sqrt(2.0)
    elif noise_model == "frequency_correlated":
        rho = float(frequency_correlation)
        innovations = (rng.normal(size=clean.shape) + 1j * rng.normal(size=clean.shape)) / np.sqrt(2.0)
        unit = np.empty_like(innovations)
        unit[0] = innovations[0]
        for j in range(1, len(frequencies)):
            unit[j] = rho * unit[j - 1] + np.sqrt(max(1.0 - rho**2, 0.0)) * innovations[j]
    elif noise_model == "student_t":
        df = float(student_t_df)
        if df <= 2:
            raise ValueError("student_t_df must exceed 2 for finite-variance noise")
        scale = np.sqrt((df - 2.0) / df) / np.sqrt(2.0)
        unit = (rng.standard_t(df, size=clean.shape) + 1j * rng.standard_t(df, size=clean.shape)) * scale
    else:
        raise ValueError(f"Unsupported synthetic noise model: {noise_model}")
    noise = unit * sigma[None, :]
    measured = clean + noise
    rows = []
    for j, f in enumerate(frequencies):
        for k, sensor_id in enumerate(sensor_ids):
            rows.append(
                {
                    "frequency_hz": f,
                    "sensor_id": str(sensor_id),
                    "x": operator.sensor_xy[k, 0],
                    "y": operator.sensor_xy[k, 1],
                    "real_response": measured[j, k].real,
                    "imag_response": measured[j, k].imag,
                    "response_type": response_type,
                    "noise_std": sigma[k],
                    "split": str(splits[k]),
                    "measurement_id": f"synthetic-{int(seed)}-{sensor_id}-{j}",
                    "replicate_id": "r0",
                    "sigma_real": sigma[k] / np.sqrt(2.0),
                    "sigma_imag": sigma[k] / np.sqrt(2.0),
                    "corr_real_imag": 0.0,
                    "quality_flag": "good",
                }
            )
    table = pd.DataFrame(rows)
    missing_fraction = float(missing_fraction)
    if missing_fraction > 0:
        if not 0 <= missing_fraction < 1:
            raise ValueError("missing_fraction must lie in [0, 1)")
        keep = rng.random(len(table)) >= missing_fraction
        # Keep at least one row per sensor so coordinates/noise remain identifiable.
        for sensor_id in sensor_ids:
            indices = np.flatnonzero(table.sensor_id.to_numpy() == str(sensor_id))
            if len(indices) and not np.any(keep[indices]):
                keep[indices[0]] = True
        table = table.loc[keep].reset_index(drop=True)
    return ObservationSet(table)
