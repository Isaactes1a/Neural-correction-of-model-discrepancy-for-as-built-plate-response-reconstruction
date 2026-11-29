from __future__ import annotations

import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .analytic import navier_square
from .config import output_root
from .direct import solve as direct_solve
from .geometry import build as build_cloud
from .physics import build as build_plate
from .rbffd import build as build_rbffd
from .utils import ensure


def _center_value(z, cloud, cfg):
    point = cfg.get("observation_points", {}).get(cloud.metadata["type"], None)
    if point is None:
        point = 0.5 * (cloud.xy.min(0) + cloud.xy.max(0))
    return z[cloud.nearest(point)]


def _build_problem(cfg, model):
    cloud = build_cloud(cfg, model)
    plate = build_plate(cfg, cloud)
    r = cfg["rbffd"]
    bundle = build_rbffd(
        cloud.xy,
        int(r["poly_degree"]),
        int(r["stencil_size"]),
        float(r.get("regularization", 1e-12)),
        r.get("cache_dir", "outputs/operator_cache"),
        ops=None,
        verbose=False,
    )
    return cloud, plate, bundle


def run(cfg, model):
    rcfg = cfg.get("reference", {}).get("direct_convergence", {}).get(model, {})
    if not rcfg:
        raise ValueError(f"No reference.direct_convergence configuration for {model}")
    freqs = [float(x) for x in rcfg.get("frequencies_hz", [100.0, 200.0])]
    rows = []

    if cfg["geometry"][model]["type"] == "square":
        levels = [(int(n), None) for n in rcfg["n_side"]]
    else:
        nc = list(map(int, rcfg["n_cart"]))
        nb = list(map(int, rcfg["n_boundary"]))
        if len(nc) != len(nb):
            raise ValueError("n_cart and n_boundary convergence lists must have equal length")
        levels = list(zip(nc, nb))

    for level, nb in levels:
        c = copy.deepcopy(cfg)
        if c["geometry"][model]["type"] == "square":
            c["geometry"][model]["n_side"] = level
            resolution = f"n_side={level}"
        else:
            c["geometry"][model]["n_cart"] = level
            c["geometry"][model]["n_boundary"] = nb
            resolution = f"n_cart={level}, n_boundary={nb}"
        t0 = time.perf_counter()
        cloud, plate, bundle = _build_problem(c, model)
        setup = time.perf_counter() - t0
        for f in freqs:
            t1 = time.perf_counter()
            z, info = direct_solve(f, c, cloud, plate, bundle)
            solve_time = time.perf_counter() - t1
            zc = _center_value(z, cloud, c)
            row = {
                "model": model,
                "resolution": resolution,
                "resolution_index": level,
                "n_nodes": cloud.n,
                "frequency_hz": f,
                "center_real": zc.real,
                "center_imag": zc.imag,
                "center_amp": abs(zc),
                "global_rms": float(np.sqrt(np.mean(np.abs(z) ** 2))),
                "operator_setup_time_s": setup,
                "solve_time_s": solve_time,
                **{f"linear_{k}": v for k, v in info.items()},
            }
            if model == "model1":
                g = cloud.metadata
                za = navier_square(
                    cloud.xy,
                    f,
                    plate,
                    g["Lx"],
                    g["Ly"],
                    plate.pressure,
                    int(c.get("reference", {}).get("navier_max_index", 21)),
                )
                zca = _center_value(za, cloud, c)
                row["center_rel_error_vs_navier"] = abs(zc - zca) / max(abs(zca), 1e-30)
            rows.append(row)
            print(f"[reference convergence] {model} {resolution} {f:g} Hz")

    d = pd.DataFrame(rows)
    # For models without a closed-form reference, compare the center complex response
    # with the finest tested discretization at each frequency.
    if model != "model1":
        d["center_rel_change_vs_finest"] = np.nan
        for f, g in d.groupby("frequency_hz"):
            finest = g.sort_values("n_nodes").iloc[-1]
            zref = finest.center_real + 1j * finest.center_imag
            idx = g.index
            z = g.center_real.to_numpy() + 1j * g.center_imag.to_numpy()
            d.loc[idx, "center_rel_change_vs_finest"] = np.abs(z - zref) / max(abs(zref), 1e-30)

    out = ensure(output_root(cfg) / "reference_convergence")
    p = out / f"direct_rbffd_{model}.csv"
    d.to_csv(p, index=False)
    return d
