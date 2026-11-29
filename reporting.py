from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import output_root
from .utils import ensure


def _method_rows(root, cfg):
    rows = []
    for model in cfg["geometry"]:
        mr = root / model
        if not mr.exists():
            continue
        for p in sorted(mr.iterdir()):
            if not p.is_dir() or not (p / "frf.csv").exists():
                continue
            d = pd.read_csv(p / "frf.csv")
            row = {"model": model, "method": p.name, "n_frequency_samples": len(d)}
            if "training_time_s" in d:
                row["online_sweep_time_s"] = float(d.training_time_s.sum())
                row["mean_loss"] = float(d.loss_final.mean()) if "loss_final" in d else np.nan
                row["peak_gpu_memory_mb"] = float(d.gpu_memory_mb.max()) if "gpu_memory_mb" in d else np.nan
            elif (p / "timings.csv").exists():
                td = pd.read_csv(p / "timings.csv")
                row["online_sweep_time_s"] = float(td.solve_time_s.sum()) if "solve_time_s" in td else np.nan
            meta = p / "metadata.json"
            if meta.exists():
                try:
                    m = json.loads(meta.read_text())
                    row["operator_setup_time_s"] = m.get("operator_setup_time_s", np.nan)
                    row["peak_gpu_memory_mb"] = m.get("gpu_memory_mb", row.get("peak_gpu_memory_mb", np.nan))
                except Exception:
                    pass
            if (p / "peaks.csv").exists():
                pk = pd.read_csv(p / "peaks.csv")
                row["peak_count"] = len(pk)
                if len(pk):
                    r = pk.iloc[int(np.argmax(pk.amplitude.to_numpy()))]
                    row["dominant_peak_hz"] = float(r.frequency_hz)
            if (p / "metrics_vs_reference.csv").exists():
                md = pd.read_csv(p / "metrics_vs_reference.csv")
                if len(md):
                    row["mean_relative_l2"] = float(md.relative_l2.mean())
                    row["max_relative_l2"] = float(md.relative_l2.max())
                    row["mean_rrmse_max"] = float(md.rrmse_max.mean())
            setup = row.get("operator_setup_time_s", np.nan)
            online = row.get("online_sweep_time_s", np.nan)
            row["total_time_s"] = float(np.nansum([setup, online])) if np.isfinite(setup) or np.isfinite(online) else np.nan
            rows.append(row)
    return rows


def _resonance_table(root, cfg):
    rows = []
    for model in cfg["geometry"]:
        mr = root / model
        if not mr.exists():
            continue
        for p in sorted(mr.iterdir()):
            pkp = p / "peaks.csv"
            if not pkp.exists():
                continue
            pk = pd.read_csv(pkp)
            for j, r in pk.iterrows():
                rows.append(
                    {
                        "model": model,
                        "method": p.name,
                        "peak_order_in_detected_frf": j + 1,
                        "frequency_hz": r.frequency_hz,
                        "amplitude": r.amplitude,
                        "prominence": r.get("prominence", np.nan),
                    }
                )
    return rows


def tables(cfg):
    root = output_root(cfg)
    out = ensure(root / "tables")
    paths = []

    rows = _method_rows(root, cfg)
    if rows:
        p = out / "computational_cost_and_accuracy_summary.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        paths.append(p)

    resonance = _resonance_table(root, cfg)
    if resonance:
        p = out / "observable_resonance_summary.csv"
        pd.DataFrame(resonance).to_csv(p, index=False)
        paths.append(p)

    # Copy the experiment-level summaries into the table folder used for manuscript assembly.
    expected = [
        root / "ablation" / "ablation_model3.csv",
        root / "sensitivity" / "frequency_step_model3.csv",
        root / "sensitivity" / "fourier_beta_model3.csv",
        root / "repeatability" / "repeatability_model3.csv",
        root / "timing" / "timing_model1.csv",
        root / "observability" / "observability_model1.csv",
        root / "operator_verification" / "operator_convergence.csv",
    ]
    for src in expected:
        if src.exists():
            dst = out / src.name
            pd.read_csv(src).to_csv(dst, index=False)
            paths.append(dst)
    refconv = root / "reference_convergence"
    if refconv.exists():
        for src in sorted(refconv.glob("*.csv")):
            dst = out / src.name
            pd.read_csv(src).to_csv(dst, index=False)
            paths.append(dst)
    return paths
