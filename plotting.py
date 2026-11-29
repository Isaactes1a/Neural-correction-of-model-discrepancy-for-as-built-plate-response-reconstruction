from __future__ import annotations

from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import font_manager
import numpy as np
import pandas as pd

from .config import output_root
from .geometry import build as build_cloud
from .utils import ensure


LABELS = {
    "navier": "Navier analytical",
    "direct_rbffd": "Direct RBF-FD",
    "rbffd_fd_pinn": "FD-PINN (RBF-FD derivatives)",
    "autograd_fd_pinn": "FD-PINN (AD)",
    "rbffd_fsnn": "RBF-FD-FSNN",
    "autograd_fsnn": "AD-FSNN",
    "cont_ffe": "RBF-FD-FSNN",
    "ad_cont_ffe": "AD-FSNN",
    "observability_uniform": "FSNN, uniform load",
    "observability_asymmetric": "FSNN, asymmetric load",
    "observability_ref_uniform": "Reference, uniform load",
    "observability_ref_asymmetric": "Reference, asymmetric load",
    "timing_navier": "Navier analytical",
    "timing_direct": "Direct RBF-FD",
    "timing_fd_rbffd": "FD-PINN (RBF-FD derivatives)",
    "timing_fsnn_rbffd": "RBF-FD-FSNN",
    "timing_fsnn_ad": "AD-FSNN",
}

PRIMARY_METHODS = [
    "navier",
    "direct_rbffd",
    "rbffd_fd_pinn",
    "autograd_fd_pinn",
    "rbffd_fsnn",
    "autograd_fsnn",
]


def style(cfg):
    p = cfg["plot"]
    requested = p.get("font_family", "Times New Roman")
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = requested if requested in names else "DejaVu Serif"
    size = float(p.get("font_size", 10))
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": size,
            "axes.labelsize": size,
            "axes.titlesize": size,
            "legend.fontsize": size,
            "xtick.labelsize": size,
            "ytick.labelsize": size,
            "savefig.dpi": p.get("dpi", 400),
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fig(cfg, h=4.0):
    style(cfg)
    return plt.subplots(figsize=(float(cfg["plot"].get("width_in", 6.3)), h))


def save(cfg, figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    for ext in cfg["plot"].get("formats", ["png"]):
        figure.savefig(path.with_suffix("." + ext), bbox_inches="tight")
    plt.close(figure)


def _label(name):
    return LABELS.get(name, name.replace("_", " "))


def methods(model_root, primary_only=False):
    root = Path(model_root)
    if not root.exists():
        return {}
    candidates = {
        p.name: p for p in root.iterdir() if p.is_dir() and (p / "frf.csv").exists()
    }
    if primary_only:
        candidates = {k: candidates[k] for k in PRIMARY_METHODS if k in candidates}
    return candidates


def geometry(cfg, model):
    cloud = build_cloud(cfg, model)
    out = ensure(output_root(cfg) / "figures" / "geometry")
    figure, ax = fig(cfg, 4.4)
    ax.scatter(cloud.xy[cloud.interior, 0], cloud.xy[cloud.interior, 1], s=7, marker=".", label="Interior")
    markers = ["o", "s", "^", "v", "D"]
    for j, (edge, rows) in enumerate(cloud.boundary.items()):
        ax.scatter(cloud.xy[rows, 0], cloud.xy[rows, 1], s=14, marker=markers[j % len(markers)], label=f"{edge}: {cloud.bc[edge]}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    q = out / f"{model}_nodes_bc"
    save(cfg, figure, q)
    return [q]


def frf(cfg, model, primary_only=True):
    root = output_root(cfg) / model
    meth = methods(root, primary_only=primary_only)
    out = ensure(output_root(cfg) / "figures" / model)
    paths = []
    for col, ylabel in [
        ("global_rms", "Global RMS displacement (m)"),
        ("center_amp", "Center displacement amplitude (m)"),
        ("off_center_amp", "Off-center displacement amplitude (m)"),
    ]:
        figure, ax = fig(cfg)
        used = 0
        for name, p in meth.items():
            d = pd.read_csv(p / "frf.csv")
            if col in d:
                ax.plot(d.frequency_hz, d[col], label=_label(name))
                used += 1
        if used == 0:
            plt.close(figure)
            continue
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        q = out / f"frf_{col}"
        save(cfg, figure, q)
        paths.append(q)

    # Complex-response phase at the center and off-center observation points.
    for prefix, label in [("center", "Center"), ("off_center", "Off-center")]:
        figure, ax = fig(cfg)
        used = 0
        for name, p in meth.items():
            d = pd.read_csv(p / "frf.csv")
            real_col, imag_col = f"{prefix}_real", f"{prefix}_imag"
            if real_col in d and imag_col in d:
                phase = np.unwrap(np.angle(d[real_col].to_numpy() + 1j * d[imag_col].to_numpy()))
                ax.plot(d.frequency_hz, phase, label=_label(name))
                used += 1
        if used:
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel(f"{label} unwrapped phase (rad)")
            ax.grid(alpha=0.2)
            ax.legend(frameon=False)
            q = out / f"frf_{prefix}_phase"
            save(cfg, figure, q)
            paths.append(q)
        else:
            plt.close(figure)
    return paths


def _closest(folder, target):
    best, err = None, np.inf
    for p in (Path(folder) / "fields").glob("f_*.npz"):
        with np.load(p) as d:
            e = abs(float(d["frequency_hz"]) - target)
        if e < err:
            best, err = p, e
    return best


def field(cfg, model, method, target):
    root = output_root(cfg) / model / method
    p = _closest(root, target)
    if p is None:
        return []
    d = np.load(p)
    xy = d["coords"]
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    out = ensure(output_root(cfg) / "figures" / model)
    paths = []
    for key, label in [
        ("amplitude", r"$|w|$ (m)"),
        ("w_real", r"$\mathrm{Re}(w)$ (m)"),
        ("w_imag", r"$\mathrm{Im}(w)$ (m)"),
    ]:
        figure, ax = fig(cfg, 4.4)
        c = ax.tricontourf(tri, d[key], levels=30)
        figure.colorbar(c, ax=ax, label=label)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        freq = float(d["frequency_hz"])
        q = out / f"{method}_{key}_{freq:.2f}Hz"
        save(cfg, figure, q)
        paths.append(q)
    return paths


def field_error(cfg, model, pred, ref, target):
    a = _closest(output_root(cfg) / model / pred, target)
    b = _closest(output_root(cfg) / model / ref, target)
    if not a or not b:
        return []
    A = np.load(a)
    B = np.load(b)
    if A["coords"].shape != B["coords"].shape or not np.allclose(A["coords"], B["coords"]):
        return []
    xy = A["coords"]
    za = A["w_real"] + 1j * A["w_imag"]
    zb = B["w_real"] + 1j * B["w_imag"]
    err = np.abs(za - zb)
    tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
    figure, ax = fig(cfg, 4.4)
    c = ax.tricontourf(tri, err, levels=30)
    figure.colorbar(c, ax=ax, label="Absolute complex-field error (m)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    q = ensure(output_root(cfg) / "figures" / model) / f"field_error_{pred}_vs_{ref}_{target:.2f}Hz"
    save(cfg, figure, q)
    return [q]


def operator(cfg):
    p = output_root(cfg) / "operator_verification" / "operator_convergence.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    out = ensure(output_root(cfg) / "figures" / "operator")
    paths = []
    for metric, ylabel in [
        ("error_dx", r"Relative $L_2$ error of $D_x$"),
        ("error_dxx", r"Relative $L_2$ error of $D_{xx}$"),
        ("error_dxxx", r"Relative $L_2$ error of $D_{xxx}$"),
        ("error_biharmonic", r"Relative $L_2$ error of $\nabla^4$"),
    ]:
        figure, ax = fig(cfg)
        for (deg, ns), g in d.groupby(["poly_degree", "stencil_size"]):
            g = g.sort_values("nodes")
            ax.loglog(g.nodes, g[metric], marker="o", label=f"p={deg}, n_s={ns}")
        ax.set_xlabel("Number of nodes")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        q = out / metric
        save(cfg, figure, q)
        paths.append(q)
    return paths


def reference_convergence(cfg):
    root = output_root(cfg) / "reference_convergence"
    if not root.exists():
        return []
    out = ensure(output_root(cfg) / "figures" / "reference_convergence")
    paths = []
    for model in cfg["geometry"]:
        p = root / f"direct_rbffd_{model}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        metric = "center_rel_error_vs_navier" if model == "model1" else "center_rel_change_vs_finest"
        if metric not in d:
            continue
        figure, ax = fig(cfg)
        for f, g in d.groupby("frequency_hz"):
            g = g.sort_values("n_nodes")
            ax.loglog(g.n_nodes, g[metric], marker="o", label=f"{f:g} Hz")
        ax.set_xlabel("Number of nodes")
        ax.set_ylabel("Relative center-response error" if model == "model1" else "Relative center-response change vs finest")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        q = out / f"direct_rbffd_{model}"
        save(cfg, figure, q)
        paths.append(q)
    return paths


def metrics_vs_frequency(cfg, model, method="rbffd_fsnn"):
    p = output_root(cfg) / model / method / "metrics_vs_reference.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p).sort_values("frequency_hz")
    out = ensure(output_root(cfg) / "figures" / model)
    paths = []
    for metric, ylabel in [
        ("relative_l2", r"Relative $L_2$ field error"),
        ("rrmse_max", "RRMSE normalized by reference maximum"),
    ]:
        if metric not in d:
            continue
        figure, ax = fig(cfg)
        ax.plot(d.frequency_hz, d[metric], marker="o", markersize=2.5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        q = out / f"{method}_{metric}_vs_frequency"
        save(cfg, figure, q)
        paths.append(q)
    return paths


def _history_frequency(path):
    m = re.search(r"f_(\d+)p(\d+)\.csv$", Path(path).name)
    if not m:
        return np.nan
    return float(f"{int(m.group(1))}.{m.group(2)}")


def _closest_history(folder, target):
    candidates = []
    for p in (Path(folder) / "history").glob("f_*.csv"):
        f = _history_frequency(p)
        if np.isfinite(f):
            candidates.append((abs(f - target), f, p))
    best = min(candidates) if candidates else None
    return (best[1], best[2]) if best else (None, None)


def training_backend_comparison(cfg, model="model3", target=100.0):
    root = output_root(cfg) / model
    candidates = []
    # Prefer ablation folders because they differ only by the spatial differentiator.
    for name in ["cont_ffe", "ad_cont_ffe"]:
        if (root / name / "history").exists():
            candidates.append((name, root / name))
    # Timing folders provide a fallback if ablation was not run.
    if len(candidates) < 2:
        candidates = []
        for name in ["timing_fsnn_rbffd", "timing_fsnn_ad"]:
            if (root / name / "history").exists():
                candidates.append((name, root / name))
    if len(candidates) < 2:
        return []

    selected = []
    for name, folder in candidates:
        f, p = _closest_history(folder, target)
        if p is not None:
            selected.append((name, f, pd.read_csv(p)))
    if len(selected) < 2:
        return []

    out = ensure(output_root(cfg) / "figures" / "training")
    paths = []
    figure, ax = fig(cfg)
    for name, f, d in selected:
        ax.semilogy(d.step, d.loss, label=f"{_label(name)} ({f:.1f} Hz)")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    q = out / f"ad_vs_rbffd_loss_step_{model}"
    save(cfg, figure, q)
    paths.append(q)

    figure, ax = fig(cfg)
    for name, f, d in selected:
        ax.semilogy(d.elapsed_s, d.loss, label=f"{_label(name)} ({f:.1f} Hz)")
    ax.set_xlabel("Wall-clock time (s)")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    q = out / f"ad_vs_rbffd_loss_time_{model}"
    save(cfg, figure, q)
    paths.append(q)
    return paths


def observability(cfg, model="model1"):
    root = output_root(cfg) / model
    names = [
        "observability_uniform",
        "observability_asymmetric",
        "observability_ref_uniform",
        "observability_ref_asymmetric",
    ]
    available = [(n, root / n) for n in names if (root / n / "frf.csv").exists()]
    if len(available) < 2:
        return []
    out = ensure(output_root(cfg) / "figures" / "observability")
    paths = []
    for col, ylabel in [
        ("global_rms", "Global RMS displacement (m)"),
        ("center_amp", "Center displacement amplitude (m)"),
        ("off_center_amp", "Off-center displacement amplitude (m)"),
    ]:
        figure, ax = fig(cfg)
        for name, folder in available:
            d = pd.read_csv(folder / "frf.csv")
            ax.plot(d.frequency_hz, d[col], label=_label(name))
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        q = out / f"observable_resonances_{model}_{col}"
        save(cfg, figure, q)
        paths.append(q)
    return paths


def _bar(cfg, d, label_col, metric, ylabel, path):
    if metric not in d.columns or len(d) == 0:
        return []
    vals = pd.to_numeric(d[metric], errors="coerce")
    if not np.isfinite(vals).any():
        return []
    figure, ax = fig(cfg)
    x = np.arange(len(d))
    ax.bar(x, vals)
    ax.set_xticks(x, d[label_col].astype(str), rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    save(cfg, figure, path)
    return [Path(path)]


def ablation(cfg, model="model3"):
    p = output_root(cfg) / "ablation" / f"ablation_{model}.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    out = ensure(output_root(cfg) / "figures" / "ablation")
    paths = []
    paths += _bar(cfg, d, "variant", "mean_relative_l2", r"Mean relative $L_2$ field error", out / "ablation_field_error")
    paths += _bar(cfg, d, "variant", "total_time_s", "Total sweep time (s)", out / "ablation_total_time")
    paths += _bar(cfg, d, "variant", "mean_loss", "Mean final loss", out / "ablation_mean_loss")
    paths += _bar(cfg, d, "variant", "dominant_peak_error_hz", "Dominant resonance error (Hz)", out / "ablation_peak_error")
    return paths


def _line_summary(cfg, d, xcol, metric, xlabel, ylabel, path):
    if xcol not in d or metric not in d:
        return []
    x = pd.to_numeric(d[xcol], errors="coerce").to_numpy()
    y = pd.to_numeric(d[metric], errors="coerce").to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return []
    order = np.argsort(x[ok])
    figure, ax = fig(cfg)
    ax.plot(x[ok][order], y[ok][order], marker="o")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    save(cfg, figure, path)
    return [Path(path)]


def sensitivity(cfg, model="model3"):
    root = output_root(cfg) / "sensitivity"
    out = ensure(output_root(cfg) / "figures" / "sensitivity")
    paths = []
    p = root / f"frequency_step_{model}.csv"
    if p.exists():
        d = pd.read_csv(p)
        paths += _line_summary(cfg, d, "step_hz", "mean_relative_l2", "Global frequency step (Hz)", r"Mean relative $L_2$ field error", out / "frequency_step_field_error")
        paths += _line_summary(cfg, d, "step_hz", "dominant_peak_error_hz", "Global frequency step (Hz)", "Dominant resonance error (Hz)", out / "frequency_step_peak_error")
        paths += _line_summary(cfg, d, "step_hz", "total_time_s", "Global frequency step (Hz)", "Total sweep time (s)", out / "frequency_step_time")
    p = root / f"fourier_beta_{model}.csv"
    if p.exists():
        d = pd.read_csv(p)
        paths += _line_summary(cfg, d, "fourier_beta", "mean_relative_l2", r"Fourier scale $\beta$", r"Mean relative $L_2$ field error", out / "fourier_beta_field_error")
        paths += _line_summary(cfg, d, "fourier_beta", "mean_loss", r"Fourier scale $\beta$", "Mean final loss", out / "fourier_beta_loss")
        paths += _line_summary(cfg, d, "fourier_beta", "total_time_s", r"Fourier scale $\beta$", "Total sweep time (s)", out / "fourier_beta_time")
    return paths


def repeatability(cfg, model="model3"):
    p = output_root(cfg) / "repeatability" / f"repeatability_{model}.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    out = ensure(output_root(cfg) / "figures" / "repeatability")
    paths = []
    paths += _line_summary(cfg, d, "seed", "mean_relative_l2", "Random seed", r"Mean relative $L_2$ field error", out / "seed_field_error")
    paths += _line_summary(cfg, d, "seed", "dominant_peak_hz", "Random seed", "Dominant resonance frequency (Hz)", out / "seed_peak_frequency")
    paths += _line_summary(cfg, d, "seed", "total_time_s", "Random seed", "Total sweep time (s)", out / "seed_time")
    return paths


def timing(cfg, model="model1"):
    p = output_root(cfg) / "timing" / f"timing_{model}.csv"
    if not p.exists():
        return []
    d = pd.read_csv(p)
    if "method" in d:
        d = d.copy()
        d["display"] = d.method.map(_label)
    else:
        d["display"] = np.arange(len(d)).astype(str)
    out = ensure(output_root(cfg) / "figures" / "timing")
    paths = []
    paths += _bar(cfg, d, "display", "total_time_s", "Total wall-clock cost (s)", out / f"total_time_{model}")
    paths += _bar(cfg, d, "display", "operator_setup_time_s", "Geometry/operator setup cost (s)", out / f"operator_setup_time_{model}")
    if "gpu_memory_mb" in d:
        paths += _bar(cfg, d, "display", "gpu_memory_mb", "Peak GPU memory (MB)", out / f"gpu_memory_{model}")
    return paths


def dynamic(cfg, folder):
    if folder is None:
        return []
    folder = Path(folder)
    out = ensure(output_root(cfg) / "figures" / "dynamic")
    paths = []
    for n in ["multitone_response", "random_response"]:
        p = folder / f"{n}.csv"
        if p.exists():
            d = pd.read_csv(p)
            figure, ax = fig(cfg)
            ax.plot(d.time_s, d.response)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Displacement (m)")
            ax.grid(alpha=0.2)
            q = out / n
            save(cfg, figure, q)
            paths.append(q)
    p = folder / "random_spectrum.csv"
    if p.exists():
        d = pd.read_csv(p)
        figure, ax = fig(cfg)
        ax.semilogy(d.frequency_hz, d.response_spectrum_amp)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Response spectrum amplitude")
        ax.grid(alpha=0.2)
        q = out / "random_spectrum"
        save(cfg, figure, q)
        paths.append(q)
    return paths


def all_figures(cfg, field_hz=100.0):
    paths = []
    paths += operator(cfg)
    paths += reference_convergence(cfg)
    for model in cfg["geometry"]:
        paths += geometry(cfg, model)
    for model in cfg["geometry"]:
        paths += frf(cfg, model, primary_only=True)
        paths += metrics_vs_frequency(cfg, model)

    for model in cfg["geometry"]:
        root = output_root(cfg) / model
        meth = methods(root)
        if "rbffd_fsnn" in meth:
            paths += field(cfg, model, "rbffd_fsnn", field_hz)
        ref = "navier" if "navier" in meth else ("direct_rbffd" if "direct_rbffd" in meth else None)
        if ref and "rbffd_fsnn" in meth:
            paths += field_error(cfg, model, "rbffd_fsnn", ref, field_hz)

    paths += training_backend_comparison(cfg, "model3", field_hz)
    paths += observability(cfg, "model1")
    paths += ablation(cfg, "model3")
    paths += sensitivity(cfg, "model3")
    paths += repeatability(cfg, "model3")
    paths += timing(cfg, "model1")

    dyn = output_root(cfg) / "model1" / "rbffd_fsnn" / "dynamic_reconstruction"
    paths += dynamic(cfg, dyn)
    return paths
