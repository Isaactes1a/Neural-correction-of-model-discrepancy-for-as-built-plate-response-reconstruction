from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .config import output_root
from .evaluation import compare
from .solver import run_direct, run_fdpinn, run_fsnn, run_navier
from .utils import ensure


def _reference_dir(cfg, model):
    root = output_root(cfg) / model
    return root / ("navier" if model == "model1" else "direct_rbffd")


def _ensure_reference(cfg, model):
    ref = _reference_dir(cfg, model)
    if (ref / "frf.csv").exists() and (ref / "fields").exists():
        return ref
    if model == "model1":
        run_navier(cfg, model)
    else:
        run_direct(cfg, model)
    return ref


def _attach_accuracy(summary, ref_dir):
    out = Path(summary["output"])
    if not (out / "fields").exists() or not Path(ref_dir).exists():
        return summary
    d = compare(out, ref_dir)
    if len(d):
        summary["mean_relative_l2"] = float(d.relative_l2.mean())
        summary["max_relative_l2"] = float(d.relative_l2.max())
        summary["mean_rrmse_max"] = float(d.rrmse_max.mean())
    else:
        summary["mean_relative_l2"] = np.nan
        summary["max_relative_l2"] = np.nan
        summary["mean_rrmse_max"] = np.nan
    ref_pk = Path(ref_dir) / "peaks.csv"
    if ref_pk.exists() and np.isfinite(summary.get("dominant_peak_hz", np.nan)):
        r = pd.read_csv(ref_pk)
        if len(r):
            ref_peak = float(r.iloc[int(np.argmax(r.amplitude.to_numpy()))].frequency_hz)
            summary["dominant_peak_error_hz"] = abs(float(summary["dominant_peak_hz"]) - ref_peak)
    return summary


def ablation(cfg, model="model3"):
    out = ensure(output_root(cfg) / "ablation")
    ref = _ensure_reference(cfg, model)
    rows = []
    variants = [
        ("no_cont_no_ffe", False, False, "rbffd", False),
        ("cont_no_ffe", True, False, "rbffd", False),
        ("cont_ffe", True, True, "rbffd", False),
        ("ad_cont_ffe", True, True, "autograd", False),
    ]
    if cfg["network"]["assistant"].get("run_in_ablation", False):
        variants.append(("cont_ffe_assistant", True, True, "rbffd", True))

    for name, cont, ffe, backend, assistant in variants:
        c = copy.deepcopy(cfg)
        c["network"]["fourier"]["enabled"] = ffe
        c["network"]["assistant"]["enabled"] = assistant
        s = run_fsnn(c, model, backend, cont, name)
        s["variant"] = name
        s["continuation"] = cont
        s["fourier_enabled"] = ffe
        s["backend"] = backend
        s["assistant_enabled"] = assistant
        rows.append(_attach_accuracy(s, ref))
        pd.DataFrame(rows).to_csv(out / f"ablation_{model}.csv", index=False)
    return pd.DataFrame(rows)


def sensitivity(cfg, model="model3"):
    out = ensure(output_root(cfg) / "sensitivity")
    ref = _ensure_reference(cfg, model)
    step_rows, beta_rows = [], []

    for h in cfg["sensitivity"]["frequency_steps_hz"]:
        c = copy.deepcopy(cfg)
        # The local-refinement settings remain unchanged; only the global grid changes.
        s = run_fsnn(c, model, "rbffd", True, f"step_{h:g}Hz", step=float(h))
        s["step_hz"] = h
        step_rows.append(_attach_accuracy(s, ref))

    for beta in cfg["sensitivity"]["fourier_beta"]:
        c = copy.deepcopy(cfg)
        c["network"]["fourier"]["beta"] = float(beta)
        s = run_fsnn(c, model, "rbffd", True, f"beta_{beta:g}")
        s["fourier_beta"] = beta
        beta_rows.append(_attach_accuracy(s, ref))

    a = pd.DataFrame(step_rows)
    b = pd.DataFrame(beta_rows)
    a.to_csv(out / f"frequency_step_{model}.csv", index=False)
    b.to_csv(out / f"fourier_beta_{model}.csv", index=False)
    return a, b


def repeatability(cfg, model="model3"):
    out = ensure(output_root(cfg) / "repeatability")
    ref = _ensure_reference(cfg, model)
    rows = []
    base = int(cfg["project"]["seed"])
    for i in range(int(cfg["repeatability"]["seed_count"])):
        seed = base + i
        s = run_fsnn(copy.deepcopy(cfg), model, "rbffd", True, f"seed_{seed}", seed=seed)
        s["seed"] = seed
        rows.append(_attach_accuracy(s, ref))
    d = pd.DataFrame(rows)
    d.to_csv(out / f"repeatability_{model}.csv", index=False)
    return d


def observability(cfg, model="model1"):
    """Uniform versus asymmetric excitation, with an optional direct reference.

    The purpose is not to claim exhaustive eigenspectrum recovery.  It demonstrates
    that resonance visibility changes with the prescribed excitation/observation pair.
    """
    out = ensure(output_root(cfg) / "observability")
    rows = []
    cases = [
        ("uniform", {"type": "uniform", "amplitude": 1.0}),
        ("asymmetric", cfg["observability"]["asymmetric_load"]),
    ]
    include_ref = bool(cfg.get("observability", {}).get("include_reference", True))
    for name, spec in cases:
        s = run_fsnn(copy.deepcopy(cfg), model, "rbffd", True, f"observability_{name}", load_spec=spec)
        s["load_case"] = name
        s["solver"] = "RBF-FD-FSNN"
        rows.append(s)
        if include_ref:
            if model == "model1":
                r = run_navier(copy.deepcopy(cfg), model, f"observability_ref_{name}", load_spec=spec)
            else:
                r = run_direct(copy.deepcopy(cfg), model, f"observability_ref_{name}", load_spec=spec)
            r["load_case"] = name
            r["solver"] = "Navier analytical" if model == "model1" else "Direct RBF-FD"
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(out / f"observability_{model}.csv", index=False)
    return d


def timing(cfg, model="model1"):
    out = ensure(output_root(cfg) / "timing")
    rows = []
    if model == "model1":
        rows.append(run_navier(cfg, model, tag="timing_navier"))
    rows.append(run_direct(cfg, model, "timing_direct"))
    rows.append(run_fdpinn(cfg, model, "rbffd", "timing_fd_rbffd"))
    rows.append(run_fsnn(cfg, model, "rbffd", True, "timing_fsnn_rbffd"))
    if cfg["timing"].get("include_autograd", True):
        rows.append(run_fsnn(cfg, model, "autograd", True, "timing_fsnn_ad"))
    d = pd.DataFrame(rows)
    d.to_csv(out / f"timing_{model}.csv", index=False)
    return d
