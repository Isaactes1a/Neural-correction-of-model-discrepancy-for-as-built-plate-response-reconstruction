"""End-to-end mixed RM virtual-experiment and fusion pipeline."""
from __future__ import annotations

import copy
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
import torch

from .config import load_config, rbffd_settings
from .geometry import build as build_cloud
from .observations import ObservationOperator, ObservationSet, synthetic_observations
from .physics import build as build_plate
from .rbffd import build as build_rbffd
from .rm_analytic import RMAnalyticReference
from .rm_calibration import calibrate_rm_parameters
from .rm_forward import rom_reference_for
from .rm_fusion import RMFusionTrainer
from .rm_mixed import RMMixedDirectSystem, RMMixedOperators
from .utils import dataframe_markdown, ensure, json_save


DEFAULT_SENSOR_XY = np.array(
    [
        [0.18, 0.22], [0.37, 0.18], [0.61, 0.24], [0.82, 0.33],
        [0.22, 0.52], [0.48, 0.44], [0.73, 0.58], [0.31, 0.78],
        [0.59, 0.81], [0.84, 0.72], [0.66, 0.39], [0.41, 0.67],
    ],
    dtype=float,
)
DEFAULT_SPLITS = np.array(["train"] * 9 + ["holdout"] * 3)


def frequency_grid(settings):
    if settings.get("values_hz") is not None:
        return np.asarray(settings["values_hz"], dtype=float)
    if settings.get("bands"):
        values = []
        for band in settings["bands"]:
            values.extend(
                np.arange(
                    float(band["min_hz"]),
                    float(band["max_hz"]) + 0.5 * float(band["step_hz"]),
                    float(band["step_hz"]),
                )
            )
        return np.unique(np.round(values, 10))
    base = np.arange(
        float(settings["min_hz"]),
        float(settings["max_hz"]) + 0.5 * float(settings["step_hz"]),
        float(settings["step_hz"]),
    )
    return np.round(base, 10)


def local_mass_scale(xy, settings):
    if not settings or float(settings.get("amplitude", 0.0)) == 0:
        return np.ones(len(xy))
    x0, y0 = settings.get("center", [0.68, 0.34])
    sigma = float(settings.get("sigma", 0.12))
    r2 = (xy[:, 0] - float(x0)) ** 2 + (xy[:, 1] - float(y0)) ** 2
    return 1.0 + float(settings.get("amplitude", 0.08)) * np.exp(-r2 / (2.0 * sigma**2))


def local_thickness_scale(xy, settings):
    """Build a positive nodal thickness field from additive Gaussian patches."""
    if not settings:
        return np.ones(len(xy))
    patches = settings.get("patches", [settings])
    scale = np.ones(len(xy), dtype=float)
    for patch in patches:
        x0, y0 = patch.get("center", [0.68, 0.34])
        sigma = float(patch.get("sigma", 0.12))
        r2 = (xy[:, 0] - float(x0)) ** 2 + (xy[:, 1] - float(y0)) ** 2
        scale += float(patch.get("amplitude", -0.15)) * np.exp(-r2 / (2.0 * sigma**2))
    if np.min(scale) <= 0.0:
        raise ValueError("local_thickness produces a non-positive thickness")
    return scale


def complex_rel(a, b):
    return float(np.linalg.norm(np.ravel(a - b)) / max(np.linalg.norm(np.ravel(b)), 1e-30))


def external_truth_states(settings, frequencies, cloud):
    """Load a foreign-solver truth field into the mixed state container.

    The archive stores the observed component (transverse displacement) on the
    same nodal cloud and frequency grid as the fusion study.  Latent components
    are left at zero because an independent shell solver does not supply the
    mixed first-order fields; only displacement-based metrics are evaluated for
    such scenarios.
    """
    path = Path(settings["path"])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    data = np.load(path)
    archive_f = np.asarray(data["frequencies_hz"], float)
    archive_xy = np.asarray(data["coords"], float)
    w = np.asarray(data["w"], dtype=complex)
    frequencies = np.asarray(frequencies, float)
    if w.shape != (len(archive_f), archive_xy.shape[0]):
        raise ValueError(f"external truth w must have shape (n_freq, n_node); got {w.shape}")
    if archive_xy.shape != cloud.xy.shape or not np.allclose(archive_xy, cloud.xy, atol=1e-9):
        raise ValueError("external truth coordinates do not match the fusion node cloud")
    if len(archive_f) != len(frequencies) or not np.allclose(archive_f, frequencies, atol=1e-9):
        raise ValueError("external truth frequencies do not match the fusion frequency grid")
    states = np.zeros((len(frequencies), cloud.xy.shape[0], 8), dtype=complex)
    states[:, :, 0] = w
    return states, str(path)


def evaluate_states(frequencies, predicted, truth, holdout_operator=None):
    w, wt = predicted[:, :, 0], truth[:, :, 0]
    per_frequency = np.array([complex_rel(w[i], wt[i]) for i in range(len(frequencies))])
    rms = np.sqrt(np.mean(np.abs(w) ** 2, axis=1))
    rms_t = np.sqrt(np.mean(np.abs(wt) ** 2, axis=1))
    ip, it = int(np.argmax(rms)), int(np.argmax(rms_t))
    out = {
        "mean_full_field_complex_error": float(per_frequency.mean()),
        "max_full_field_complex_error": float(per_frequency.max()),
        "peak_frequency_hz": float(frequencies[ip]),
        "truth_peak_frequency_hz": float(frequencies[it]),
        "peak_frequency_error_hz": float(abs(frequencies[ip] - frequencies[it])),
        "peak_global_rms": float(rms[ip]),
        "truth_peak_global_rms": float(rms_t[it]),
        "peak_amplitude_relative_error": float(abs(rms[ip] - rms_t[it]) / max(rms_t[it], 1e-30)),
    }
    if holdout_operator is not None:
        out["heldout_complex_error"] = complex_rel(holdout_operator.apply(w), holdout_operator.apply(wt))
    return out, pd.DataFrame({"frequency_hz": frequencies, "full_field_complex_error": per_frequency, "global_rms": rms, "truth_global_rms": rms_t})


def _save_figures(out, cloud, frequencies, truth, nominal, prior, fused, errors):
    fig_dir = ensure(out / "figures")
    plt.figure(figsize=(6.3, 4.0))
    for state, label in [(truth, "Truth"), (nominal, "Nominal"), (prior, "Calibrated prior"), (fused, "Fused")]:
        rms = np.sqrt(np.mean(np.abs(state[:, :, 0]) ** 2, axis=1))
        plt.plot(frequencies, rms, label=label)
    plt.xlabel("Frequency (Hz)"); plt.ylabel("Global RMS displacement (m)")
    plt.grid(alpha=0.2); plt.legend(frameon=False); plt.tight_layout()
    plt.savefig(fig_dir / "frf_comparison.png", dpi=220); plt.close()

    plt.figure(figsize=(6.3, 4.0))
    for label, frame in errors.items():
        plt.plot(frame.frequency_hz, frame.full_field_complex_error, label=label)
    plt.xlabel("Frequency (Hz)"); plt.ylabel("Relative complex field error")
    plt.grid(alpha=0.2); plt.legend(frameon=False); plt.tight_layout()
    plt.savefig(fig_dir / "field_error_vs_frequency.png", dpi=220); plt.close()

    peak = int(np.argmax(np.sqrt(np.mean(np.abs(truth[:, :, 0]) ** 2, axis=1))))
    tri = mtri.Triangulation(cloud.xy[:, 0], cloud.xy[:, 1])
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), constrained_layout=True)
    for ax, state, title in zip(axes, [truth, nominal, fused], ["Truth", "Nominal", "Fused"]):
        c = ax.tricontourf(tri, np.abs(state[peak, :, 0]), levels=25)
        fig.colorbar(c, ax=ax); ax.set_title(title); ax.set_aspect("equal")
    fig.savefig(fig_dir / "peak_displacement_fields.png", dpi=220); plt.close(fig)


def _manifest(cfg, diagnostics):
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "operator_diagnostics": diagnostics,
        "config_path": cfg.get("_config_path"),
    }


def write_results_report(output_root):
    output_root = Path(output_root)
    summaries = []
    for path in output_root.glob("scenarios/*/seed_*/summary.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["scenario"] = path.parents[1].name
        data["seed"] = int(path.parent.name.split("_")[-1])
        summaries.append(data)
    lines = [
        "# RM 混合一阶 RBF-FD 物理—实验融合结果报告",
        "",
        "> 本报告由实际输出自动生成。未运行的算例不填入推测数值。",
        "",
    ]
    if not summaries:
        lines += ["当前尚无完整融合结果。", ""]
    else:
        rows = []
        for s in summaries:
            for method, metrics in s.get("methods", {}).items():
                rows.append(
                    {
                        "场景": s["scenario"], "种子": s["seed"], "方法": method,
                        "全场复误差": metrics.get("mean_full_field_complex_error"),
                        "留出传感器误差": metrics.get("heldout_complex_error"),
                        "峰值频率误差/Hz": metrics.get("peak_frequency_error_hz"),
                        "峰值幅值相对误差": metrics.get("peak_amplitude_relative_error"),
                    }
                )
        frame = pd.DataFrame(rows)
        lines += ["## 逐算例指标", "", dataframe_markdown(frame), ""]
        full = frame[frame["方法"] == "full"]
        if len(full):
            grouped = full.groupby("场景").mean(numeric_only=True).reset_index()
            lines += ["## 主方法多种子汇总", "", dataframe_markdown(grouped), ""]
    lines += [
        "## 解释边界",
        "",
        "- 传感器仅观测位移；转角、剪力和弯矩由离散物理约束恢复。",
        "- synthetic truth 仅用于事后评价，未传入参数校准或融合训练器。",
        "- smoke 配置只验证工程链路，不作为论文级结论。",
        "",
    ]
    path = output_root / "RM_FUSION_RESULTS_REPORT_CN.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class RMFusionPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = ensure(Path(cfg["project"].get("output_dir", "outputs")) / cfg["project"].get("experiment", "rm_fusion"))
        self.cloud = build_cloud(cfg, "model1")
        self.plate = build_plate(cfg, self.cloud)
        r = rbffd_settings(cfg, "model1")
        self.bundle = build_rbffd(
            self.cloud.xy,
            int(r.get("poly_degree", 4)),
            int(r.get("stencil_size", 31)),
            float(r.get("regularization", 1e-12)),
            r.get("cache_dir"),
            ops=["dx", "dy"],
            verbose=bool(r.get("verbose", False)),
        )
        self.operators = RMMixedOperators.from_bundle(self.cloud, self.bundle)
        self.system = RMMixedDirectSystem(cfg, self.cloud, self.plate, self.operators)
        self.analytic = RMAnalyticReference(
            self.plate,
            Lx=float(self.cloud.metadata.get("Lx", 1.0)),
            Ly=float(self.cloud.metadata.get("Ly", 1.0)),
            kappa=float(cfg.get("physics", {}).get("shear_factor", 5.0 / 6.0)),
            max_mode=int(cfg.get("rm_reference", {}).get("max_mode", 15)),
        )
        self.rom = rom_reference_for(
            self.system,
            cfg.get("rm_fusion", {}).get("calibration", {}),
            cache_dir=Path(cfg["project"].get("output_dir", "outputs")) / "rom_cache",
            verbose=True,
        )
        if self.rom is not None:
            print(f"[RM fusion] calibration forward model: reduced model "
                  f"(rank {self.rom.rank}, {self.rom.singular_values.size} snapshots)", flush=True)
        json_save(_manifest(cfg, self.operators.diagnostics()), self.out / "manifest.json")

    def run(self):
        settings = self.cfg["rm_fusion"]
        frequencies = frequency_grid(settings["frequency"])
        sensor_xy = np.asarray(settings.get("sensor_xy", DEFAULT_SENSOR_XY), float)
        splits = np.asarray(settings.get("sensor_splits", DEFAULT_SPLITS), str)
        sensor_ids = [f"S{i+1:02d}" for i in range(len(sensor_xy))]
        H_all = ObservationOperator.from_coordinates(self.cloud.xy, sensor_xy)
        H_hold = ObservationOperator.from_coordinates(self.cloud.xy, sensor_xy[splits == "holdout"])
        scenarios = settings.get("scenarios", {"model_form_mismatch": {}})
        all_summary = []
        for scenario_name, scenario in scenarios.items():
            print(f"[RM fusion] scenario={scenario_name}: generating truth and nominal sweeps", flush=True)
            truth_cfg = scenario.get("truth", {})
            mass = local_mass_scale(self.cloud.xy, truth_cfg.get("local_mass"))
            thickness = local_thickness_scale(self.cloud.xy, truth_cfg.get("local_thickness"))
            if truth_cfg.get("source") == "external_npz":
                truth, provenance = external_truth_states(truth_cfg, frequencies, self.cloud)
                print(f"[RM fusion] scenario={scenario_name}: external truth {provenance}", flush=True)
            else:
                truth, _ = self.system.sweep(
                    frequencies,
                    E_scale=float(truth_cfg.get("E_scale", 1.03)),
                    eta_scale=float(truth_cfg.get("eta_scale", 1.2)),
                    load_scale=float(truth_cfg.get("load_scale", 1.03)),
                    mass_scale=mass,
                    thickness_scale=thickness,
                )
            nominal, _ = self.system.sweep(frequencies)
            scenario_out = ensure(self.out / "scenarios" / scenario_name)
            np.savez_compressed(scenario_out / "truth_and_nominal.npz", frequencies_hz=frequencies, coords=self.cloud.xy, truth=truth, nominal=nominal)
            seeds = scenario.get("seeds", [int(self.cfg["project"].get("seed", 1201))])
            variants = scenario.get("variants", ["full"])
            for seed_index, seed in enumerate(seeds):
                t0 = time.perf_counter()
                print(f"[RM fusion] scenario={scenario_name} seed={seed}: observations and calibration", flush=True)
                seed_out = ensure(scenario_out / f"seed_{int(seed)}")
                obs_source = scenario.get("observations", {}) or {}
                if obs_source.get("source") == "file":
                    # Parametric-bootstrap replicate: the observation table is generated
                    # outside the pipeline from a supplied mean state set and a fixed
                    # per-sensor noise scale, so the whole estimator is refitted on it.
                    obs_path = Path(obs_source["path"])
                    if not obs_path.is_absolute():
                        obs_path = Path(__file__).resolve().parents[1] / obs_path
                    observations = ObservationSet.from_file(obs_path)
                    print(f"[RM fusion] scenario={scenario_name} seed={seed}: "
                          f"observations from {obs_path}", flush=True)
                else:
                    observations = synthetic_observations(
                        frequencies, truth, H_all, sensor_ids, splits,
                        noise_fraction=float(scenario.get("noise_fraction", 0.03)), seed=int(seed),
                    )
                observations.to_file(seed_out / "observations.csv")
                calibration = calibrate_rm_parameters(
                    self.system,
                    observations,
                    settings.get("calibration", {}),
                    analytic_reference=self.analytic,
                    rom_reference=self.rom,
                )
                json_save(calibration.as_dict(), seed_out / "calibration.json")
                scales = {"E_scale": calibration.E_scale, "eta_scale": calibration.eta_scale, "load_scale": calibration.load_scale}
                # Optional spatially varying prior: a nodal thickness field produced elsewhere
                # (here by the low-dimensional plate-mode inversion).  When enabled the three
                # global scales are taken from the spatial-prior block instead of the
                # three-scale calibration, and the field is carried into both the prior sweep
                # and the trainer's physics loss.  Disabled by default -> previous behaviour.
                sp = settings.get("spatial_prior", {}) or {}
                hs_prior = None
                if sp.get("enabled", False):
                    hs_prior = np.load(str(sp["field_file"]))
                    if hs_prior.shape != (self.cloud.n,):
                        raise ValueError(
                            f"spatial_prior field must have shape ({self.cloud.n},), got {hs_prior.shape}")
                    scales = {"E_scale": float(sp["E_scale"]), "eta_scale": float(sp["eta_scale"]),
                              "load_scale": float(sp["load_scale"])}
                    print(f"[RM fusion] scenario={scenario_name} seed={seed}: spatial prior "
                          f"'{sp.get('label', '')}' hs in [{hs_prior.min():.4f}, {hs_prior.max():.4f}], "
                          f"scales {scales}", flush=True)
                    prior, _ = self.system.sweep(frequencies, thickness_scale=hs_prior, **scales)
                else:
                    prior, _ = self.system.sweep(frequencies, **scales)
                methods = {}
                nominal_metrics, nominal_curve = evaluate_states(frequencies, nominal, truth, H_hold)
                prior_metrics, prior_curve = evaluate_states(frequencies, prior, truth, H_hold)
                methods["nominal"] = nominal_metrics
                methods["calibration_only"] = prior_metrics
                curves = {"Nominal": nominal_curve, "Calibrated prior": prior_curve}
                first_seed_variants = variants if seed_index == 0 else ["full"]
                full_state = prior
                for variant in first_seed_variants:
                    print(f"[RM fusion] scenario={scenario_name} seed={seed} variant={variant}: training", flush=True)
                    c = copy.deepcopy(self.cfg)
                    c["project"]["seed"] = int(seed)
                    use_prior, use_scales = prior, scales
                    flags = {}
                    if variant == "no_calibration":
                        use_prior, use_scales = nominal, {"E_scale": 1.0, "eta_scale": 1.0, "load_scale": 1.0}
                    elif variant == "no_physics":
                        flags["no_physics"] = True
                    elif variant == "no_correction_regularization":
                        flags["no_correction_regularization"] = True
                    elif variant == "data_only":
                        flags.update({"no_physics": True, "no_correction_regularization": True})
                    trainer = RMFusionTrainer(c, self.system, frequencies, use_prior, observations,
                                              seed=int(seed), thickness_scale=hs_prior)
                    result = trainer.train(use_scales, flags)
                    variant_dir = ensure(seed_out / variant)
                    result.history.to_csv(variant_dir / "history.csv", index=False)
                    torch.save(result.network_state, variant_dir / "network.pt")
                    np.savez_compressed(variant_dir / "states.npz", frequencies_hz=frequencies, coords=self.cloud.xy, states=result.fused_states)
                    metrics, curve = evaluate_states(frequencies, result.fused_states, truth, H_hold)
                    metrics.update({"training_time_s": result.training_time_s, "gpu_memory_mb": result.peak_gpu_memory_mb})
                    methods[variant] = metrics
                    curves[variant] = curve
                    if variant == "full":
                        full_state = result.fused_states
                for name, curve in curves.items():
                    curve.to_csv(seed_out / f"metrics_{name.lower().replace(' ', '_')}.csv", index=False)
                summary = {
                    "scenario": scenario_name,
                    "seed": int(seed),
                    "calibration": calibration.as_dict(),
                    "methods": methods,
                    "elapsed_s": time.perf_counter() - t0,
                }
                json_save(summary, seed_out / "summary.json")
                _save_figures(seed_out, self.cloud, frequencies, truth, nominal, prior, full_state, curves)
                print(f"[RM fusion] scenario={scenario_name} seed={seed}: completed in {time.perf_counter()-t0:.1f}s", flush=True)
                all_summary.append(summary)
        write_results_report(self.out)
        return all_summary


def run_from_config(path):
    return RMFusionPipeline(load_config(path)).run()
