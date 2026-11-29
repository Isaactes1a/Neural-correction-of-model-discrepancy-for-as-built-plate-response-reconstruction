"""End-to-end sensor-driven Bayesian mixed-RM full-field regression."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from scipy.stats import norm

from .config import load_config, rbffd_settings
from .geometry import build as build_cloud
from .observations import ObservationOperator, synthetic_observations
from .physics import build as build_plate
from .rbffd import build as build_rbffd
from .rm_analytic import RMAnalyticReference
from .rm_bayesian_calibration import BayesianRMCalibrator
from .rm_bayesian_head import BayesianResidualHead, combine_field_posteriors
from .rm_forward import rom_reference_for
from .rm_fusion import RMFusionTrainer
from .rm_mixed import RMMixedDirectSystem, RMMixedOperators, W
from .rm_pipeline import (
    DEFAULT_SENSOR_XY,
    DEFAULT_SPLITS,
    evaluate_states,
    frequency_grid,
    local_mass_scale,
    local_thickness_scale,
)
from .utils import dataframe_markdown, ensure, json_save


def gaussian_crps(observation, mean, std):
    std = np.maximum(np.asarray(std, float), 1e-30)
    z = (np.asarray(observation, float) - np.asarray(mean, float)) / std
    return std * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi) - 1.0 / np.sqrt(np.pi))


def parameter_jacobian(reference, xy, frequencies, map_parameters, relative_step=1e-3):
    """Derivative of all eight complex states with respect to log parameters."""
    rows = []
    for name in ("E_scale", "eta_scale", "load_scale"):
        plus, minus = dict(map_parameters), dict(map_parameters)
        plus[name] *= np.exp(relative_step)
        minus[name] *= np.exp(-relative_step)
        qp = reference.sweep(xy, frequencies, **plus)
        qm = reference.sweep(xy, frequencies, **minus)
        rows.append((qp - qm) / (2.0 * relative_step))
    return np.asarray(rows)


def interval_metrics(posterior, truth, std_tol=1e-12):
    """Interval coverage on nodes where the posterior has genuine uncertainty.

    Hard simply-supported essential constraints project some state components
    (e.g. ``w`` on the boundary) to exactly zero.  Their posterior is a
    numerical point mass (std ~ 1e-23) and the streamed amplitude quantiles are
    tiny positive numbers, so the strict inclusion test of ``truth == 0.0``
    fails spuriously.  Coverage is therefore reported on "active" nodes whose
    posterior std exceeds ``std_tol``; deterministic-node counts and the raw
    all-node coverage are kept for transparency.
    """
    truth_amp = np.abs(np.asarray(truth))
    inside = (truth_amp >= posterior.amplitude_q025) & (truth_amp <= posterior.amplitude_q975)
    width = posterior.amplitude_q975 - posterior.amplitude_q025
    active = np.asarray(posterior.std_real) > std_tol

    w_active = active[:, :, 0]
    latent_active = active[:, :, 1:]
    latent_inside = inside[:, :, 1:]
    w_inside = inside[:, :, 0]
    return {
        "w_full_field_amplitude_coverage_95": float(
            np.mean(w_inside[w_active]) if w_active.any() else float("nan")
        ),
        "w_all_node_amplitude_coverage_95": float(np.mean(inside[:, :, 0])),
        "w_deterministic_nodes_skipped": int(np.sum(~w_active)),
        "w_active_nodes": int(np.sum(w_active)),
        "w_mean_amplitude_interval_width": float(np.mean(width[:, :, 0])),
        "latent_fields_amplitude_coverage_95": float(
            np.mean(latent_inside[latent_active]) if latent_active.any() else float("nan")
        ),
        "latent_all_node_amplitude_coverage_95": float(np.mean(inside[:, :, 1:])),
        "latent_deterministic_nodes_skipped": int(np.sum(~latent_active)),
    }


def predictive_sensor_metrics(
    head,
    observations,
    truth,
    truth_operator,
    splits,
    parameter_derivative=None,
    parameter_covariance=None,
):
    heads = list(head) if isinstance(head, (list, tuple)) else [head]
    base_head = heads[0]
    hold_xy = truth_operator.sensor_xy[np.asarray(splits) == "holdout"]
    components = [item.predict_observations(hold_xy) for item in heads]
    component_mean = np.asarray([item[0] for item in components])
    predicted = component_mean.mean(axis=0)
    sr = np.sqrt(np.mean(np.asarray([item[1] ** 2 for item in components]) + (component_mean.real - predicted.real) ** 2, axis=0))
    si = np.sqrt(np.mean(np.asarray([item[2] ** 2 for item in components]) + (component_mean.imag - predicted.imag) ** 2, axis=0))
    if parameter_derivative is not None and parameter_covariance is not None:
        H = ObservationOperator.from_coordinates(truth_operator.node_xy, hold_xy)
        projected = np.asarray([H.apply(parameter_derivative[k, :, :, W]) for k in range(3)])
        covariance = np.asarray(parameter_covariance)[:3, :3]
        sr = np.sqrt(sr**2 + np.maximum(
            np.einsum("kfs,kl,lfs->fs", projected.real, covariance, projected.real), 0.0
        ))
        si = np.sqrt(si**2 + np.maximum(
            np.einsum("kfs,kl,lfs->fs", projected.imag, covariance, projected.imag), 0.0
        ))
    actual = truth_operator.apply(truth[:, :, 0])[:, np.asarray(splits) == "holdout"]
    table = observations.table[observations.table.split == "holdout"].copy()
    coverage = np.mean(
        (actual.real >= predicted.real - 1.96 * sr)
        & (actual.real <= predicted.real + 1.96 * sr)
        & (actual.imag >= predicted.imag - 1.96 * si)
        & (actual.imag <= predicted.imag + 1.96 * si)
    )
    noisy_rows, predicted_rows, sr_rows, si_rows, noise_rows = [], [], [], [], []
    for row in table.itertuples(index=False):
        fi = int(np.flatnonzero(np.isclose(base_head.freq, float(row.frequency_hz)))[0])
        si_index = int(np.argmin(np.linalg.norm(hold_xy - np.array([row.x, row.y]), axis=1)))
        noisy_rows.append(complex(row.real_response, row.imag_response))
        predicted_rows.append(predicted[fi, si_index])
        sr_rows.append(sr[fi, si_index]); si_rows.append(si[fi, si_index])
        noise_rows.append(float(row.noise_std))
    noisy = np.asarray(noisy_rows); predicted_available = np.asarray(predicted_rows)
    total_sr = np.sqrt(np.asarray(sr_rows) ** 2 + 0.5 * np.asarray(noise_rows) ** 2)
    total_si = np.sqrt(np.asarray(si_rows) ** 2 + 0.5 * np.asarray(noise_rows) ** 2)
    nll = np.mean(
        0.5 * ((noisy.real - predicted_available.real) / total_sr) ** 2 + np.log(total_sr)
        + 0.5 * ((noisy.imag - predicted_available.imag) / total_si) ** 2 + np.log(total_si)
    )
    crps = np.mean(
        gaussian_crps(noisy.real, predicted_available.real, total_sr)
        + gaussian_crps(noisy.imag, predicted_available.imag, total_si)
    )
    return {
        "heldout_componentwise_joint_coverage_95": float(coverage),
        "heldout_predictive_nll": float(nll),
        "heldout_predictive_crps": float(crps),
    }


def state_predictive_metrics(mean_state, observations, truth_operator, splits, frequencies, parameter_derivative=None, covariance=None):
    """Held-out scores for parameter-only or deterministic baselines."""
    hold_xy = truth_operator.sensor_xy[np.asarray(splits) == "holdout"]
    H = ObservationOperator.from_coordinates(truth_operator.node_xy, hold_xy)
    predicted = H.apply(np.asarray(mean_state)[:, :, 0])
    var_real = np.zeros(predicted.shape); var_imag = np.zeros(predicted.shape)
    if parameter_derivative is not None and covariance is not None:
        projected = np.asarray([H.apply(parameter_derivative[k, :, :, 0]) for k in range(3)])
        cov = np.asarray(covariance)[:3, :3]
        var_real = np.einsum("kfs,kl,lfs->fs", projected.real, cov, projected.real)
        var_imag = np.einsum("kfs,kl,lfs->fs", projected.imag, cov, projected.imag)
    table = observations.table[observations.table.split == "holdout"]
    noisy, means, sr, si = [], [], [], []
    for row in table.itertuples(index=False):
        fi = int(np.flatnonzero(np.isclose(frequencies, float(row.frequency_hz)))[0])
        sensor_index = int(np.argmin(np.linalg.norm(hold_xy - np.array([row.x, row.y]), axis=1)))
        sigma = float(row.noise_std)
        noisy.append(complex(row.real_response, row.imag_response)); means.append(predicted[fi, sensor_index])
        sr.append(np.sqrt(max(var_real[fi, sensor_index], 0.0) + 0.5 * sigma**2))
        si.append(np.sqrt(max(var_imag[fi, sensor_index], 0.0) + 0.5 * sigma**2))
    noisy, means, sr, si = map(np.asarray, (noisy, means, sr, si))
    nll = np.mean(
        0.5 * ((noisy.real - means.real) / sr) ** 2 + np.log(sr)
        + 0.5 * ((noisy.imag - means.imag) / si) ** 2 + np.log(si)
    )
    crps = np.mean(gaussian_crps(noisy.real, means.real, sr) + gaussian_crps(noisy.imag, means.imag, si))
    return {"heldout_predictive_nll": float(nll), "heldout_predictive_crps": float(crps)}


def _save_uncertainty_figures(out, cloud, posterior, nominal):
    figdir = ensure(Path(out) / "figures")
    rms = np.sqrt(np.mean(np.abs(posterior.mean_state[:, :, 0]) ** 2, axis=1))
    nominal_rms = np.sqrt(np.mean(np.abs(nominal[:, :, 0]) ** 2, axis=1))
    width = np.mean(posterior.amplitude_q975[:, :, 0] - posterior.amplitude_q025[:, :, 0], axis=1)
    fig, ax1 = plt.subplots(figsize=(6.3, 4.0))
    ax1.plot(posterior.frequencies_hz, nominal_rms, label="Nominal RM")
    ax1.plot(posterior.frequencies_hz, rms, label="Bayesian mean")
    ax1.set_xlabel("Frequency (Hz)"); ax1.set_ylabel("Global RMS displacement (m)")
    ax2 = ax1.twinx(); ax2.plot(posterior.frequencies_hz, width, "--", color="tab:red", label="Mean 95% width")
    ax2.set_ylabel("Mean pointwise interval width (m)")
    ax1.grid(alpha=0.2); fig.tight_layout(); fig.savefig(figdir / "bayesian_frf_uncertainty.png", dpi=220); plt.close(fig)

    peak = int(np.argmax(rms))
    mean_amp = np.abs(posterior.mean_state[peak, :, 0])
    total_std = np.sqrt(posterior.std_real[peak, :, 0] ** 2 + posterior.std_imag[peak, :, 0] ** 2)
    threshold = float(np.quantile(np.abs(nominal[peak, :, 0]), 0.95))
    exceedance = 1.0 - norm.cdf((threshold - mean_amp) / np.maximum(total_std, 1e-30))
    import matplotlib.tri as mtri

    tri = mtri.Triangulation(cloud.xy[:, 0], cloud.xy[:, 1])
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), constrained_layout=True)
    values = [mean_amp, posterior.amplitude_q975[peak, :, 0] - posterior.amplitude_q025[peak, :, 0], exceedance]
    titles = ["Posterior mean |w|", "95% interval width", "Exceedance probability"]
    for ax, value, title in zip(axes, values, titles):
        contour = ax.tricontourf(tri, value, levels=24); fig.colorbar(contour, ax=ax); ax.set_title(title); ax.set_aspect("equal")
    fig.savefig(figdir / "bayesian_peak_field.png", dpi=220); plt.close(fig)


def write_bayesian_report(root):
    root = Path(root)
    rows = []
    for path in root.glob("scenarios/*/seed_*/summary.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for method, metrics in data["methods"].items():
            rows.append(
                {
                    "场景": data["scenario"], "种子": data["seed"], "方法": method,
                    "全场w误差": metrics.get("mean_full_field_complex_error"),
                    "held-out误差": metrics.get("heldout_complex_error"),
                    "峰频误差Hz": metrics.get("peak_frequency_error_hz"),
                    "95%覆盖率": metrics.get("w_full_field_amplitude_coverage_95"),
                    "预测NLL": metrics.get("heldout_predictive_nll"),
                }
            )
    lines = [
        "# RM–RBF-FD 传感器驱动贝叶斯全场回归结果", "",
        "> 本报告只汇总实际完成的算例。当前没有真实实验 FRF，结果属于虚拟实验。", "",
    ]
    if rows:
        result_table = pd.DataFrame(rows)
        lines += ["## 逐算例结果", "", dataframe_markdown(result_table), ""]
        coverage = pd.to_numeric(result_table["95%覆盖率"], errors="coerce").dropna()
        if len(coverage):
            failures = int(np.sum((coverage < 0.85) | (coverage > 0.99)))
            lines += [
                "## 概率校准判定", "",
                f"- 已产生覆盖率的算例数：{len(coverage)}；未达到 85%–99% 目标的算例数：{failures}。",
                "- 未达标结果保留为负结果；本程序不使用 held-out 或完整 truth 自动调整后验精度。", "",
            ]
    lines += [
        "## 方法口径", "",
        "- 参数层采用 MAP/Laplace，并在诊断失败时显式切换 MCMC。",
        "- 全场层是条件/经验贝叶斯 last-layer posterior，不是全网络严格贝叶斯推断。",
        "- 位移 w 是主验收场；转角、剪力和弯矩是由 RM 物理传播得到的隐变量。",
        "- held-out sensors 与完整 synthetic truth 未进入训练或后验超参数选择。", "",
    ]
    path = root / "RM_BAYESIAN_RESULTS_CN.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class RMBayesianFusionPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.settings = cfg["rm_bayesian"]
        self.out = ensure(Path(cfg["project"].get("output_dir", "outputs")) / cfg["project"].get("experiment", "rm_bayesian"))
        self.cloud = build_cloud(cfg, "model1")
        self.plate = build_plate(cfg, self.cloud)
        r = rbffd_settings(cfg, "model1")
        bundle = build_rbffd(
            self.cloud.xy, int(r.get("poly_degree", 4)), int(r.get("stencil_size", 31)),
            float(r.get("regularization", 1e-12)), r.get("cache_dir"), ops=["dx", "dy"], verbose=bool(r.get("verbose", False)),
        )
        self.system = RMMixedDirectSystem(cfg, self.cloud, self.plate, RMMixedOperators.from_bundle(self.cloud, bundle))
        self.reference = RMAnalyticReference(self.plate, max_mode=int(cfg.get("rm_reference", {}).get("max_mode", 15)))
        self.rom = rom_reference_for(
            self.system,
            self.settings.get("parameter", {}),
            cache_dir=Path(cfg["project"].get("output_dir", "outputs")) / "rom_cache",
            verbose=True,
        )
        if self.rom is not None:
            print(f"[RM Bayes] calibration forward model: reduced model "
                  f"(rank {self.rom.rank}, {self.rom.singular_values.size} snapshots)", flush=True)

    @property
    def forward_model(self):
        """Forward model that evaluation and sensitivity steps must follow."""
        return self.rom if self.rom is not None else self.reference

    def _fit_variant(
        self, out, frequencies, prior, observations, parameter_posterior, physical,
        parameter_derivative, seed, *, flags=None, head_overrides=None, ensemble_size=1,
    ):
        out = ensure(out)
        heads, component_posteriors, map_results = [], [], []
        for ensemble_index in range(int(ensemble_size)):
            model_seed = int(seed) + 10000 * ensemble_index
            train_cfg = copy.deepcopy(self.cfg); train_cfg["project"]["seed"] = model_seed
            trainer = RMFusionTrainer(train_cfg, self.system, frequencies, prior, observations, seed=model_seed)
            map_result = trainer.train(physical, flags or {})
            model_out = out if int(ensemble_size) == 1 else ensure(out / f"feature_model_{ensemble_index + 1:02d}")
            map_result.history.to_csv(model_out / "map_history.csv", index=False)
            torch.save(map_result.network_state, model_out / "map_network.pt")
            head_settings = copy.deepcopy(self.settings.get("head", {})); head_settings.update(head_overrides or {})
            head = BayesianResidualHead.fit(
                self.system, frequencies, prior, observations, trainer, parameter_posterior,
                head_settings, seed=model_seed,
            )
            head.save_sufficient_statistics(model_out / "head_sufficient_statistics.npz")
            component = head.predict(parameter_derivative, parameter_posterior.covariance_transformed)
            heads.append(head); component_posteriors.append(component); map_results.append(map_result)
        posterior = combine_field_posteriors(
            component_posteriors,
            sample_count=int(self.settings.get("head", {}).get("posterior_field_samples", 512)),
            seed=int(seed),
        )
        deterministic_state = np.mean(np.asarray([result.fused_states for result in map_results]), axis=0)
        return posterior, heads, map_results, deterministic_state

    def run(self):
        frequencies = frequency_grid(self.settings["frequency"])
        base_sensor_xy = np.asarray(self.settings.get("sensor_xy", DEFAULT_SENSOR_XY), float)
        base_splits = np.asarray(self.settings.get("sensor_splits", DEFAULT_SPLITS), str)
        summaries = []
        for scenario_name, scenario in self.settings.get("scenarios", {}).items():
            sensor_count = int(scenario.get("sensor_layout_count", len(base_sensor_xy)))
            if not 2 <= sensor_count <= len(base_sensor_xy):
                raise ValueError(f"sensor_layout_count must be in [2, {len(base_sensor_xy)}]")
            if sensor_count == len(base_sensor_xy):
                sensor_xy, splits = base_sensor_xy, base_splits
            else:
                selected = np.unique(np.round(np.linspace(0, len(base_sensor_xy) - 1, sensor_count)).astype(int))
                sensor_xy = base_sensor_xy[selected]
                holdout_count = max(1, int(round(0.25 * sensor_count)))
                splits = np.array(["train"] * (sensor_count - holdout_count) + ["holdout"] * holdout_count)
            sensor_ids = [f"S{i+1:02d}" for i in range(len(sensor_xy))]
            Hall = ObservationOperator.from_coordinates(self.cloud.xy, sensor_xy)
            Hhold = ObservationOperator.from_coordinates(self.cloud.xy, sensor_xy[splits == "holdout"])
            truth_cfg = scenario.get("truth", {})
            mass = local_mass_scale(self.cloud.xy, truth_cfg.get("local_mass"))
            thickness = local_thickness_scale(self.cloud.xy, truth_cfg.get("local_thickness"))
            print(f"[RM Bayes] scenario={scenario_name}: truth and nominal sweeps", flush=True)
            truth, _ = self.system.sweep(
                frequencies, E_scale=float(truth_cfg.get("E_scale", 1.0)),
                eta_scale=float(truth_cfg.get("eta_scale", 1.0)), load_scale=float(truth_cfg.get("load_scale", 1.0)),
                mass_scale=mass, thickness_scale=thickness,
            )
            nominal, _ = self.system.sweep(frequencies)
            scenario_out = ensure(self.out / "scenarios" / scenario_name)
            for seed in scenario.get("seeds", [1201]):
                start = time.perf_counter()
                print(f"[RM Bayes] scenario={scenario_name} seed={seed}: observations and parameter posterior", flush=True)
                out = ensure(scenario_out / f"seed_{int(seed)}")
                observations = synthetic_observations(
                    frequencies, truth, Hall, sensor_ids, splits,
                    noise_fraction=float(scenario.get("noise_fraction", 0.03)), seed=int(seed),
                    noise_model=scenario.get("noise_model", "circular_gaussian"),
                    frequency_correlation=float(scenario.get("frequency_correlation", 0.6)),
                    student_t_df=float(scenario.get("student_t_df", 3.0)),
                    missing_fraction=float(scenario.get("missing_fraction", 0.0)),
                )
                observations.to_file(out / "observations.csv")
                calibrator = BayesianRMCalibrator(
                    self.system, self.settings.get("parameter", {}), self.reference,
                    seed=int(seed), rom_reference=self.rom,
                )
                try:
                    parameter_posterior = calibrator.fit(observations)
                except RuntimeError as exc:
                    failure = {
                        "scenario": scenario_name,
                        "seed": int(seed),
                        "status": "posterior_invalid",
                        "error": str(exc),
                        "methods": {},
                        "elapsed_s": time.perf_counter() - start,
                    }
                    json_save(failure, out / "summary.json")
                    summaries.append(failure)
                    print(f"[RM Bayes] scenario={scenario_name} seed={seed}: posterior invalid: {exc}", flush=True)
                    continue
                json_save(parameter_posterior.as_dict(), out / "parameter_posterior.json")
                columns = list(parameter_posterior.parameter_names) + [f"noise_{s}" for s in parameter_posterior.sensor_ids]
                pd.DataFrame(np.exp(parameter_posterior.samples_transformed), columns=columns).to_csv(out / "parameter_samples.csv", index=False)
                physical = parameter_posterior.map_parameters
                prior, _ = self.system.sweep(frequencies, **physical)

                print(f"[RM Bayes] scenario={scenario_name} seed={seed}: MAP trunk and Bayesian head", flush=True)
                jac = parameter_jacobian(
                    self.forward_model, self.cloud.xy, frequencies, physical,
                    relative_step=float(self.settings.get("parameter_jacobian_step", 1e-3)),
                )
                ensemble_size = int(self.settings.get("feature_ensemble_size", 1))
                posterior, heads, map_results, deterministic_state = self._fit_variant(
                    out, frequencies, prior, observations, parameter_posterior, physical, jac, seed,
                    ensemble_size=ensemble_size,
                )
                posterior.save_npz(out / "posterior_fields.npz")
                if bool(self.settings.get("save_h5", True)):
                    try:
                        posterior.save_h5(out / "posterior_fields.h5")
                    except ModuleNotFoundError as exc:
                        if exc.name != "h5py":
                            raise
                        (out / "H5_UNAVAILABLE.txt").write_text(
                            "h5py is not installed; posterior_fields.npz contains the complete posterior output.\n",
                            encoding="utf-8",
                        )

                methods = {}
                methods["nominal"], _ = evaluate_states(frequencies, nominal, truth, Hhold)
                methods["bayesian_parameter_only"], _ = evaluate_states(frequencies, prior, truth, Hhold)
                methods["deterministic_map"], _ = evaluate_states(frequencies, deterministic_state, truth, Hhold)
                methods["bayesian_parameter_only"].update(
                    state_predictive_metrics(
                        prior, observations, Hall, splits, frequencies, jac,
                        parameter_posterior.covariance_transformed,
                    )
                )
                methods["deterministic_map"].update(
                    state_predictive_metrics(deterministic_state, observations, Hall, splits, frequencies)
                )
                methods["bayesian_full"], _ = evaluate_states(frequencies, posterior.mean_state, truth, Hhold)
                methods["bayesian_full"].update(interval_metrics(posterior, truth))
                methods["bayesian_full"].update(
                    predictive_sensor_metrics(
                        heads, observations, truth, Hall, splits, jac,
                        parameter_posterior.covariance_transformed,
                    )
                )
                methods["bayesian_full"].update({"map_training_time_s": float(sum(result.training_time_s for result in map_results))})

                configured_variants = list(scenario.get("variants", ["bayesian_full"]))
                first_seed = int(scenario.get("seeds", [seed])[0])
                if int(seed) == first_seed and "bayesian_field_only" in configured_variants:
                    fixed_parameter = copy.deepcopy(parameter_posterior)
                    fixed_parameter.map_transformed[:3] = 0.0
                    fixed_parameter.mean_transformed[:3] = 0.0
                    fixed_parameter.samples_transformed[:, :3] = 0.0
                    fixed_parameter.covariance_transformed[:3, :] = 0.0
                    fixed_parameter.covariance_transformed[:, :3] = 0.0
                    fixed_parameter.covariance_transformed[:3, :3] = np.eye(3) * 1e-12
                    zero_physical = {"E_scale": 1.0, "eta_scale": 1.0, "load_scale": 1.0}
                    zero_jac = parameter_jacobian(self.forward_model, self.cloud.xy, frequencies, zero_physical)
                    field_posterior, _, _, _ = self._fit_variant(
                        out / "ablations" / "bayesian_field_only", frequencies, nominal, observations,
                        fixed_parameter, zero_physical, zero_jac, seed, ensemble_size=1,
                    )
                    field_posterior.save_npz(out / "ablations" / "bayesian_field_only" / "posterior_fields.npz")
                    methods["bayesian_field_only"], _ = evaluate_states(frequencies, field_posterior.mean_state, truth, Hhold)
                    methods["bayesian_field_only"].update(interval_metrics(field_posterior, truth))

                if int(seed) == first_seed and "fixed_noise" in configured_variants:
                    fixed_settings = copy.deepcopy(self.settings.get("parameter", {})); fixed_settings["infer_noise"] = False
                    fixed_calibrator = BayesianRMCalibrator(
                        self.system, fixed_settings, self.reference, seed=int(seed), rom_reference=self.rom,
                    )
                    fixed_posterior = fixed_calibrator.fit(observations)
                    fixed_physical = fixed_posterior.map_parameters
                    fixed_prior, _ = self.system.sweep(frequencies, **fixed_physical)
                    fixed_jac = parameter_jacobian(self.reference, self.cloud.xy, frequencies, fixed_physical)
                    fixed_field, _, _, _ = self._fit_variant(
                        out / "ablations" / "fixed_noise", frequencies, fixed_prior, observations,
                        fixed_posterior, fixed_physical, fixed_jac, seed, ensemble_size=1,
                    )
                    fixed_field.save_npz(out / "ablations" / "fixed_noise" / "posterior_fields.npz")
                    methods["fixed_noise"], _ = evaluate_states(frequencies, fixed_field.mean_state, truth, Hhold)
                    methods["fixed_noise"].update(interval_metrics(fixed_field, truth))

                if int(seed) == first_seed and "data_only" in configured_variants:
                    data_field, _, _, _ = self._fit_variant(
                        out / "ablations" / "data_only", frequencies, prior, observations,
                        parameter_posterior, physical, jac, seed,
                        flags={"no_physics": True, "no_correction_regularization": True},
                        head_overrides={"no_physics": True}, ensemble_size=1,
                    )
                    data_field.save_npz(out / "ablations" / "data_only" / "posterior_fields.npz")
                    methods["data_only"], _ = evaluate_states(frequencies, data_field.mean_state, truth, Hhold)
                    methods["data_only"].update(interval_metrics(data_field, truth))
                _save_uncertainty_figures(out, self.cloud, posterior, nominal)
                summary = {
                    "scenario": scenario_name,
                    "seed": int(seed),
                    "methods": methods,
                    "parameter_posterior": parameter_posterior.as_dict(),
                    "field_posterior_diagnostics": posterior.diagnostics,
                    "elapsed_s": time.perf_counter() - start,
                }
                json_save(summary, out / "summary.json")
                summaries.append(summary)
                print(f"[RM Bayes] scenario={scenario_name} seed={seed}: completed in {summary['elapsed_s']:.1f}s", flush=True)
        write_bayesian_report(self.out)
        return summaries


def run_from_config(path):
    return RMBayesianFusionPipeline(load_config(path)).run()
