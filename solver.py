from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .analytic import navier_square, navier_square_load
from .autograd_backend import boundary as ad_boundary
from .autograd_backend import derivs as ad_derivs
from .autograd_backend import pde as ad_pde
from .boundary import residuals_torch, natural_residuals_torch, essential_matrices, Projector
from .config import output_root, rbffd_settings
from .direct import solve as direct_solve
from .geometry import boundary_topology, build as build_cloud
from .networks import BroadbandMLP, SpatialMLP, modal_scale
from .peaks import detect
from .physics import build as build_plate
from .physics import load_numpy, rbffd_pde
from .rbffd import build as build_rbffd
from .response_transform import bounded_response_from_raw
from .modal import participation as modal_participation
from .reissner_mindlin import (
    rm_pde_residuals,
    rm_natural_residuals,
    rm_essential_constraint,
    RMProjector,
)
from .rational import RationalSupport
from .utils import (
    configure_runtime,
    device_from,
    dtype_from,
    ensure,
    env_summary,
    json_save,
    seed_all,
)


def problem(cfg, model):
    """Construct geometry, plate data and the reusable RBF-FD operator bundle."""
    configure_runtime(cfg)
    cloud = build_cloud(cfg, model)
    plate = build_plate(cfg, cloud)
    r = rbffd_settings(cfg, model)
    if int(r.get("phs_power", 7)) != 7:
        raise ValueError("This implementation provides analytic PHS-RBF-FD weights for phi(r)=r^7 only.")
    bundle = build_rbffd(
        cloud.xy,
        int(r["poly_degree"]),
        int(r["stencil_size"]),
        float(r.get("regularization", 1e-12)),
        r.get("cache_dir", "outputs/operator_cache"),
        verbose=bool(r.get("verbose", False)),
        phs_power=int(r.get("phs_power", 7)),
    )
    return cloud, plate, bundle


def frequencies(cfg, step=None):
    fcfg = cfg["frequency"]
    h = float(step or fcfg["step_hz"])
    return np.arange(float(fcfg["min_hz"]), float(fcfg["max_hz"]) + 0.5 * h, h)


def run_dir(cfg, model, method, tag=None):
    return ensure(output_root(cfg) / model / (tag or method))


def _field_tag(f):
    return f"{f:010.4f}".replace(".", "p")


def _save_field(out, f, cloud, z):
    np.savez_compressed(
        ensure(out / "fields") / f"f_{_field_tag(f)}.npz",
        frequency_hz=f,
        coords=cloud.xy,
        w_real=z.real,
        w_imag=z.imag,
        amplitude=np.abs(z),
    )


def _obs(z, cloud, cfg):
    point = cfg.get("observation_points", {}).get(cloud.metadata["type"], None)
    if point is None:
        point = 0.5 * (cloud.xy.min(0) + cloud.xy.max(0))
    center = cloud.nearest(point)
    off_point = cfg.get("off_center_points", {}).get(cloud.metadata["type"], None)
    if off_point is None:
        span = cloud.xy.max(0) - cloud.xy.min(0)
        off_point = np.asarray(point, dtype=float) + np.asarray([0.13, 0.11]) * span
    off_center = cloud.nearest(off_point)
    return {
        "center_real": float(z[center].real),
        "center_imag": float(z[center].imag),
        "center_amp": float(abs(z[center])),
        "off_center_real": float(z[off_center].real),
        "off_center_imag": float(z[off_center].imag),
        "off_center_amp": float(abs(z[off_center])),
        "global_rms": float(np.sqrt(np.mean(np.abs(z) ** 2))),
    }


def _peak_col(cfg):
    return cfg["frequency"].get("observation", {}).get("type", "global_rms")


def _peaks(cfg, frf):
    if len(frf) < 3:
        return pd.DataFrame(columns=["frequency_hz", "amplitude", "prominence"])
    return detect(
        frf.frequency_hz.to_numpy(),
        frf[_peak_col(cfg)].to_numpy(),
        float(cfg["frequency"].get("peak_prominence", 0.03)),
    )


def _save_peak_sets(cfg, frf, out):
    """Save peak tables for every supported observation measure.

    ``peaks.csv`` remains the configured primary measure for compatibility;
    the suffixed tables make center/off-center/global observability explicit.
    """
    primary = _peaks(cfg, frf)
    primary.to_csv(Path(out) / "peaks.csv", index=False)
    prominence = float(cfg["frequency"].get("peak_prominence", 0.03))
    for col in ("center_amp", "off_center_amp", "global_rms"):
        if col not in frf:
            continue
        peaks = detect(
            frf.frequency_hz.to_numpy(),
            frf[col].to_numpy(),
            prominence,
        )
        peaks.to_csv(Path(out) / f"peaks_{col}.csv", index=False)
    return primary


def _peak_summary(pk):
    if pk is None or len(pk) == 0:
        return {"dominant_peak_hz": np.nan, "dominant_peak_amplitude": np.nan}
    row = pk.iloc[int(np.argmax(pk.amplitude.to_numpy()))]
    return {
        "dominant_peak_hz": float(row.frequency_hz),
        "dominant_peak_amplitude": float(row.amplitude),
    }


def _refinement_grid(cfg, coarse_frf):
    """Create local frequency samples around candidate FRF peaks.

    The refinement is intentionally a post-coarse-sweep operation.  It does not
    change the PDE formulation; it only makes the peak-search protocol explicit
    and reproducible.
    """
    rcfg = cfg["frequency"].get("local_refinement", {})
    if not bool(rcfg.get("enabled", False)) or len(coarse_frf) < 3:
        return np.empty(0, dtype=float)

    coarse_pk = _peaks(cfg, coarse_frf)
    if len(coarse_pk) == 0:
        return np.empty(0, dtype=float)

    max_peaks = int(rcfg.get("max_peaks", len(coarse_pk)))
    if len(coarse_pk) > max_peaks:
        coarse_pk = coarse_pk.nlargest(max_peaks, "amplitude").sort_values("frequency_hz")

    half = float(rcfg.get("half_width_hz", cfg["frequency"]["step_hz"]))
    h = float(rcfg.get("step_hz", max(float(cfg["frequency"]["step_hz"]) / 10.0, 1e-6)))
    fmin, fmax = float(cfg["frequency"]["min_hz"]), float(cfg["frequency"]["max_hz"])
    existing = coarse_frf.frequency_hz.to_numpy(float)
    candidates = []
    for fp in coarse_pk.frequency_hz.to_numpy(float):
        lo, hi = max(fmin, fp - half), min(fmax, fp + half)
        candidates.extend(np.arange(lo, hi + 0.5 * h, h).tolist())

    tol = max(1e-10, 1e-6 * h)
    unique = []
    for x in sorted(set(round(float(v), 10) for v in candidates)):
        if np.min(np.abs(existing - x)) > tol:
            unique.append(x)
    return np.asarray(unique, dtype=float)


def _assistant_mode(cfg, model):
    a = cfg["network"].get("assistant", {})
    v = a.get("modal_frequency_hz", 50.0)
    return float(v.get(model, list(v.values())[0])) if isinstance(v, dict) else float(v)


class SingleTrainer:
    def __init__(self, cfg, model, cloud, plate, bundle, backend="rbffd"):
        self.cfg = cfg
        self.model_name = model
        self.cloud = cloud
        self.plate = plate
        self.bundle = bundle
        self.backend = backend
        self.dev = device_from(cfg)
        self.dt = dtype_from(cfg)
        self.xy = torch.as_tensor(cloud.xy, device=self.dev, dtype=self.dt)
        self.p = torch.as_tensor(
            load_numpy(cloud.xy, {"type": "uniform", "amplitude": 1.0}, plate.pressure),
            device=self.dev,
            dtype=self.dt,
        )
        self.tops = bundle.torch(self.dev, self.dt)
        self.net = SpatialMLP(cloud, plate, cfg).to(self.dev, self.dt)
        self.assistant = None
        self.proj = None
        self.hard_bc = bool(cfg["training"].get("hard_bc", False))
        if self.hard_bc:
            C = essential_matrices(cloud, bundle, plate)
            if C is not None:
                self.proj = Projector(C.toarray()).to(self.dev, self.dt)
        self.rational = RationalSupport(cloud, plate, cfg)
        self.row_scaled = bool(tcfg_rs := cfg["training"].get("row_scaled", False))
        self.global_normalize_pde = bool(
            cfg["training"].get("global_normalize_pde", False)
        )
        self.global_normalize_eps = float(
            cfg["training"].get("global_normalize_eps", 1e-30)
        )
        self.record_grad_norm = bool(cfg["training"].get("record_grad_norm", False))
        self._rs_cache = None  # (frequency, pde_scale, nat_scales)
        self.prior_q = None
        rcfg = cfg["training"].get("residual_correction", {})
        self.zero_init_correction = bool(rcfg.get("zero_init", False))
        self._init_output = None

    def _row_scale_factors(self, f):
        """Per-row Euclidean norms of the discrete residual operator rows.

        Mirrors the row-normalized least-squares norm of the direct comparison
        solve: every PDE row is divided by the complex row norm of the interior
        equilibrium operator and every natural boundary row by the norm of its
        operator row.  The scales depend on frequency through the inertia term
        and are cached per training call.
        """
        if self._rs_cache is not None and self._rs_cache[0] == f:
            return self._rs_cache[1], self._rs_cache[2], self._rs_cache[3]
        from .boundary import natural_blocks
        from scipy import sparse

        omega = 2.0 * np.pi * f
        K = self.plate.D * self.plate.w_scale / self.plate.p_scale
        M = self.plate.m * omega**2 * self.plate.w_scale / self.plate.p_scale
        rows = np.asarray(self.cloud.interior, dtype=int)
        L = self.bundle.matrix("biharmonic", rows).astype(complex)
        I = sparse.csr_matrix(
            (np.ones(len(rows)), (np.arange(len(rows)), rows)),
            shape=(len(rows), self.cloud.n),
        ).astype(complex)
        A = K * (1.0 + 1j * self.plate.eta) * L - M * I
        pde_scale = np.asarray(
            np.sqrt((A.multiply(A.conjugate())).sum(1))
        ).ravel().real
        pde_scale = np.where(pde_scale > 1e-30, pde_scale, 1.0)

        nat_scales = []
        for _, B in natural_blocks(self.cloud, self.bundle, self.plate):
            Bf = B.astype(complex)
            s = np.asarray(
                np.sqrt((Bf.multiply(Bf.conjugate())).sum(1))
            ).ravel().real
            s = np.where(s > 1e-30, s, 1.0)
            # natural_residuals_torch emits one real residual per channel, so
            # the same row scale is used twice (real and imaginary channels).
            nat_scales.extend([s, s])
        forcing = self.p.detach().cpu().numpy()[rows] / self.plate.p_scale
        f_scaled_mean = float(
            np.mean((np.abs(forcing) / pde_scale) ** 2)
        )
        self._rs_cache = (f, pde_scale, nat_scales, f_scaled_mean)
        return pde_scale, nat_scales, f_scaled_mean

    def reset(self):
        self.net = SpatialMLP(self.cloud, self.plate, self.cfg).to(self.dev, self.dt)
        self._init_output = None

    def set_prior(self, w_physical):
        """Fix a reference-free prior displacement field (physical units).

        With a prior set, the network represents only a correction:
        q = q_prior + P_C dq_theta.  The prior itself is stored in the same
        dimensionless two-channel representation as the network output, so it
        enters the residual exactly like a network term but with no trainable
        parameters.
        """
        w = np.asarray(w_physical)
        q = np.c_[w.real / self.plate.w_scale, w.imag / self.plate.w_scale]
        self.prior_q = torch.as_tensor(q, device=self.dev, dtype=self.dt)

    def total_q(self, xy, f):
        raw = self.net(xy, f)
        if self.zero_init_correction:
            # dq_theta^(0) == 0 by construction: subtract the frozen snapshot
            # of the network output at initialization.  This avoids the
            # degenerate zero-weights fixed manifold while satisfying the
            # zero-correction initial condition exactly.
            if self._init_output is None:
                with torch.no_grad():
                    self._init_output = self.net(xy, f).detach().clone()
            raw = raw - self._init_output
        compression = self.cfg["network"].get("response_compression", {})
        if compression.get("enabled", False):
            q, _ = bounded_response_from_raw(
                raw,
                w_scale=float(compression.get("scale_factor", 1.0)),
                eps=float(compression.get("inverse_eps", 1e-6)),
            )
        else:
            q = raw
        a = self.cfg["network"].get("assistant", {})
        if self.assistant is not None and a.get("enabled", False):
            g = modal_scale(
                f,
                float(a["fixed_frequency_hz"]),
                _assistant_mode(self.cfg, self.model_name),
                self.plate.eta,
            )
            ar, ai = self.assistant[:, 0], self.assistant[:, 1]
            q = q + torch.stack(
                [g.real * ar - g.imag * ai, g.real * ai + g.imag * ar], dim=1
            )
        if self.proj is not None:
            q = self.proj.apply(q)
        if self.prior_q is not None:
            q = q + self.prior_q
        if self.rational is not None and self.rational.enabled:
            q = q + self.rational.contribution(f, self.dev, self.dt)
        return q

    def response_diagnostics(self, xy, f):
        compression = self.cfg["network"].get("response_compression", {})
        if not compression.get("enabled", False):
            return {"compressed_max_amp": np.nan, "compression_near_limit": False}
        raw = self.net(xy, f)
        q, z = bounded_response_from_raw(
            raw,
            w_scale=float(compression.get("scale_factor", 1.0)),
            eps=float(compression.get("inverse_eps", 1e-6)),
        )
        max_abs_z = float(torch.abs(z).max().detach().cpu())
        threshold = float(compression.get("warning_threshold", 0.995))
        return {"compressed_max_amp": max_abs_z, "compression_near_limit": max_abs_z > threshold}

    def loss(self, f):
        om = 2.0 * np.pi * f
        if self.backend == "rbffd":
            q = self.total_q(self.xy, f)
            qr, qi = q[:, 0], q[:, 1]
            rr, ri = rbffd_pde(
                qr, qi, om, self.p, self.tops, self.cloud.interior, self.plate
            )
            bc = (
                natural_residuals_torch(qr, qi, self.cloud, self.tops, self.plate)
                if self.hard_bc
                else residuals_torch(qr, qi, self.cloud, self.tops, self.plate)
            )
        elif self.backend == "autograd":
            xy = self.xy.detach().clone().requires_grad_(True)
            q = self.total_q(xy, f)
            qr, qi = q[:, 0], q[:, 1]
            dr, di = ad_derivs(qr, xy), ad_derivs(qi, xy)
            rr, ri = ad_pde(
                qr, qi, dr, di, om, self.p, self.cloud.interior, self.plate
            )
            bc = ad_boundary(qr, qi, dr, di, self.cloud, self.plate)
        else:
            raise ValueError(f"Unknown differentiation backend: {self.backend}")

        if self.row_scaled and self.backend == "rbffd":
            pde_scale, nat_scales, f_scaled_mean = self._row_scale_factors(float(f))
            s_pde = torch.as_tensor(pde_scale, device=rr.device, dtype=rr.dtype)
            rr = rr / s_pde
            ri = ri / s_pde
            bc = [
                x / torch.as_tensor(s, device=x.device, dtype=x.dtype)
                for x, s in zip(bc, nat_scales)
            ]
        lp = rr.square().mean() + ri.square().mean()
        if self.global_normalize_pde and self.row_scaled and self.backend == "rbffd":
            denom = f_scaled_mean + self.global_normalize_eps
            lp = lp / denom
        lb = (
            torch.stack([x.square().mean() for x in bc]).mean()
            if bc
            else torch.zeros((), device=qr.device, dtype=qr.dtype)
        )
        tcfg = self.cfg["training"]
        total = float(tcfg["lambda_pde"]) * lp + float(tcfg["lambda_bc"]) * lb
        return total, lp, lb

    def train(self, f):
        tcfg = self.cfg["training"]
        hist = []
        t0 = time.perf_counter()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        loss_scale = None
        if tcfg.get("normalize_loss", False):
            with torch.no_grad():
                l0, _, _ = self.loss(float(f))
            loss_scale = float(l0)

        opt = torch.optim.Adam(self.net.parameters(), lr=float(tcfg["adam_lr"]))
        n_adam = int(tcfg["adam_epochs"])
        log = max(int(tcfg.get("save_every", 100)), 1)
        for e in range(n_adam):
            opt.zero_grad(set_to_none=True)
            loss, lp, lb = self.loss(float(f))
            if loss_scale:
                loss = loss / loss_scale
            loss.backward()
            clip = tcfg.get("grad_clip", None)
            if clip:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(clip))
            opt.step()
            if self.record_grad_norm:
                grad_norm = float(
                    np.sqrt(
                        sum(
                            float(p.grad.detach().square().sum())
                            for p in self.net.parameters()
                            if p.grad is not None
                        )
                    )
                )
            else:
                grad_norm = np.nan
            if e % log == 0 or e == n_adam - 1:
                hist.append(
                    {
                        "stage": "adam",
                        "step": e + 1,
                        "loss": loss.item(),
                        "loss_pde": (lp / loss_scale).item() if loss_scale else lp.item(),
                        "loss_bc": (lb / loss_scale).item() if loss_scale else lb.item(),
                        "grad_norm": grad_norm,
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )

        n_lbfgs = int(tcfg.get("lbfgs_epochs", 0))
        if n_lbfgs > 0:
            lbfgs = torch.optim.LBFGS(
                self.net.parameters(),
                max_iter=n_lbfgs,
                history_size=50,
                line_search_fn="strong_wolfe",
                tolerance_grad=float(tcfg.get("lbfgs_tolerance_grad", 1e-9)),
                tolerance_change=float(tcfg.get("lbfgs_tolerance_change", 1e-11)),
            )
            calls = {"n": 0}

            def closure():
                lbfgs.zero_grad(set_to_none=True)
                loss, lp, lb = self.loss(float(f))
                if loss_scale:
                    loss = loss / loss_scale
                loss.backward()
                calls["n"] += 1
                if calls["n"] == 1 or calls["n"] % log == 0:
                    if self.record_grad_norm:
                        gnorm = float(
                            np.sqrt(
                                sum(
                                    float(p.grad.detach().square().sum())
                                    for p in self.net.parameters()
                                    if p.grad is not None
                                )
                            )
                        )
                    else:
                        gnorm = np.nan
                    hist.append(
                        {
                            "stage": "lbfgs",
                            "step": n_adam + calls["n"],
                            "loss": loss.item(),
                            "loss_pde": (lp / loss_scale).item() if loss_scale else lp.item(),
                            "loss_bc": (lb / loss_scale).item() if loss_scale else lb.item(),
                            "grad_norm": gnorm,
                            "elapsed_s": time.perf_counter() - t0,
                        }
                    )
                return loss

            lbfgs.step(closure)

        loss, lp, lb = self.loss(float(f))
        if loss_scale:
            loss = loss / loss_scale
        with torch.no_grad():
            q = self.total_q(self.xy, float(f)).cpu().numpy()
            z = self.plate.w_scale * (q[:, 0] + 1j * q[:, 1])
            response_diagnostics = self.response_diagnostics(self.xy, float(f))
            response_diagnostics["physical_max_amp"] = float(np.max(np.abs(z)))
        mem = (
            torch.cuda.max_memory_allocated(self.dev) / 1024**2
            if self.dev.type == "cuda"
            else 0.0
        )
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        return (
            z,
            pd.DataFrame(hist),
            time.perf_counter() - t0,
            loss.item(),
            lp.item(),
            lb.item(),
            mem,
            state,
            q,
            response_diagnostics,
        )


class RMTrainer(SingleTrainer):
    """Reissner--Mindlin trainer: 6-channel output (w, theta_x, theta_y), first-
    order equilibrium residuals and exact essential-BC projection."""

    def __init__(self, cfg, model, cloud, plate, bundle, backend="rbffd"):
        self.cfg = cfg
        self.model_name = model
        self.cloud = cloud
        self.plate = plate
        self.bundle = bundle
        self.backend = backend
        self.dev = device_from(cfg)
        self.dt = dtype_from(cfg)
        self.xy = torch.as_tensor(cloud.xy, device=self.dev, dtype=self.dt)
        self.p = torch.as_tensor(
            load_numpy(cloud.xy, {"type": "uniform", "amplitude": 1.0}, plate.pressure),
            device=self.dev,
            dtype=self.dt,
        )
        self.tops = bundle.torch(self.dev, self.dt)
        self.net = SpatialMLP(cloud, plate, cfg).to(self.dev, self.dt)
        self.assistant = None
        self.hard_bc = True
        self.proj = None
        C = rm_essential_constraint(cloud, plate)
        if C is not None:
            self.proj = RMProjector(C).to(self.dev, self.dt)
        self.nu = float(cfg["material"]["nu"])
        self.kappa = float(cfg.get("physics", {}).get("shear_factor", 5.0 / 6.0))

    def total_q(self, xy, f):
        q = self.net(xy, f)
        if self.proj is not None:
            q = self.proj.apply(q)
        return q

    def loss(self, f):
        om = 2.0 * np.pi * f
        q = self.total_q(self.xy, f)
        rw, rtx, rty = rm_pde_residuals(
            q, om, self.p, self.tops, self.cloud.interior, self.plate, self.nu, self.kappa
        )
        ps = self.plate.p_scale
        lp = (rw / ps).pow(2).mean() + (rtx / (ps * self.plate.L)).pow(2).mean() + (rty / (ps * self.plate.L)).pow(2).mean()
        nat = rm_natural_residuals(q, self.cloud, self.tops, self.plate, self.nu, self.kappa)
        lb = torch.stack([r.pow(2).mean() for r in nat]).mean() if nat else torch.zeros((), device=self.dev, dtype=self.dt)
        tcfg = self.cfg["training"]
        total = float(tcfg["lambda_pde"]) * lp + float(tcfg["lambda_bc"]) * lb
        return total, lp, lb


def _save_single_training(out, f, cloud, result, sample_type, cfg):
    z, hist, dt, loss, lp, lb, mem, state, _, response_diagnostics = result
    _save_field(out, float(f), cloud, z)
    hist.to_csv(out / "history" / f"f_{_field_tag(f)}.csv", index=False)
    torch.save(state, out / "checkpoints" / f"f_{_field_tag(f)}.pt")
    row = {
        "frequency_hz": float(f),
        **_obs(z, cloud, cfg),
        **modal_participation(z, cloud, 8, 5),
        "sample_type": sample_type,
        "training_time_s": dt,
        "loss_final": loss,
        "loss_pde": lp,
        "loss_bc": lb,
        "gpu_memory_mb": mem,
        **response_diagnostics,
    }
    return row, state


def run_fsnn(
    cfg,
    model,
    backend="rbffd",
    continuation=True,
    tag=None,
    seed=None,
    load_spec=None,
    step=None,
):
    seed = int(seed if seed is not None else cfg["project"]["seed"])
    seed_all(seed)
    setup_t0 = time.perf_counter()
    cloud, plate, bundle = problem(cfg, model)
    setup_time = time.perf_counter() - setup_t0
    formulation = cfg.get("physics", {}).get("formulation", "kirchhoff")
    tr = (
        RMTrainer(cfg, model, cloud, plate, bundle, backend)
        if formulation == "reissner_mindlin"
        else SingleTrainer(cfg, model, cloud, plate, bundle, backend)
    )
    out = run_dir(cfg, model, backend + "_fsnn", tag)
    ensure(out / "history")
    ensure(out / "checkpoints")

    if load_spec is not None:
        tr.p = torch.as_tensor(
            load_numpy(cloud.xy, load_spec, plate.pressure),
            device=tr.dev,
            dtype=tr.dt,
        )

    a = cfg["network"].get("assistant", {})
    assistant_time = 0.0
    if a.get("enabled", False) and backend == "rbffd":
        enabled = a["enabled"]
        a["enabled"] = False
        tr.reset()
        za, _, assistant_time, *_ = tr.train(float(a["fixed_frequency_hz"]))
        tr.assistant = torch.as_tensor(
            np.c_[za.real, za.imag] / plate.w_scale, device=tr.dev, dtype=tr.dt
        )
        a["enabled"] = enabled
        tr.reset()

    rows = []
    state_bank = {}
    prev = None
    base_freqs = frequencies(cfg, step)
    for j, f in enumerate(base_freqs):
        if continuation and prev is not None:
            tr.net.load_state_dict(prev)
        else:
            tr.reset()
        result = tr.train(float(f))
        row, state = _save_single_training(out, f, cloud, result, "coarse", cfg)
        rows.append(row)
        prev = state
        state_bank[float(f)] = state
        print(
            f"[{backend}-FSNN] {model} {f:.3f} Hz "
            f"loss={row['loss_final']:.3e} t={row['training_time_s']:.2f}s"
        )

    coarse = pd.DataFrame(rows).sort_values("frequency_hz")
    coarse.to_csv(out / "frf_coarse.csv", index=False)

    refine_freqs = _refinement_grid(cfg, coarse)
    for f in refine_freqs:
        if continuation and state_bank:
            nearest = min(state_bank, key=lambda x: abs(x - float(f)))
            tr.net.load_state_dict(state_bank[nearest])
        else:
            tr.reset()
        result = tr.train(float(f))
        row, state = _save_single_training(out, f, cloud, result, "refined", cfg)
        rows.append(row)
        state_bank[float(f)] = state
        print(
            f"[{backend}-FSNN refine] {model} {f:.3f} Hz "
            f"loss={row['loss_final']:.3e} t={row['training_time_s']:.2f}s"
        )

    frf = pd.DataFrame(rows).sort_values("frequency_hz").drop_duplicates("frequency_hz")
    frf.to_csv(out / "frf.csv", index=False)
    pk = _save_peak_sets(cfg, frf, out)
    training_time = float(frf.training_time_s.sum()) + float(assistant_time)
    summary = {
        "model": model,
        "method": tag or backend + "_fsnn",
        "operator_setup_time_s": setup_time,
        "online_sweep_time_s": training_time,
        "total_time_s": setup_time + training_time,
        "mean_loss": float(frf.loss_final.mean()),
        "peak_count": len(pk),
        "n_frequency_samples": len(frf),
        **_peak_summary(pk),
        "output": str(out),
    }
    json_save(
        {
            "config": cfg,
            "environment": env_summary(),
            "boundary_topology": boundary_topology(cloud),
            "backend": backend,
            "continuation": continuation,
            "seed": seed,
            "operator_setup_time_s": setup_time,
            "assistant_pretrain_time_s": assistant_time,
            "coarse_frequency_count": len(base_freqs),
            "refined_frequency_count": len(refine_freqs),
        },
        out / "metadata.json",
    )
    return summary


def _evaluate_reference_grid(cfg, coarse, evaluator):
    rows = list(coarse)
    coarse_df = pd.DataFrame(rows).sort_values("frequency_hz")
    refine = _refinement_grid(cfg, coarse_df)
    for f in refine:
        rows.append(evaluator(float(f), "refined"))
    return pd.DataFrame(rows).sort_values("frequency_hz").drop_duplicates("frequency_hz")


def run_direct(cfg, model, tag=None, load_spec=None, step=None):
    setup_t0 = time.perf_counter()
    cloud, plate, bundle = problem(cfg, model)
    setup_time = time.perf_counter() - setup_t0
    out = run_dir(cfg, model, "direct_rbffd", tag)
    timing_rows = []

    def eval_one(f, sample_type):
        t0 = time.perf_counter()
        z, info = direct_solve(float(f), cfg, cloud, plate, bundle, load_spec)
        dt = time.perf_counter() - t0
        _save_field(out, float(f), cloud, z)
        timing_rows.append(
            {"frequency_hz": f, "sample_type": sample_type, "solve_time_s": dt, **info}
        )
        print(f"[direct RBF-FD] {model} {f:.3f} Hz t={dt:.2f}s")
        return {"frequency_hz": f, **_obs(z, cloud, cfg), "sample_type": sample_type}

    coarse = [eval_one(float(f), "coarse") for f in frequencies(cfg, step)]
    pd.DataFrame(coarse).sort_values("frequency_hz").to_csv(out / "frf_coarse.csv", index=False)
    frf = _evaluate_reference_grid(cfg, coarse, eval_one)
    frf.to_csv(out / "frf.csv", index=False)
    pd.DataFrame(timing_rows).sort_values("frequency_hz").to_csv(out / "timings.csv", index=False)
    pk = _save_peak_sets(cfg, frf, out)
    solve_time = float(sum(x["solve_time_s"] for x in timing_rows))
    return {
        "model": model,
        "method": tag or "direct_rbffd",
        "operator_setup_time_s": setup_time,
        "online_sweep_time_s": solve_time,
        "total_time_s": setup_time + solve_time,
        "peak_count": len(pk),
        "n_frequency_samples": len(frf),
        **_peak_summary(pk),
        "output": str(out),
    }


def run_navier(cfg, model="model1", tag="navier", step=None, load_spec=None):
    # Navier is an analytical reference and must not inherit the RBF-FD setup cost.
    setup_t0 = time.perf_counter()
    cloud = build_cloud(cfg, model)
    plate = build_plate(cfg, cloud)
    setup_time = time.perf_counter() - setup_t0
    g = cloud.metadata
    out = run_dir(cfg, model, tag, tag)
    eval_time = {"value": 0.0}

    def eval_one(f, sample_type):
        t0 = time.perf_counter()
        z = navier_square_load(
            cloud.xy, float(f), plate, g["Lx"], g["Ly"], load_spec,
            int(cfg.get("reference", {}).get("navier_max_index", 19)),
        )
        eval_time["value"] += time.perf_counter() - t0
        _save_field(out, float(f), cloud, z)
        return {"frequency_hz": f, **_obs(z, cloud, cfg), "sample_type": sample_type}

    coarse = [eval_one(float(f), "coarse") for f in frequencies(cfg, step)]
    pd.DataFrame(coarse).sort_values("frequency_hz").to_csv(out / "frf_coarse.csv", index=False)
    frf = _evaluate_reference_grid(cfg, coarse, eval_one)
    frf.to_csv(out / "frf.csv", index=False)
    pk = _save_peak_sets(cfg, frf, out)
    json_save(
        {"config": cfg, "load_spec": load_spec or {"type": "uniform", "amplitude": 1.0},
         "operator_setup_time_s": setup_time, "online_sweep_time_s": eval_time["value"]},
        out / "metadata.json",
    )
    return {
        "model": model,
        "method": tag or "navier",
        "operator_setup_time_s": setup_time,
        "online_sweep_time_s": eval_time["value"],
        "total_time_s": setup_time + eval_time["value"],
        "peak_count": len(pk),
        "n_frequency_samples": len(frf),
        **_peak_summary(pk),
        "output": str(out),
    }


class FDTrainer:
    def __init__(self, cfg, model, cloud, plate, bundle, backend):
        self.cfg = cfg
        self.model_name = model
        self.cloud = cloud
        self.plate = plate
        self.bundle = bundle
        self.backend = backend
        self.dev = device_from(cfg)
        self.dt = dtype_from(cfg)
        self.xy = torch.as_tensor(cloud.xy, device=self.dev, dtype=self.dt)
        self.p = torch.as_tensor(
            load_numpy(cloud.xy, {"type": "uniform", "amplitude": 1.0}, plate.pressure),
            device=self.dev,
            dtype=self.dt,
        )
        self.tops = bundle.torch(self.dev, self.dt)
        self.net = BroadbandMLP(cloud, plate, cfg).to(self.dev, self.dt)

    def one(self, f):
        om = 2 * np.pi * f
        if self.backend == "rbffd":
            q = self.net(self.xy, f)
            qr, qi = q[:, 0], q[:, 1]
            rr, ri = rbffd_pde(
                qr, qi, om, self.p, self.tops, self.cloud.interior, self.plate
            )
            bc = residuals_torch(qr, qi, self.cloud, self.tops, self.plate)
        elif self.backend == "autograd":
            xy = self.xy.detach().clone().requires_grad_(True)
            q = self.net(xy, f)
            qr, qi = q[:, 0], q[:, 1]
            dr, di = ad_derivs(qr, xy), ad_derivs(qi, xy)
            rr, ri = ad_pde(
                qr, qi, dr, di, om, self.p, self.cloud.interior, self.plate
            )
            bc = ad_boundary(qr, qi, dr, di, self.cloud, self.plate)
        else:
            raise ValueError(f"Unknown differentiation backend: {self.backend}")
        lp = rr.square().mean() + ri.square().mean()
        lb = torch.stack([x.square().mean() for x in bc]).mean()
        tcfg = self.cfg["training"]
        return float(tcfg["lambda_pde"]) * lp + float(tcfg["lambda_bc"]) * lb

    def train(self):
        tcfg = self.cfg["training"]
        freq = frequencies(self.cfg)
        rng = np.random.default_rng(int(self.cfg["project"]["seed"]))
        opt = torch.optim.Adam(self.net.parameters(), lr=float(tcfg["adam_lr"]))
        n_epochs = int(tcfg["adam_epochs"])
        bs = min(int(tcfg.get("frequency_batch_size", 6)), len(freq))
        hist = []
        t0 = time.perf_counter()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        log = max(int(tcfg.get("save_every", 100)), 1)
        for e in range(n_epochs):
            ids = rng.choice(len(freq), bs, replace=False)
            opt.zero_grad(set_to_none=True)
            loss = torch.stack([self.one(float(freq[i])) for i in ids]).mean()
            loss.backward()
            clip = tcfg.get("grad_clip", None)
            if clip:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(clip))
            opt.step()
            if e % log == 0 or e == n_epochs - 1:
                hist.append(
                    {
                        "step": e + 1,
                        "loss": loss.item(),
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )
        mem = (
            torch.cuda.max_memory_allocated(self.dev) / 1024**2
            if self.dev.type == "cuda"
            else 0.0
        )
        return pd.DataFrame(hist), time.perf_counter() - t0, mem


def run_fdpinn(cfg, model, backend="rbffd", tag=None):
    seed_all(int(cfg["project"]["seed"]))
    setup_t0 = time.perf_counter()
    cloud, plate, bundle = problem(cfg, model)
    setup_time = time.perf_counter() - setup_t0
    tr = FDTrainer(cfg, model, cloud, plate, bundle, backend)
    out = run_dir(cfg, model, backend + "_fd_pinn", tag)
    hist, train_time, mem = tr.train()
    hist.to_csv(out / "training_history.csv", index=False)

    def eval_one(f, sample_type):
        with torch.no_grad():
            q = tr.net(tr.xy, float(f)).cpu().numpy()
        z = plate.w_scale * (q[:, 0] + 1j * q[:, 1])
        _save_field(out, float(f), cloud, z)
        return {"frequency_hz": f, **_obs(z, cloud, cfg), "sample_type": sample_type}

    coarse = [eval_one(float(f), "coarse") for f in frequencies(cfg)]
    pd.DataFrame(coarse).sort_values("frequency_hz").to_csv(out / "frf_coarse.csv", index=False)
    frf = _evaluate_reference_grid(cfg, coarse, eval_one)
    frf.to_csv(out / "frf.csv", index=False)
    pk = _save_peak_sets(cfg, frf, out)
    json_save(
        {
            "training_time_s": train_time,
            "operator_setup_time_s": setup_time,
            "gpu_memory_mb": mem,
            "backend": backend,
            "config": cfg,
        },
        out / "metadata.json",
    )
    return {
        "model": model,
        "method": tag or backend + "_fd_pinn",
        "operator_setup_time_s": setup_time,
        "online_sweep_time_s": train_time,
        "total_time_s": setup_time + train_time,
        "gpu_memory_mb": mem,
        "peak_count": len(pk),
        "n_frequency_samples": len(frf),
        **_peak_summary(pk),
        "output": str(out),
    }
