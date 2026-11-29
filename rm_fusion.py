"""Shared space-frequency residual fusion for mixed first-order RM states."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .observations import ObservationOperator, ObservationSet, convert_response_type
from .rm_mixed import W, TX, TY, QX, QY, MXX, MYY, MXY
from .utils import device_from, dtype_from, seed_all


def _fusion_settings(cfg):
    """Return active RM fusion settings, with the historical key as fallback."""
    return cfg.get("rm_fusion", cfg.get("fusion", {}))


class RMResidualNetwork(nn.Module):
    """Nodal residual network with an exactly zero initial correction."""

    def __init__(self, input_dim=19, hidden=(100, 100, 100), activation="tanh"):
        super().__init__()
        act = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}[activation]
        layers = []
        d = int(input_dim)
        for width in hidden:
            layers.extend([nn.Linear(d, int(width)), act()])
            d = int(width)
        self.feature_dim = d
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, 16)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def features(self, inputs):
        return self.trunk(inputs)

    def forward(self, inputs):
        return self.head(self.features(inputs))


@dataclass
class FusionResult:
    fused_states: np.ndarray
    history: pd.DataFrame
    training_time_s: float
    peak_gpu_memory_mb: float
    network_state: dict


class RMFusionTrainer:
    """Train corrections from a physical prior and training-sensor FRFs only."""

    def __init__(self, cfg, system, frequencies_hz, prior_states, observations: ObservationSet,
                 seed=1201, thickness_scale=None):
        self.cfg = cfg
        self.system = system
        self.cloud = system.cloud
        self.plate = system.plate
        self.freq = np.asarray(frequencies_hz, float)
        self.prior_np = np.asarray(prior_states)
        if self.prior_np.shape != (len(self.freq), self.cloud.n, 8):
            raise ValueError(f"prior_states has unexpected shape {self.prior_np.shape}")
        self.dev, self.dt = device_from(cfg), dtype_from(cfg)
        seed_all(int(seed))
        fcfg = _fusion_settings(cfg)
        # Optional nodal thickness field carried by the prior.  Default None means a uniform
        # plate, in which case every nodal array below is identically one and the physics loss
        # reduces EXACTLY to the original scalar expressions.
        n = self.cloud.n
        self.hs_np = np.ones(n) if thickness_scale is None else np.asarray(thickness_scale, float)
        if self.hs_np.shape != (n,):
            raise ValueError(f"thickness_scale must have shape ({n},), got {self.hs_np.shape}")
        if np.any(self.hs_np <= 0.0):
            raise ValueError("thickness_scale must be strictly positive")
        self.net = RMResidualNetwork(
            input_dim=19,
            hidden=fcfg.get("hidden_layers", [100, 100, 100]),
            activation=fcfg.get("activation", "tanh"),
        ).to(self.dev, self.dt)
        self.xy = torch.as_tensor(self.cloud.xy, device=self.dev, dtype=self.dt)
        self.hs = torch.as_tensor(self.hs_np, device=self.dev, dtype=self.dt)
        self.prior = torch.as_tensor(self.prior_np, device=self.dev, dtype=torch.complex128 if self.dt == torch.float64 else torch.complex64)
        physical_floor = np.array(
            [
                self.plate.w_scale,
                self.plate.w_scale / self.plate.L,
                self.plate.w_scale / self.plate.L,
                self.plate.p_scale * self.plate.L,
                self.plate.p_scale * self.plate.L,
                self.plate.p_scale * self.plate.L**2,
                self.plate.p_scale * self.plate.L**2,
                self.plate.p_scale * self.plate.L**2,
            ]
        )
        rms = np.sqrt(np.mean(np.abs(self.prior_np) ** 2, axis=(0, 1)))
        self.scales_np = np.maximum(rms, physical_floor * 1e-3)
        # Loss normalisation.  "global" (default) uses one scale per field, taken over the
        # whole frequency set, which is the historical behaviour: the weight of a frequency
        # in the objective then follows its amplitude, so a band whose response is two
        # orders below the peak contributes almost nothing.  "per_band" computes the same
        # scale inside each declared frequency band, so every band is weighted by its own
        # level.  The global scales are kept in ``scales_np`` for the downstream Bayesian
        # head either way; only the loss and the network input use the band-resolved tensor.
        self.band_of, self.n_band = self._band_index()
        mode = str(fcfg.get("loss_scaling", "global"))
        if mode not in ("global", "per_band"):
            raise ValueError(f"rm_fusion.loss_scaling must be 'global' or 'per_band', got {mode}")
        band_rms = np.empty((self.n_band, self.prior_np.shape[2]))
        for band in range(self.n_band):
            select = self.band_of == band
            band_rms[band] = np.sqrt(np.mean(np.abs(self.prior_np[select]) ** 2, axis=(0, 1)))
        band_rms = np.maximum(band_rms, physical_floor * 1e-3)
        self.loss_scaling = mode
        self.band_scales_np = np.tile(self.scales_np, (self.n_band, 1)) if mode == "global" \
            else band_rms
        self.scales = torch.as_tensor(self.band_scales_np, device=self.dev, dtype=self.dt)
        self.tops = system.ops.bundle.torch(self.dev, self.dt)
        self.interior = np.asarray(self.cloud.interior, dtype=int)
        self.interior_t = torch.as_tensor(self.interior, device=self.dev, dtype=torch.long)
        self._prepare_observations(observations)
        self._prepare_evidence_gate()
        self._prepare_boundary_indices()

    def _band_index(self):
        """Band membership of every frequency, from the declared fusion bands."""
        bands = (_fusion_settings(self.cfg).get("frequency", {}) or {}).get("bands", []) or []
        edges = [(float(b["min_hz"]), float(b["max_hz"])) for b in bands
                 if "min_hz" in b and "max_hz" in b]
        if not edges:
            return np.zeros(len(self.freq), dtype=int), 1
        membership = np.full(len(self.freq), -1, dtype=int)
        for index, frequency in enumerate(self.freq):
            for band, (low, high) in enumerate(edges):
                if low - 1e-9 <= frequency <= high + 1e-9:
                    membership[index] = band
                    break
        if np.any(membership < 0):
            missing = self.freq[membership < 0]
            raise ValueError(f"frequencies outside every declared band: {missing[:5]}")
        return membership, len(edges)

    def _prepare_evidence_gate(self):
        """Per-frequency shrinkage of the correction, from the evidence in the data.

        The gate is built from the calibrated prior's standardised residual at the
        training sensors only, so it is deployable and uses no reference field.  Where
        that residual already sits at the noise level the observations cannot fix the
        direction of a correction, and the correction is shrunk towards zero; where the
        residual stands above the noise it is retained.  Disabled by default, in which
        case the gate is identically one and the behaviour is unchanged.
        """
        n = len(self.freq)
        gcfg = (_fusion_settings(self.cfg).get("evidence_gate", {}) or {})
        if not gcfg.get("enabled", False):
            self.rho_np = np.ones(n, float)
            self.gate_np = np.ones(n, float)
            self.gate = torch.ones(n, device=self.dev, dtype=self.dt)
            return
        cdt = torch.complex128 if self.dt == torch.float64 else torch.complex64
        rho = np.ones(n, float)
        for i in range(n):
            H, obs, sig = self.H_by_frequency[i], self.obs_by_frequency[i], self.sigma_by_frequency[i]
            if H.shape[0] == 0:
                continue
            q = torch.as_tensor(self.prior_np[i, :, 0], device=self.dev, dtype=cdt)
            pred = torch.complex(H @ q.real, H @ q.imag)
            rho[i] = float(torch.sqrt(torch.mean(torch.abs(pred - obs) ** 2 / sig ** 2)).cpu())
        rho_t = float(gcfg.get("rho_threshold", 1.5))
        g = np.clip((rho - 1.0) / (rho_t - 1.0), 0.0, 1.0) if rho_t > 1.0 else (rho >= 1.0).astype(float)
        self.rho_np = rho
        self.gate_np = g
        self.gate = torch.as_tensor(g, device=self.dev, dtype=self.dt)

    def _prepare_observations(self, observations):
        d = convert_response_type(observations.table, "displacement")
        d = d[(d.split == "train") & d.quality_flag.str.lower().isin(["good", "ok", "use"])].copy()
        cdt = torch.complex128 if self.dt == torch.float64 else torch.complex64
        self.H_by_frequency, self.obs_by_frequency, self.sigma_by_frequency = [], [], []
        for f in self.freq:
            g = d[np.isclose(d.frequency_hz, f)]
            if len(g):
                coords = g[["x", "y"]].to_numpy(float)
                H = ObservationOperator.from_coordinates(self.cloud.xy, coords).matrix.toarray()
                obs = g.real_response.to_numpy() + 1j * g.imag_response.to_numpy()
                sig = g.noise_std.to_numpy(float)
                component = np.sqrt(g.sigma_real.to_numpy(float) ** 2 + g.sigma_imag.to_numpy(float) ** 2)
                sig = np.where(np.isfinite(sig) & (sig > 0), sig, component)
            else:
                H = np.zeros((0, self.cloud.n)); obs = np.zeros(0, complex); sig = np.zeros(0)
            self.H_by_frequency.append(torch.as_tensor(H, device=self.dev, dtype=self.dt))
            self.obs_by_frequency.append(torch.as_tensor(obs, device=self.dev, dtype=cdt))
            self.sigma_by_frequency.append(torch.as_tensor(np.maximum(sig, 1e-30), device=self.dev, dtype=self.dt))

    def _prepare_boundary_indices(self):
        all_boundary = sorted(set(np.concatenate(list(self.cloud.boundary.values())).tolist()))
        corners = [n for n in all_boundary if sum(n in set(v.tolist()) for v in self.cloud.boundary.values()) > 1]
        x_non, y_non = [], []
        for edge, nodes in self.cloud.boundary.items():
            target = x_non if edge.startswith("x") else y_non
            target.extend([int(n) for n in nodes if int(n) not in corners])
        self.boundary = torch.as_tensor(all_boundary, device=self.dev, dtype=torch.long)
        self.corners = torch.as_tensor(corners, device=self.dev, dtype=torch.long)
        self.x_non = torch.as_tensor(sorted(set(x_non)), device=self.dev, dtype=torch.long)
        self.y_non = torch.as_tensor(sorted(set(y_non)), device=self.dev, dtype=torch.long)

    def _inputs(self, index):
        prior = self.prior[index]
        center = torch.as_tensor(0.5 * (self.cloud.xy.min(0) + self.cloud.xy.max(0)), device=self.dev, dtype=self.dt)
        xy = (self.xy - center) / self.plate.L
        fmid = 0.5 * (self.freq.min() + self.freq.max())
        fhalf = max(0.5 * (self.freq.max() - self.freq.min()), 1e-12)
        fn = torch.full((self.cloud.n, 1), (self.freq[index] - fmid) / fhalf, device=self.dev, dtype=self.dt)
        pn = prior / self.scales[self.band_of[index]]
        features = torch.cat([xy, fn, pn.real, pn.imag], dim=1)
        return features

    def state(self, index):
        raw = self.net(self._inputs(index))
        correction = torch.complex(raw[:, :8], raw[:, 8:]) * self.scales[self.band_of[index]]
        # Shrink the correction where the data cannot determine it: at a frequency whose
        # calibrated residual already sits at the noise level, the direction of a
        # correction is set by the penalties rather than by the observations.
        correction = correction * self.gate[index]
        # Exact essential correction constraints for hard simply-supported edges.
        correction = correction.clone()
        correction[self.boundary, W] = 0
        correction[self.x_non, TY] = 0
        correction[self.y_non, TX] = 0
        correction[self.corners, TX] = 0
        correction[self.corners, TY] = 0
        return self.prior[index] + correction, correction

    def _apply(self, name, values, rows=None):
        return self.tops.apply(name, values, rows)

    def loss_one(self, index, flags=None):
        flags = flags or {}
        q, correction = self.state(index)
        f = float(self.freq[index])
        omega2 = (2.0 * math.pi * f) ** 2
        E_scale = float(flags.get("E_scale", 1.0))
        eta_scale = float(flags.get("eta_scale", 1.0))
        load_scale = float(flags.get("load_scale", 1.0))
        E = self.plate.E * E_scale
        D = E * self.plate.h**3 / (12.0 * (1.0 - self.plate.nu**2))
        G = E / (2.0 * (1.0 + self.plate.nu))
        damp = complex(1.0, self.plate.eta * eta_scale)
        # Nodal material fields.  The powers of hs match RMMixedDirectSystem._material_fields
        # exactly (Dc ~ hs**3, Sc ~ hs, mass ~ hs, rotary inertia ~ hs**3); with hs == 1 these
        # are the original scalars broadcast over the cloud, so the default path is unchanged.
        Dc = torch.as_tensor(D * damp, device=self.dev, dtype=q.dtype) * self.hs ** 3
        Sc = torch.as_tensor(self.system.kappa * G * self.plate.h * damp, device=self.dev,
                             dtype=q.dtype) * self.hs
        c = 0.5 * (1.0 - self.plate.nu)
        w, tx, ty, qx, qy, mxx, myy, mxy = (q[:, j] for j in range(8))
        shear = [qx - Sc * (self._apply("dx", w) - tx), qy - Sc * (self._apply("dy", w) - ty)]
        moment = [
            mxx - Dc * (self._apply("dx", tx) + self.plate.nu * self._apply("dy", ty)),
            myy - Dc * (self._apply("dy", ty) + self.plate.nu * self._apply("dx", tx)),
            mxy - Dc * c * (self._apply("dy", tx) + self._apply("dx", ty)),
        ]
        rows = self.interior
        p = self.plate.pressure * load_scale
        m_n = (self.plate.m * omega2) * self.hs
        ri_n = ((self.plate.rho * self.plate.h ** 3 / 12.0) * omega2) * self.hs ** 3
        equilibrium = [
            -self._apply("dx", qx, rows) - self._apply("dy", qy, rows) - m_n[self.interior_t] * w[self.interior_t] - p,
            -self._apply("dx", mxx, rows) - self._apply("dy", mxy, rows) - qx[self.interior_t] - ri_n[self.interior_t] * tx[self.interior_t],
            -self._apply("dy", myy, rows) - self._apply("dx", mxy, rows) - qy[self.interior_t] - ri_n[self.interior_t] * ty[self.interior_t],
        ]
        scale = self.scales[self.band_of[index]]
        boundary_terms = [q[self.boundary, W] / scale[W]]
        if len(self.x_non):
            boundary_terms.extend([q[self.x_non, TY] / scale[TY], q[self.x_non, MXX] / scale[MXX]])
        if len(self.y_non):
            boundary_terms.extend([q[self.y_non, TX] / scale[TX], q[self.y_non, MYY] / scale[MYY]])
        if len(self.corners):
            boundary_terms.extend([q[self.corners, TX] / scale[TX], q[self.corners, TY] / scale[TY]])

        l_const = torch.stack([torch.mean(torch.abs(r / scale[QX]) ** 2) for r in shear] + [torch.mean(torch.abs(r / scale[MXX]) ** 2) for r in moment]).mean()
        l_eq = torch.stack([
            torch.mean(torch.abs(equilibrium[0] / self.plate.p_scale) ** 2),
            torch.mean(torch.abs(equilibrium[1] / (self.plate.p_scale * self.plate.L)) ** 2),
            torch.mean(torch.abs(equilibrium[2] / (self.plate.p_scale * self.plate.L)) ** 2),
        ]).mean()
        l_bc = torch.stack([torch.mean(torch.abs(v) ** 2) for v in boundary_terms]).mean()
        H = self.H_by_frequency[index]
        if H.shape[0]:
            pred = H.to(q.dtype) @ w
            l_data = torch.mean(
                torch.abs((pred - self.obs_by_frequency[index]) / self.sigma_by_frequency[index]) ** 2
            )
        else:
            l_data = torch.zeros((), device=self.dev, dtype=self.dt)
        l_corr = torch.mean(torch.abs(correction / scale) ** 2)
        weights = _fusion_settings(self.cfg).get("loss_weights", {})
        if flags.get("no_physics", False):
            l_const = l_eq = l_bc = l_const * 0
        if flags.get("no_correction_regularization", False):
            l_corr = l_corr * 0
        total = (
            float(weights.get("data", 1.0)) * l_data
            + float(weights.get("constitutive", 1.0)) * l_const
            + float(weights.get("equilibrium", 1.0)) * l_eq
            + float(weights.get("boundary", 1.0)) * l_bc
            + float(weights.get("correction", 1e-3)) * l_corr
        )
        return total, (l_data, l_const, l_eq, l_bc, l_corr)

    def train(self, parameter_scales, flags=None):
        fcfg = _fusion_settings(self.cfg)
        epochs = int(fcfg.get("adam_epochs", 3000))
        batch = min(int(fcfg.get("frequency_batch_size", 6)), len(self.freq))
        rng = np.random.default_rng(int(self.cfg["project"].get("seed", 1201)))
        opt = torch.optim.Adam(self.net.parameters(), lr=float(fcfg.get("adam_lr", 1e-3)))
        log_every = max(int(fcfg.get("save_every", 100)), 1)
        hist, t0 = [], time.perf_counter()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        run_flags = dict(parameter_scales)
        run_flags.update(flags or {})
        for epoch in range(epochs):
            ids = rng.choice(len(self.freq), batch, replace=False)
            opt.zero_grad(set_to_none=True)
            results = [self.loss_one(int(i), run_flags) for i in ids]
            loss = torch.stack([r[0] for r in results]).mean()
            parts = [torch.stack([r[1][j] for r in results]).mean() for j in range(5)]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(fcfg.get("grad_clip", 10.0)))
            opt.step()
            if epoch % log_every == 0 or epoch == epochs - 1:
                hist.append(
                    {
                        "step": epoch + 1,
                        "loss": float(loss.detach().cpu()),
                        "loss_data": float(parts[0].detach().cpu()),
                        "loss_constitutive": float(parts[1].detach().cpu()),
                        "loss_equilibrium": float(parts[2].detach().cpu()),
                        "loss_boundary": float(parts[3].detach().cpu()),
                        "loss_correction": float(parts[4].detach().cpu()),
                        "elapsed_s": time.perf_counter() - t0,
                    }
                )
        with torch.no_grad():
            fused = torch.stack([self.state(i)[0] for i in range(len(self.freq))]).cpu().numpy()
        memory = torch.cuda.max_memory_allocated(self.dev) / 1024**2 if self.dev.type == "cuda" else 0.0
        return FusionResult(
            fused_states=fused,
            history=pd.DataFrame(hist),
            training_time_s=time.perf_counter() - t0,
            peak_gpu_memory_mb=float(memory),
            network_state={k: v.detach().cpu() for k, v in self.net.state_dict().items()},
        )
