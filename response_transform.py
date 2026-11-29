"""Invertible radial transforms for complex neural response channels."""
from __future__ import annotations

import torch


def channels_to_complex(y: torch.Tensor) -> torch.Tensor:
    if y.shape[-1] != 2:
        raise ValueError("Complex response channels must have final dimension 2.")
    return torch.complex(y[..., 0], y[..., 1])


def complex_to_channels(z: torch.Tensor) -> torch.Tensor:
    return torch.stack((z.real, z.imag), dim=-1)


def compress_complex_response(w: torch.Tensor, w_scale: float = 1.0, eps: float = 1e-12) -> torch.Tensor:
    w_bar = w / float(w_scale)
    return w_bar / (1.0 + torch.abs(w_bar) + float(eps))


def inverse_complex_response(z: torch.Tensor, w_scale: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    amp = torch.abs(z)
    amp_safe = torch.clamp(amp, max=1.0 - float(eps))
    w = float(w_scale) * z / (1.0 - amp_safe)
    if not torch.isfinite(w.real).all() or not torch.isfinite(w.imag).all():
        raise FloatingPointError("Inverse response transform produced NaN or Inf.")
    return w


def bounded_response_from_raw(raw_channels: torch.Tensor, w_scale: float = 1.0, eps: float = 1e-6):
    """Map raw two-channel output into the unit disk and recover physical response."""
    raw = channels_to_complex(raw_channels)
    z = raw / (1.0 + torch.abs(raw))
    physical = inverse_complex_response(z, w_scale=w_scale, eps=eps)
    return complex_to_channels(physical), z
