"""CSI front-end signal processing.

Pipeline per link (ideas adapted from RuView's wifi-densepose-signal crate, MIT/Apache-2.0):
  1. Hampel outlier filter over time (window 7, 3 scaled MADs)
  2. phase sanitisation: unwrap across subcarriers, remove least-squares line (kills the random
     common phase and timing offset of commodity chips; also removes absolute ToF)
  3. power-delay profile (IFFT across subcarriers)
  4. motion features: per-subcarrier amplitude variance, variance-ratio subcarrier selection
  5. coherence score: how consistent a new frame is with the recent reference
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def hampel(x: np.ndarray, half_window: int = 3, n_sigma: float = 3.0, axis: int = 0) -> np.ndarray:
    """Replace outliers along `axis` with the rolling median. Works on real arrays."""
    x = np.asarray(x, dtype=float)
    xm = np.moveaxis(x, axis, 0)
    n = xm.shape[0]
    if n < 2 * half_window + 1:
        return x.copy()
    pad = np.pad(xm, [(half_window, half_window)] + [(0, 0)] * (xm.ndim - 1), mode="edge")
    windows = np.stack([pad[i:i + n] for i in range(2 * half_window + 1)], axis=0)
    med = np.median(windows, axis=0)
    mad = 1.4826 * np.median(np.abs(windows - med), axis=0)
    out = np.where(np.abs(xm - med) > n_sigma * np.maximum(mad, 1e-12), med, xm)
    return np.moveaxis(out, 0, axis)


def sanitize_phase(csi: np.ndarray) -> np.ndarray:
    """Unwrapped phase with the linear trend across subcarriers removed.

    csi: (..., n_subcarriers) complex. Returns phase of the same shape.
    """
    ph = np.unwrap(np.angle(csi), axis=-1)
    n = ph.shape[-1]
    k = np.arange(n) - (n - 1) / 2
    slope = (ph * k).sum(axis=-1, keepdims=True) / (k ** 2).sum()
    intercept = ph.mean(axis=-1, keepdims=True)
    return ph - slope * k - intercept


def sanitize(csi: np.ndarray) -> np.ndarray:
    """Complex CSI with the per-packet random phase/timing offset removed."""
    return np.abs(csi) * np.exp(1j * sanitize_phase(csi))


def normalize_amplitude(csi: np.ndarray) -> np.ndarray:
    """Remove per-packet AGC gain: scale so the mean subcarrier power is 1."""
    p = np.sqrt(np.mean(np.abs(csi) ** 2, axis=-1, keepdims=True))
    return csi / np.maximum(p, 1e-12)


def remove_null_subcarriers(csi: np.ndarray, rel_thresh: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    """Drop guard/DC/pilot-null subcarriers (near-zero power across the window).

    csi: (time, ..., sc). Returns (csi_kept, keep_mask).
    """
    p = np.mean(np.abs(csi) ** 2, axis=tuple(range(csi.ndim - 1)))
    keep = p > rel_thresh * np.median(p[p > 0]) if np.any(p > 0) else np.ones_like(p, bool)
    return csi[..., keep], keep


def power_delay_profile(csi: np.ndarray, bandwidth_hz: float, n_fft: Optional[int] = None,
                        window: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """|IFFT| of the (sanitised) CSI across subcarriers.

    Returns (delays_s, pdp) with pdp shaped (..., n_fft). Delay resolution is 1/bandwidth
    (12.5 ns = 3.75 m of path length at 80 MHz).
    """
    n = csi.shape[-1]
    n_fft = n_fft or int(2 ** np.ceil(np.log2(n * 4)))
    w = np.hanning(n) if window else np.ones(n)
    h = np.fft.ifft(csi * w, n=n_fft, axis=-1)
    delays = np.arange(n_fft) / (bandwidth_hz * n_fft / n)
    return delays, np.abs(h)


def amplitude_variance(window: np.ndarray) -> np.ndarray:
    """Per-subcarrier variance of normalised amplitude over a (time, ..., sc) window."""
    a = np.abs(normalize_amplitude(window))
    return a.var(axis=0)


def band_energy(window: np.ndarray, fs: float, lo_hz: float, hi_hz: Optional[float] = None,
                per_packet: bool = True) -> float:
    """Mean energy of the normalised CSI amplitude in a temporal frequency band.

    Walking changes path lengths at ~0.5-2 m/s -> 10-70 Hz at 5 GHz; breathing sits below 0.5 Hz.
    So energy above ~2 Hz measures gross motion, energy in 0.1-2 Hz measures a still person.
    """
    a = np.abs(normalize_amplitude(window) if per_packet else window).reshape(window.shape[0], -1)
    a = a - a.mean(axis=0, keepdims=True)
    spec = np.abs(np.fft.rfft(a, axis=0)) ** 2 / a.shape[0]
    f = np.fft.rfftfreq(a.shape[0], 1 / fs)
    hi = hi_hz if hi_hz is not None else fs / 2
    m = (f >= lo_hz) & (f <= hi)
    if not np.any(m):
        return 0.0
    return float(spec[m].sum(axis=0).mean() / a.shape[0])


def motion_index(window: np.ndarray, fs: float = 100.0, baseline: Optional[float] = None) -> float:
    """Gross-motion energy (2 Hz and up), relative to an empty-room baseline if given."""
    e = band_energy(window, fs, 2.0)
    return e / baseline if baseline else e


def presence_energy(window: np.ndarray, fs: float = 100.0, baseline: Optional[float] = None) -> float:
    """Energy from 0.1 Hz up: catches a still, breathing person as well as motion."""
    e = band_energy(window, fs, 0.1)
    return e / baseline if baseline else e


def select_subcarriers(window: np.ndarray, k: int = 16,
                       static_var: Optional[np.ndarray] = None) -> np.ndarray:
    """Indices of the k subcarriers with the highest motion/static variance ratio."""
    v = amplitude_variance(window).reshape(-1)
    if static_var is not None and static_var.size == v.size:
        score = v / np.maximum(static_var.reshape(-1), 1e-12)
    else:
        score = v
    return np.argsort(score)[::-1][:k]


def coherence(frame_amp: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray) -> float:
    """Inverse-variance weighted Gaussian agreement score in [0, 1] (RuView coherence.rs)."""
    sigma = np.maximum(ref_std, 1e-6)
    z = np.abs(frame_amp - ref_mean) / sigma
    w = 1.0 / (sigma ** 2 + 1e-6)
    return float(np.sum(w * np.exp(-0.5 * np.minimum(z, 10) ** 2)) / np.sum(w))


def resample_subcarriers(csi: np.ndarray, n_out: int) -> np.ndarray:
    """Linear resampling of complex CSI along the subcarrier axis (e.g. 242 -> 114)."""
    n_in = csi.shape[-1]
    if n_in == n_out:
        return csi
    xi = np.linspace(0, 1, n_in)
    xo = np.linspace(0, 1, n_out)
    flat = csi.reshape(-1, n_in)
    re = np.stack([np.interp(xo, xi, r.real) for r in flat])
    im = np.stack([np.interp(xo, xi, r.imag) for r in flat])
    return (re + 1j * im).reshape(csi.shape[:-1] + (n_out,))


class GridKey:
    """Frames with different subcarrier grids must never share a window (RuView lesson)."""

    @staticmethod
    def of(n_subcarriers: int, bandwidth_hz: float, n_rx: int) -> str:
        return f"{n_rx}x{n_subcarriers}@{int(round(bandwidth_hz / 1e6))}MHz"
