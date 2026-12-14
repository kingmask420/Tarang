"""Breathing and heart-rate estimation from a CSI time series of one link.

Method: pick the subcarriers whose sanitised phase / amplitude carry the most energy in the
breathing band, band-pass (Butterworth, zero-phase), then take the Welch PSD peak.
Confidence = peak power / mean in-band power, squashed to [0, 1]. Valid only while the person
is still; the engine gates vitals on a low motion index.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import signal

from .csi import hampel, sanitize_phase

BREATH_BAND = (0.1, 0.5)   # Hz -> 6-30 breaths/min
HEART_BAND = (0.8, 2.0)    # Hz -> 48-120 beats/min


def _band_signal(series: np.ndarray, fs: float, band: Tuple[float, float], top_k: int) -> np.ndarray:
    """series: (time, sc) real. Returns the mean of the top-k band-passed subcarriers (time,)."""
    x = series - series.mean(axis=0, keepdims=True)
    x = signal.detrend(x, axis=0)
    sos = signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x, axis=0)
    e = (y ** 2).mean(axis=0)
    idx = np.argsort(e)[::-1][:top_k]
    # align signs so subcarriers add constructively
    ref = y[:, idx[0]]
    sel = y[:, idx]
    signs = np.sign((sel * ref[:, None]).sum(axis=0))
    signs[signs == 0] = 1
    return (sel * signs).mean(axis=1)


def estimate_rate(series: np.ndarray, fs: float, band: Tuple[float, float],
                  top_k: int = 12, exclude_harmonics_of: Optional[float] = None,
                  conf_scale: float = 4.0) -> Tuple[Optional[float], float]:
    """Returns (rate_per_minute or None, confidence 0..1).

    exclude_harmonics_of: a fundamental (Hz) whose harmonics are masked out of the band, used
    to stop breathing harmonics being reported as heart rate.
    """
    if series.shape[0] < fs * 2 / band[0]:
        return None, 0.0
    s = _band_signal(series, fs, band, top_k)
    nper = min(len(s), int(fs * max(20.0, 3 / band[0])))
    f, p = signal.welch(s, fs=fs, nperseg=nper, nfft=max(4096, nper))
    m = (f >= band[0]) & (f <= band[1])
    if exclude_harmonics_of:
        for n in range(2, 12):
            m &= np.abs(f - n * exclude_harmonics_of) > 0.04
    if not np.any(m) or p[m].sum() <= 0:
        return None, 0.0
    fb, pb = f[m], p[m]
    i = int(np.argmax(pb))
    # parabolic interpolation of the peak
    if 0 < i < len(pb) - 1:
        a, b, c = pb[i - 1], pb[i], pb[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        fpk = fb[i] + d * (fb[1] - fb[0])
    else:
        fpk = fb[i]
    ratio = pb[i] / max(np.median(pb), 1e-20)
    conf = float(1 - np.exp(-(ratio - 1) / conf_scale)) if ratio > 1 else 0.0
    return float(fpk * 60.0), max(0.0, min(1.0, conf))


def vitals_from_csi(window: np.ndarray, fs: float) -> dict:
    """window: (time, n_rx, sc) complex CSI of one link while the subject is still."""
    w = window.reshape(window.shape[0], -1)
    phase = sanitize_phase(w)
    amp = np.abs(w)
    phase = hampel(phase, half_window=3, axis=0)
    amp = hampel(amp, half_window=3, axis=0)
    series = np.concatenate([phase, amp / max(amp.mean(), 1e-12)], axis=1)
    br, bc = estimate_rate(series, fs, BREATH_BAND)
    # Heart: phase only, breathing harmonics masked, much stricter confidence. Heart rate from a
    # single 1x1 link is experimental; treat it as unreliable unless confidence is high.
    hr, hc = estimate_rate(phase, fs, HEART_BAND, top_k=24,
                           exclude_harmonics_of=(br / 60.0) if br else None, conf_scale=40.0)
    return {"breathing_bpm": br, "breathing_conf": bc, "heart_bpm": hr, "heart_conf": hc}
