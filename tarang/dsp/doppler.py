"""Doppler spectrogram from CSI and the MUSIC super-resolution estimator.

Doppler: STFT over time of the sanitised, background-removed CSI on the strongest subcarriers.
With a single receive antenna the sign of the Doppler shift is ambiguous after phase
sanitisation, so we report the magnitude spectrum (speed of path-length change).

MUSIC ToF / AoA (SpotFi-style) needs >= 2 coherent antennas (>= 3 for useful AoA); it is
provided for multi-antenna sources such as MM-Fi or Intel AX210 and is not used for 1x1 Pis.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import signal

from .csi import sanitize

C = 299_792_458.0


def doppler_spectrogram(window: np.ndarray, fs: float, center_freq_hz: float,
                        nperseg: int = 64, top_k: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """window: (time, n_rx, sc) complex. Returns (velocity_mps, times_s, power_db[vel, time])."""
    x = sanitize(window.reshape(window.shape[0], -1))
    x = x - x.mean(axis=0, keepdims=True)                  # remove static paths
    e = (np.abs(x) ** 2).mean(axis=0)
    idx = np.argsort(e)[::-1][:top_k]
    nperseg = min(nperseg, x.shape[0])
    f, t, z = signal.stft(x[:, idx], fs=fs, nperseg=nperseg, noverlap=nperseg * 3 // 4,
                          axis=0, return_onesided=False)
    p = (np.abs(z) ** 2).mean(axis=1)                       # (freq, time)
    p = np.fft.fftshift(p, axes=0)
    f = np.fft.fftshift(f)
    lam = C / center_freq_hz
    vel = f * lam                                           # path-length rate (m/s)
    return vel, t, 10 * np.log10(p + 1e-20)


def music_tof(csi: np.ndarray, bandwidth_hz: float, n_paths: int = 3, sub: int = 16,
              max_delay_s: float = 200e-9, n_grid: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """1D MUSIC over subcarriers (spatial smoothing with sub-arrays of length `sub`).

    csi: (snapshots, sc) complex, same antenna. Returns (delays_s, pseudo_spectrum).
    Relative delays only: sanitisation removes the absolute offset.
    """
    snaps, n = csi.shape
    df = bandwidth_hz / n
    R = np.zeros((sub, sub), complex)
    for s in range(snaps):
        for i in range(n - sub + 1):
            v = csi[s, i:i + sub][:, None]
            R += v @ v.conj().T
    R /= max(1, snaps * (n - sub + 1))
    w, V = np.linalg.eigh(R)
    En = V[:, : sub - n_paths]
    taus = np.linspace(0, max_delay_s, n_grid)
    k = np.arange(sub)[:, None]
    A = np.exp(-2j * np.pi * k * df * taus[None, :])
    den = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    return taus, 1.0 / np.maximum(den, 1e-12)


def music_aoa(csi: np.ndarray, center_freq_hz: float, spacing_m: float | None = None,
              n_paths: int = 2, n_grid: int = 361) -> Tuple[np.ndarray, np.ndarray]:
    """Angle-of-arrival MUSIC for a uniform linear array. csi: (snapshots, n_rx, sc)."""
    lam = C / center_freq_hz
    d = spacing_m or lam / 2
    snaps, n_rx, n_sc = csi.shape
    if n_rx < 2:
        raise ValueError("AoA needs at least 2 receive antennas")
    X = csi.transpose(1, 0, 2).reshape(n_rx, -1)
    R = X @ X.conj().T / X.shape[1]
    w, V = np.linalg.eigh(R)
    En = V[:, : max(1, n_rx - n_paths)]
    th = np.linspace(-90, 90, n_grid)
    m = np.arange(n_rx)[:, None]
    A = np.exp(-2j * np.pi * d / lam * m * np.sin(np.radians(th))[None, :])
    den = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    return th, 1.0 / np.maximum(den, 1e-12)
