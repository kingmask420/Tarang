"""Step 2 - turn simulated channels into Nexmon CSI, byte-for-byte like a Raspberry Pi capture.

A real BCM43455c0 (Pi 3B+/4/5) does not report the clean channel H(f). It reports

    H_meas[n, k] = g[n] * exp(j(phi0[n] + 2 pi k d[n] / N)) * (H[n, k] + noise)   quantised to int16

  g[n]     per-packet automatic gain (AGC), a few dB of jitter
  phi0[n]  common phase per packet (residual CFO, PLL phase): uniform random
  d[n]     symbol-timing offset in samples (STO/SFO): a random linear phase slope across k
  noise    receiver noise at a chosen SNR
  int16    the chip's fixed-point output; guard and DC subcarriers carry no signal

These are exactly the effects Tarang's DSP removes (per-packet amplitude normalisation, phase
sanitisation, null-subcarrier removal), so simulated captures exercise the real pipeline.
Impairment ranges are defaults to be calibrated against real Pi captures in step 3.

Used subcarriers (IEEE 802.11ac): 20 MHz +-1..28, 40 MHz +-2..58, 80 MHz +-2..122.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tarang.sources.nexmon import build_nexmon_payload, write_pcap  # noqa: E402

USED = {64: (1, 28), 128: (2, 58), 256: (2, 122)}         # |k| range carrying signal
BW_TO_N = {20: 64, 40: 128, 80: 256}


@dataclass
class Impairments:
    snr_db: float = 30.0
    agc_jitter_db: float = 1.0
    sto_std_samples: float = 0.4
    random_phase: bool = True
    peak_int16: float = 2500.0          # typical magnitude of nexmon_csi int16 values
    seed: int = 0


def used_mask(n: int) -> np.ndarray:
    lo, hi = USED[n]
    k = np.abs(np.arange(-n // 2, n // 2))
    return (k >= lo) & (k <= hi)


def impair(H: np.ndarray, imp: Impairments = Impairments()) -> np.ndarray:
    """H: (packets, N) clean channel in natural subcarrier order (-N/2..N/2-1).
    Returns complex int16-valued CSI as a Pi would report it (same order)."""
    rng = np.random.default_rng(imp.seed)
    T, N = H.shape
    used = used_mask(N)
    k = np.arange(-N // 2, N // 2)
    p_sig = np.mean(np.abs(H[:, used]) ** 2)
    sigma = np.sqrt(p_sig / 10 ** (imp.snr_db / 10) / 2)
    noisy = H + sigma * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    d = rng.normal(0, imp.sto_std_samples, (T, 1))
    phi0 = rng.uniform(-np.pi, np.pi, (T, 1)) if imp.random_phase else np.zeros((T, 1))
    rot = np.exp(1j * (phi0 + 2 * np.pi * k[None] * d / N))
    peak = np.percentile(np.abs(noisy[:, used]), 99)
    g = imp.peak_int16 / max(peak, 1e-30) * 10 ** (rng.normal(0, imp.agc_jitter_db, (T, 1)) / 20)
    out = g * rot * noisy
    out[:, ~used] = 0
    re = np.clip(np.round(out.real), -32768, 32767)
    im = np.clip(np.round(out.imag), -32768, 32767)
    return (re + 1j * im).astype(np.complex64)


def write_sim_pcap(path: str, H: np.ndarray, t: np.ndarray, channel: int = 42,
                   imp: Impairments = Impairments(), rssi_dbm: int = -45) -> dict:
    """Write a pcap that `tarang check-pcap` / NexmonPcapSource read like a real capture."""
    csi = impair(H, imp)
    t0 = 1_766_000_000.0                                  # any absolute epoch
    payloads = [(t0 + float(ti), build_nexmon_payload(c, seq=i % 65536, rssi=rssi_dbm, channel=channel))
                for i, (ti, c) in enumerate(zip(t, csi))]
    write_pcap(path, payloads)
    return {"packets": len(payloads), "nfft": H.shape[1], "impairments": asdict(imp)}


def band_select(H_full: np.ndarray, freqs: np.ndarray, fc: float, bw_mhz: int) -> np.ndarray:
    """Take the 20/40/80 MHz block centred on fc from a finer/wider simulated response."""
    n = BW_TO_N[bw_mhz]
    want = fc + np.arange(-n // 2, n // 2) * 312.5e3
    idx = np.array([np.argmin(np.abs(freqs - f)) for f in want])
    if np.max(np.abs(freqs[idx] - want)) > 1e3:
        raise ValueError("simulated frequency grid does not contain the requested subcarriers")
    return H_full[:, idx]
