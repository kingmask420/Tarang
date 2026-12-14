"""Passive cellular reception with an RTL-SDR (receive only - never transmit on licensed bands).

What one RTL-SDR can honestly give (2.4 MS/s, one channel, no reference antenna):
  * received power of a downlink carrier (dBFS), which dips when bodies shadow the antenna
  * a "fluctuation Doppler" spectrum: FFT of the slow-time power envelope (1 kHz blocks),
    whose spread grows with motion near the receiver
True bistatic passive radar (cross-ambiguity function) needs a second, coherent reference
channel - e.g. a KrakenSDR - which this interface can grow into.

Sources: live RTL-SDR (pip install pyrtlsdr) or an `rtl_sdr -f <hz> -s 2.4e6 out.cu8` capture.
"""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Optional, Tuple

import numpy as np

from ..types import CellularFrame
from .base import Frame, Source


def analyse_iq(iq: np.ndarray, fs: float, block_s: float = 1e-3) -> Tuple[float, np.ndarray, np.ndarray]:
    """Returns (power_dbfs, doppler_hz, doppler_power_db) for a complex IQ segment."""
    p_inst = np.abs(iq) ** 2
    power_dbfs = float(10 * np.log10(max(p_inst.mean(), 1e-20)))
    n_blk = max(1, int(fs * block_s))
    nb = len(p_inst) // n_blk
    if nb < 8:
        return power_dbfs, np.zeros(1), np.zeros(1)
    env = p_inst[: nb * n_blk].reshape(nb, n_blk).mean(axis=1)
    env = env / max(env.mean(), 1e-20) - 1.0
    spec = np.abs(np.fft.fftshift(np.fft.fft(env * np.hanning(nb)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(nb, block_s))
    return power_dbfs, f, 10 * np.log10(spec + 1e-12)


def read_cu8(path: str, start: int = 0, count: Optional[int] = None) -> np.ndarray:
    """Complex samples [start, start+count) of an rtl_sdr .cu8 file, via memmap (no full load)."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    n_total = len(mm) // 2
    end = n_total if count is None else min(n_total, start + count)
    raw = (np.asarray(mm[2 * start: 2 * end], dtype=np.float32) - 127.5) / 127.5
    return raw[0::2] + 1j * raw[1::2]


class CellularSdrSource(Source):
    kind = "cellular_sdr"

    def __init__(self, sensor_id: str = "lte", center_freq_hz: float = 739e6,
                 sample_rate_hz: float = 2.4e6, gain: float | str = "auto",
                 iq_file: Optional[str] = None, segment_s: float = 0.2, name: str | None = None, **_):
        super().__init__(name or f"sdr:{sensor_id}")
        self.sensor_id, self.fc, self.fs = sensor_id, center_freq_hz, sample_rate_hz
        self.gain, self.iq_file, self.segment_s = gain, iq_file, segment_s
        self.provenance = "replay" if iq_file else "live"

    def _frame(self, iq: np.ndarray, t: float) -> CellularFrame:
        p, f, s = analyse_iq(iq, self.fs)
        return CellularFrame(t=t, sensor_id=self.sensor_id, center_freq_hz=self.fc,
                             sample_rate_hz=self.fs, power_dbfs=p, doppler_hz=f, doppler_power_db=s,
                             source=self.name, provenance=self.provenance)

    async def frames(self) -> AsyncIterator[Frame]:
        n = int(self.fs * self.segment_s)
        if self.iq_file:
            import os
            total = os.path.getsize(self.iq_file) // 2
            for k in range(total // n):
                if self.stopped:
                    return
                await asyncio.sleep(self.segment_s)
                seg = await asyncio.to_thread(read_cu8, self.iq_file, k * n, n)
                self.frames_out += 1
                yield self._frame(seg, k * self.segment_s)
            return
        try:
            from rtlsdr import RtlSdr  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("CellularSdrSource needs pyrtlsdr: pip install pyrtlsdr") from e
        sdr = RtlSdr()
        sdr.sample_rate, sdr.center_freq, sdr.gain = self.fs, self.fc, self.gain
        t0 = time.monotonic()
        try:
            while not self.stopped:
                iq = await asyncio.to_thread(sdr.read_samples, n)
                self.frames_out += 1
                yield self._frame(np.asarray(iq), time.monotonic() - t0)
        finally:
            sdr.close()
