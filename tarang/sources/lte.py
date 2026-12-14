"""Passive LTE downlink channel sounding ("cellular CSI") - receive only.

Every LTE cell broadcasts known reference signals. An SDR sampling the central 1.92 MHz of any
LTE carrier (an RTL-SDR can) sees the central 72 subcarriers, which always contain:
  PSS / SSS  (cell search, frame timing; 3GPP TS 36.211 sec. 6.11)
  CRS port 0 (cell-specific reference signal; sec. 6.10.1), 12 per OFDM symbol in this window
Dividing the received CRS by the known transmitted CRS gives the radio channel H(k, t) on those
subcarriers: the tower -> room -> SDR channel, which the Tarang engine processes like WiFi CSI.

Pipeline: CFO estimate (cyclic prefix) -> PSS search (N_ID_2, timing) -> SSS (N_ID_1, subframe 0/5)
-> per-slot FFT -> CRS least-squares channel -> 24 subcarriers per slot (two CRS symbols) ->
averaged to ~100 Hz frames.

Only public reference signals are used; no user data is decoded. Never transmit on these bands.
Normal cyclic prefix, FDD, sample rate 1.92 MS/s (FFT 128) are assumed.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator, Iterator, List, Optional, Tuple

import numpy as np

from ..types import CsiFrame
from .base import Frame, Source

FS = 1.92e6
NFFT = 128
SCS = 15e3
CP0, CP = 10, 9                      # samples at 1.92 MS/s: first symbol of a slot, others
SLOT = 960                           # 0.5 ms
SUBFRAME = 2 * SLOT
FRAME = 10 * SUBFRAME
N_SC = 72                            # central 6 RBs
SYM_START = [0] + [CP0 + NFFT + i * (CP + NFFT) for i in range(6)]   # symbol starts in a slot (incl. CP)
SYM_CP = [CP0] + [CP] * 6


def sc_to_bin(k: np.ndarray | int) -> np.ndarray:
    """Window subcarrier k in 0..71 (lowest frequency first) -> FFT bin (DC unused)."""
    k = np.asarray(k)
    off = k - 36
    return np.where(off < 0, off, off + 1) % NFFT


ALL_BINS = sc_to_bin(np.arange(N_SC))


# --------------------------------------------------------------------------- sequences
def pss(n_id_2: int) -> np.ndarray:
    u = (25, 29, 34)[n_id_2]
    n = np.arange(62)
    nn = np.where(n < 31, n * (n + 1), (n + 1) * (n + 2))
    return np.exp(-1j * np.pi * u * nn / 63)


def _m_seq(taps: Tuple[int, ...]) -> np.ndarray:
    x = [0, 0, 0, 0, 1]
    for i in range(26):
        x.append(sum(x[i + t] for t in taps) % 2)
    return 1 - 2 * np.array(x)


_S = _m_seq((2, 0))
_C = _m_seq((3, 0))
_Z = _m_seq((4, 2, 1, 0))


def sss(n_id_1: int, n_id_2: int, subframe: int) -> np.ndarray:
    qp = n_id_1 // 30
    q = (n_id_1 + qp * (qp + 1) // 2) // 30
    mp = n_id_1 + q * (q + 1) // 2
    m0 = mp % 31
    m1 = (m0 + mp // 31 + 1) % 31
    n = np.arange(31)
    s0, s1 = _S[(n + m0) % 31], _S[(n + m1) % 31]
    c0, c1 = _C[(n + n_id_2) % 31], _C[(n + n_id_2 + 3) % 31]
    z0, z1 = _Z[(n + m0 % 8) % 31], _Z[(n + m1 % 8) % 31]
    d = np.empty(62)
    if subframe == 0:
        d[0::2], d[1::2] = s0 * c0, s1 * c1 * z0
    else:
        d[0::2], d[1::2] = s1 * c0, s0 * c1 * z1
    return d


def gold(c_init: int, length: int) -> np.ndarray:
    nc = 1600
    n = length + nc + 31
    x1 = np.zeros(n, np.int8)
    x2 = np.zeros(n, np.int8)
    x1[0] = 1
    for i in range(31):
        x2[i] = (c_init >> i) & 1
    for i in range(n - 31):
        x1[i + 31] = (x1[i + 3] + x1[i]) & 1
        x2[i + 31] = (x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) & 1
    return (x1[nc:nc + length] + x2[nc:nc + length]) & 1


_CRS_CACHE: dict = {}


def crs(cell_id: int, ns: int, l: int) -> Tuple[np.ndarray, np.ndarray]:
    """(window subcarrier indices [12], CRS symbols [12]) for port 0, slot ns, symbol l (0 or 4)."""
    key = (cell_id, ns, l)
    if key not in _CRS_CACHE:
        c_init = (1 << 10) * (7 * (ns + 1) + l + 1) * (2 * cell_id + 1) + 2 * cell_id + 1
        c = gold(c_init, 2 * 220)
        r = ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2)     # m' = 0..219
        v = 0 if l == 0 else 3
        shift = (v + cell_id % 6) % 6
        j = np.arange(12)
        _CRS_CACHE[key] = (6 * j + shift, r[104 + j])
    return _CRS_CACHE[key]


# --------------------------------------------------------------------------- synthesis (tests)
def ofdm_symbol(grid72: np.ndarray, cp: int) -> np.ndarray:
    X = np.zeros(NFFT, complex)
    X[ALL_BINS] = grid72
    x = np.fft.ifft(X) * np.sqrt(NFFT)
    return np.concatenate([x[-cp:], x])


def synth_subframe(cell_id: int, sf: int, rng: np.random.Generator,
                   channel: Optional[np.ndarray] = None) -> np.ndarray:
    """One 1 ms subframe (1920 samples) of the central 6 RBs. channel: (14, 72) complex or None."""
    n1, n2 = divmod(cell_id, 3)
    grid = (rng.choice([1, -1], (14, N_SC)) + 1j * rng.choice([1, -1], (14, N_SC))) / np.sqrt(2)
    for slot in range(2):
        ns = 2 * sf + slot
        for l in (0, 4):
            k, r = crs(cell_id, ns, l)
            grid[slot * 7 + l, k] = r
    if sf in (0, 5):
        pk = np.arange(62) + 5                      # 62 subcarriers centred in the 72 (5 guard each side)
        grid[6, :] = 0
        grid[6, pk] = pss(n2)
        grid[5, :] = 0
        grid[5, pk] = sss(n1, n2, sf)
    if channel is not None:
        grid = grid * channel
    out = []
    for s in range(14):
        out.append(ofdm_symbol(grid[s], SYM_CP[s % 7]))
    return np.concatenate(out)


# --------------------------------------------------------------------------- receiver
def estimate_cfo(iq: np.ndarray, n_sym: int = 400) -> float:
    """Fractional CFO (Hz) from cyclic-prefix correlation, robust to unknown timing."""
    L = min(len(iq), n_sym * SLOT) - NFFT
    # x[n] conj(x[n+N]) has phase -2 pi f N / fs inside cyclic prefixes and zero mean elsewhere
    total = np.sum(iq[:L] * np.conj(iq[NFFT:NFFT + L]))
    return float(-np.angle(total) * FS / (2 * np.pi * NFFT))


def refine_cfo(iq: np.ndarray, lock: "CellLock", n_slots: int = 200) -> float:
    """Residual CFO from the CRS phase rotation between symbols 0 and 4 of each slot (2.14 kHz unambiguous)."""
    rot = 0j
    for i, (_, h0, h4) in enumerate(_crs_pairs(iq, lock)):
        rot += np.vdot(h0, h4)
        if i >= n_slots:
            break
    dt = (SYM_START[4] + SYM_CP[4] - SYM_START[0] - SYM_CP[0]) / FS
    return float(np.angle(rot) / (2 * np.pi * dt))


def _time_pss(n2: int) -> np.ndarray:
    g = np.zeros(N_SC, complex)
    g[np.arange(62) + 5] = pss(n2)
    X = np.zeros(NFFT, complex)
    X[ALL_BINS] = g
    return np.fft.ifft(X) * np.sqrt(NFFT)


@dataclass
class CellLock:
    cell_id: int
    n_id_2: int
    frame_start: int          # sample index of a radio-frame start (subframe 0, slot 0)
    cfo_hz: float
    pss_metric: float


def cell_search(iq: np.ndarray) -> Optional[CellLock]:
    """Find the strongest cell in >= 20 ms of 1.92 MS/s samples."""
    if len(iq) < 2 * FRAME:
        return None
    cfo = estimate_cfo(iq)
    n = np.arange(len(iq))
    x = iq * np.exp(-2j * np.pi * cfo * n / FS)
    seg = x[: FRAME + SLOT * 2]
    best = (0.0, 0, 0)
    pw = np.convolve(np.abs(seg) ** 2, np.ones(NFFT), mode="valid")
    for n2 in range(3):
        ref = _time_pss(n2)
        c = np.abs(np.correlate(seg, ref, mode="valid")) ** 2
        m = c / np.maximum(pw[: len(c)] * np.sum(np.abs(ref) ** 2), 1e-20)
        i = int(np.argmax(m[: FRAME]))
        if m[i] > best[0]:
            best = (float(m[i]), n2, i)
    metric, n2, pss_pos = best
    if metric < 0.15:
        return None
    # PSS is the last symbol of slot 0 / slot 10; SSS the one before it
    sym6 = SYM_START[6] + CP
    slot_start = pss_pos - sym6
    sss_start = slot_start + SYM_START[5] + CP
    Y = np.fft.fft(x[sss_start:sss_start + NFFT]) / np.sqrt(NFFT)
    P = np.fft.fft(x[pss_pos:pss_pos + NFFT]) / np.sqrt(NFFT)
    pk = sc_to_bin(np.arange(62) + 5)
    h = P[pk] / pss(n2)                                   # channel from PSS equalises SSS
    z = Y[pk] / np.where(np.abs(h) > 1e-9, h, 1e-9)
    best_s = (-1.0, 0, 0)
    for n1 in range(168):
        for sf in (0, 5):
            v = abs(np.real(np.vdot(sss(n1, n2, sf), z)))
            if v > best_s[0]:
                best_s = (v, n1, sf)
    _, n1, sf = best_s
    frame_start = slot_start - sf * SUBFRAME
    frame_start %= FRAME
    lock = CellLock(cell_id=3 * n1 + n2, n_id_2=n2, frame_start=int(frame_start), cfo_hz=cfo,
                    pss_metric=metric)
    for _ in range(2):
        lock.cfo_hz += refine_cfo(iq, lock)
    return lock


def _crs_pairs(iq: np.ndarray, lock: "CellLock"):
    """Per slot: (slot start, H at symbol-0 CRS interpolated to symbol-4 positions, H at symbol-4 CRS)."""
    n = np.arange(len(iq))
    x = iq * np.exp(-2j * np.pi * lock.cfo_hz * n / FS)
    for s0 in range(lock.frame_start % SLOT, len(x) - SLOT + 1, SLOT):
        ns = ((s0 - lock.frame_start) // SLOT) % 20
        H = []
        for l in (0, 4):
            st = s0 + SYM_START[l] + SYM_CP[l]
            Y = np.fft.fft(x[st:st + NFFT]) / np.sqrt(NFFT)
            k, r = crs(lock.cell_id, int(ns), l)
            H.append((k, Y[sc_to_bin(k)] / r))
        (k0, h0), (k4, h4) = H
        yield s0, np.interp(k4, k0, h0.real) + 1j * np.interp(k4, k0, h0.imag), h4


def extract_channel(iq: np.ndarray, lock: CellLock, t0_sample: int = 0) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (time_s, H[24]) per slot: CRS channel on 24 subcarriers (symbols 0 and 4 combined).

    t0_sample: absolute index of iq[0] in the stream (keeps CFO phase and slot numbering consistent).
    """
    n = np.arange(len(iq)) + t0_sample
    x = iq * np.exp(-2j * np.pi * lock.cfo_hz * n / FS)
    first = (lock.frame_start - t0_sample) % SLOT
    for s0 in range(first, len(x) - SLOT + 1, SLOT):
        abs_s = s0 + t0_sample
        ns = ((abs_s - lock.frame_start) // SLOT) % 20
        hs, ks = [], []
        for l in (0, 4):
            st = s0 + SYM_START[l] + SYM_CP[l]
            Y = np.fft.fft(x[st:st + NFFT]) / np.sqrt(NFFT)
            k, r = crs(lock.cell_id, int(ns), l)
            hs.append(Y[sc_to_bin(k)] / r)
            ks.append(k)
        k = np.concatenate(ks)
        h = np.concatenate(hs)
        order = np.argsort(k)
        yield abs_s / FS, h[order]


# --------------------------------------------------------------------------- streaming core
class LteCsiStream:
    """Feed consecutive IQ chunks; get CsiFrames back. Holds cell lock, CFO, slot timing."""

    def __init__(self, sensor_id: str, fc: float, rate_hz: float = 100.0, link_id: Optional[str] = None,
                 provenance: str = "live", source: str = "lte"):
        self.sensor_id, self.fc, self.link_id = sensor_id, fc, link_id
        self.provenance, self.source = provenance, source
        self.per = max(1, int(round(2000 / rate_hz)))       # 2000 slots per second
        self.buf = np.zeros(0, np.complex64)
        self.buf_start = 0
        self.lock: Optional[CellLock] = None
        self.acc: List[np.ndarray] = []
        self.ref: Optional[np.ndarray] = None
        self.count = 0
        self.last_error: Optional[str] = None

    def feed(self, chunk: np.ndarray) -> List[CsiFrame]:
        self.buf = np.concatenate([self.buf, chunk.astype(np.complex64)])
        out: List[CsiFrame] = []
        if self.lock is None:
            if len(self.buf) >= 3 * FRAME:
                lock = cell_search(self.buf)
                if lock is None:
                    self.last_error = "no LTE cell found (check frequency / gain / antenna)"
                    self.buf_start += len(self.buf) - FRAME
                    self.buf = self.buf[-FRAME:]
                    return out
                lock.frame_start = (lock.frame_start + self.buf_start) % FRAME
                self.lock = lock
                self.last_error = None
            else:
                return out
        usable = (len(self.buf) // SLOT) * SLOT
        consumed = 0
        for t, h in extract_channel(self.buf[:usable], self.lock, self.buf_start):
            consumed = int(round(t * FS)) - self.buf_start + SLOT
            # remove the slow common-phase drift (residual CFO / SDR clock) before averaging
            ph = np.angle(np.vdot(self.ref, h)) if self.ref is not None else 0.0
            hh = h * np.exp(-1j * ph)
            self.ref = hh if self.ref is None else 0.98 * self.ref + 0.02 * hh
            self.acc.append(hh)
            if len(self.acc) == self.per:
                self.count += 1
                cid = self.lock.cell_id
                out.append(CsiFrame(t=t, link_id=self.link_id or f"cell{cid}->{self.sensor_id}",
                                    csi=np.mean(self.acc, axis=0)[None, :].astype(np.complex64),
                                    center_freq_hz=self.fc, bandwidth_hz=1.08e6, seq=self.count & 0xFFFF,
                                    source=self.source, provenance=self.provenance,
                                    meta={"cell_id": cid, "cfo_hz": round(self.lock.cfo_hz, 1), "fixed_gain": True}))
                self.acc = []
        consumed = max(0, min(consumed, len(self.buf)))
        self.buf = self.buf[consumed:]
        self.buf_start += consumed
        return out


# --------------------------------------------------------------------------- source
class LteCsiSource(Source):
    """Cellular CSI from an LTE downlink: live RTL-SDR (pip install pyrtlsdr) or a .cu8 capture
    made with `rtl_sdr -f <downlink Hz> -s 1920000 -g 30 capture.cu8`.
    Emits CsiFrames (1 x 24 subcarriers, 1.08 MHz) at `rate_hz`, link id "cell<ID>-><sensor>".
    """
    kind = "lte_csi"

    def __init__(self, sensor_id: str = "sdr", center_freq_hz: float = 881.5e6, iq_file: Optional[str] = None,
                 gain: float | str = 30, rate_hz: float = 100.0, link_id: Optional[str] = None,
                 iq_chunks: Optional[Iterator[np.ndarray]] = None, provenance: Optional[str] = None,
                 realtime: bool = True, name: str | None = None, **_):
        super().__init__(name or f"lte:{sensor_id}")
        self.sensor_id, self.fc, self.iq_file, self.gain = sensor_id, center_freq_hz, iq_file, gain
        self.rate_hz, self.link_id, self.iq_chunks, self.realtime = rate_hz, link_id, iq_chunks, realtime
        self.provenance = provenance or ("replay" if iq_file else "live")
        self.lock: Optional[CellLock] = None

    def status(self) -> dict:
        d = super().status()
        d["cell"] = None if self.lock is None else {"cell_id": self.lock.cell_id, "cfo_hz": round(self.lock.cfo_hz, 1),
                                                     "pss_metric": round(self.lock.pss_metric, 3)}
        return d

    def _chunks(self) -> Iterator[np.ndarray]:
        n = int(FS * 0.1)                                    # 100 ms chunks
        if self.iq_chunks is not None:
            yield from self.iq_chunks
            return
        if self.iq_file:
            from .cellular import read_cu8
            import os
            total = os.path.getsize(self.iq_file) // 2
            for k in range(total // n):
                yield read_cu8(self.iq_file, k * n, n)
            return
        from rtlsdr import RtlSdr  # type: ignore
        sdr = RtlSdr()
        sdr.sample_rate, sdr.center_freq, sdr.gain = FS, self.fc, self.gain
        try:
            while not self.stopped:
                yield np.asarray(sdr.read_samples(n))
        finally:
            sdr.close()

    async def frames(self) -> AsyncIterator[Frame]:
        stream = LteCsiStream(self.sensor_id, self.fc, self.rate_hz, self.link_id, self.provenance, self.name)
        self.stream = stream
        it = self._chunks()
        wall0 = time.monotonic()
        while not self.stopped:
            chunk = await asyncio.to_thread(next, it, None)
            if chunk is None:
                return
            frames = await asyncio.to_thread(stream.feed, chunk)
            self.lock, self.last_error = stream.lock, stream.last_error
            for f in frames:
                self.frames_out += 1
                yield f
                if self.realtime:
                    lag = wall0 + f.t - time.monotonic()
                    if lag > 0:
                        await asyncio.sleep(lag)
            await asyncio.sleep(0)
