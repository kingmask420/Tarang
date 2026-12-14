"""Core data types shared by every part of Tarang.

Every frame carries `provenance` ("simulated", "replay", "live") so the dashboard and any
downstream result can never present simulated numbers as measurements.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

Vec3 = Tuple[float, float, float]

PROVENANCES = ("simulated", "replay", "live")


@dataclass
class CsiFrame:
    """One channel measurement on one Tx->Rx link.

    csi: complex array shaped (n_rx_antennas, n_subcarriers). Single-antenna devices
         (Raspberry Pi / Nexmon, ESP32) use n_rx_antennas = 1.
    """
    t: float
    link_id: str
    csi: np.ndarray
    center_freq_hz: float
    bandwidth_hz: float
    rssi_dbm: Optional[float] = None
    seq: Optional[int] = None
    source: str = "unknown"
    provenance: str = "live"
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_subcarriers(self) -> int:
        return int(self.csi.shape[-1])

    def subcarrier_freqs(self) -> np.ndarray:
        """Absolute frequency of each subcarrier (Hz), evenly spread over the bandwidth."""
        n = self.n_subcarriers
        df = self.bandwidth_hz / n
        return self.center_freq_hz + (np.arange(n) - n / 2) * df


@dataclass
class RadarFrame:
    """mmWave radar detections (e.g. TI IWR6843 'detected points' TLV)."""
    t: float
    sensor_id: str
    points: np.ndarray  # (N, 4): x, y, z [m], radial velocity [m/s] in the sensor frame
    snr_db: Optional[np.ndarray] = None
    frame_number: Optional[int] = None
    source: str = "unknown"
    provenance: str = "live"


@dataclass
class CellularFrame:
    """Passive cellular / SDR measurement: received power and a short Doppler spectrum."""
    t: float
    sensor_id: str
    center_freq_hz: float
    sample_rate_hz: float
    power_dbfs: float
    doppler_hz: Optional[np.ndarray] = None       # frequency axis of the Doppler spectrum
    doppler_power_db: Optional[np.ndarray] = None
    source: str = "unknown"
    provenance: str = "live"


@dataclass
class PoseFrame:
    """A 3D human pose for one CSI window, optionally with several hypotheses."""
    t: float
    joints: np.ndarray                         # (17, 3) best estimate [m]
    hypotheses: Optional[np.ndarray] = None    # (K, 17, 3) samples from a generative model
    ground_truth: Optional[np.ndarray] = None  # (17, 3) when replaying a labelled dataset
    model: str = "none"
    provenance: str = "live"

    @property
    def spread_m(self) -> Optional[float]:
        """Mean per-joint standard deviation across hypotheses (uncertainty proxy)."""
        if self.hypotheses is None or len(self.hypotheses) < 2:
            return None
        return float(self.hypotheses.std(axis=0).mean())


# --------------------------------------------------------------------------- scene state

@dataclass
class Track:
    track_id: int
    position: Vec3
    velocity: Vec3
    cov_trace: float
    age_s: float
    sources: List[str] = field(default_factory=list)


@dataclass
class Vitals:
    breathing_bpm: Optional[float] = None
    breathing_conf: float = 0.0
    heart_bpm: Optional[float] = None
    heart_conf: float = 0.0
    link_id: Optional[str] = None


@dataclass
class SceneState:
    t: float = field(default_factory=time.time)
    room: Dict[str, Any] = field(default_factory=dict)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    links: List[Dict[str, Any]] = field(default_factory=list)
    presence: bool = False
    presence_conf: float = 0.0
    motion_index: float = 0.0
    occupancy: Optional[Dict[str, Any]] = None   # {"origin", "cell_m", "shape", "values"}
    tracks: List[Track] = field(default_factory=list)
    truth_people: List[Dict[str, Any]] = field(default_factory=list)  # simulator only
    vitals: Vitals = field(default_factory=Vitals)
    pose: Optional[Dict[str, Any]] = None
    radar_points: Optional[List[List[float]]] = None
    walls_estimated: List[List[float]] = field(default_factory=list)
    cellular: Optional[Dict[str, Any]] = None
    csi_view: Optional[Dict[str, Any]] = None    # small arrays for live plots
    provenance: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        if np.iscomplexobj(o):
            o = np.abs(o)
        a = np.round(o.astype(float), 4)
        if not np.all(np.isfinite(a)):
            return np.where(np.isfinite(a), a, None).tolist()
        return a.tolist()
    if isinstance(o, (np.floating,)):
        f = float(o)
        return round(f, 4) if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float):
        return round(o, 4) if np.isfinite(o) else None
    return o
