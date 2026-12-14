"""Multi-target tracker: constant-velocity Kalman filters, Mahalanobis gating, greedy assignment.

Detections carry their own measurement noise (RTI peaks ~0.5 m, radar clusters ~0.15 m), so
the tracker fuses modalities by inverse variance automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from ..types import Track

GATE = 9.21  # chi-square 99 % for 2 dof


@dataclass
class Detection:
    x: float
    y: float
    sigma: float
    source: str


@dataclass
class _KF:
    tid: int
    x: np.ndarray                 # [x, y, vx, vy]
    P: np.ndarray
    hits: int = 1
    misses_s: float = 0.0
    age_s: float = 0.0
    sources: set = field(default_factory=set)


class Tracker:
    def __init__(self, q: float = 0.6, confirm_hits: int = 3, max_coast_s: float = 2.5,
                 bounds: Tuple[float, float] | None = None):
        self.q, self.confirm_hits, self.max_coast = q, confirm_hits, max_coast_s
        self.tracks: List[_KF] = []
        self.next_id = 1
        self.bounds = bounds

    def _predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * self.q ** 2
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + Q
            t.age_s += dt
            t.misses_s += dt
            if self.bounds:
                t.x[0] = np.clip(t.x[0], 0, self.bounds[0])
                t.x[1] = np.clip(t.x[1], 0, self.bounds[1])

    def update(self, dets: List[Detection], dt: float) -> None:
        self._predict(dt)
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(dets):
                R = np.eye(2) * d.sigma ** 2
                S = H @ t.P @ H.T + R
                v = np.array([d.x, d.y]) - H @ t.x
                m = float(v @ np.linalg.solve(S, v))
                if m < GATE:
                    pairs.append((m, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for m, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t, d = self.tracks[ti], dets[di]
            R = np.eye(2) * d.sigma ** 2
            S = H @ t.P @ H.T + R
            K = t.P @ H.T @ np.linalg.inv(S)
            t.x = t.x + K @ (np.array([d.x, d.y]) - H @ t.x)
            t.P = (np.eye(4) - K @ H) @ t.P
            t.hits += 1
            t.misses_s = 0.0
            t.sources.add(d.source)
        for di, d in enumerate(dets):
            if di in used_d:
                continue
            P = np.diag([d.sigma ** 2, d.sigma ** 2, 1.0, 1.0])
            self.tracks.append(_KF(self.next_id, np.array([d.x, d.y, 0.0, 0.0]), P, sources={d.source}))
            self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses_s <= self.max_coast
                       and not (t.hits < self.confirm_hits and t.misses_s > 0.6)]
        # merge tracks that converged onto the same target
        keep: List[_KF] = []
        for t in sorted(self.tracks, key=lambda k: -k.hits):
            if all(np.hypot(*(t.x[:2] - k.x[:2])) > 0.4 for k in keep):
                keep.append(t)
        self.tracks = keep

    def confirmed(self, z: float = 1.0) -> List[Track]:
        out = []
        for t in self.tracks:
            radar_backed = any(src.startswith("radar") for src in t.sources)
            if t.hits >= (self.confirm_hits if radar_backed else 3 * self.confirm_hits):
                out.append(Track(track_id=t.tid, position=(float(t.x[0]), float(t.x[1]), z),
                                 velocity=(float(t.x[2]), float(t.x[3]), 0.0),
                                 cov_trace=float(np.trace(t.P[:2, :2])), age_s=t.age_s,
                                 sources=sorted(t.sources)))
        return out
