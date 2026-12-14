"""Fused occupancy grid (log-odds) with an explicit UNKNOWN state.

Evidence from each modality is turned into a per-cell log-odds update; cells no sensor covers
stay at 0 log-odds and are flagged unknown (coverage mask), never shown as "empty".
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


class OccupancyGrid:
    def __init__(self, width: float, depth: float, cell_m: float = 0.15, decay: float = 0.9,
                 l_max: float = 4.0):
        self.cell = cell_m
        self.nx = int(np.ceil(width / cell_m))
        self.ny = int(np.ceil(depth / cell_m))
        self.L = np.zeros((self.ny, self.nx))
        self.coverage = np.zeros((self.ny, self.nx), bool)
        self.decay, self.l_max = decay, l_max
        xs = (np.arange(self.nx) + 0.5) * cell_m
        ys = (np.arange(self.ny) + 0.5) * cell_m
        self.gx, self.gy = np.meshgrid(xs, ys)

    def begin_update(self) -> None:
        self.L *= self.decay

    def add_image(self, img: np.ndarray, coverage: np.ndarray, gain: float = 1.5) -> None:
        """Non-negative image (e.g. RTI) on the same grid -> log-odds in [-0.4, +gain]."""
        if img.shape != self.L.shape:
            return
        norm = img / max(float(img.max()), 1e-9)
        upd = np.where(coverage, gain * np.clip(norm - 0.5, 0, None) * 2 - 0.3 * (1 - norm), 0.0)
        self.L += upd
        self.coverage |= coverage
        np.clip(self.L, -self.l_max, self.l_max, out=self.L)

    def add_detections(self, dets: List[Tuple[float, float, float]], fov_mask: Optional[np.ndarray] = None,
                       gain: float = 2.0) -> None:
        """Point detections (x, y, sigma_m) as Gaussian log-odds bumps; free space inside the FoV."""
        if fov_mask is not None:
            self.coverage |= fov_mask
            self.L -= 0.25 * fov_mask
        for x, y, s in dets:
            self.L += gain * np.exp(-((self.gx - x) ** 2 + (self.gy - y) ** 2) / (2 * s * s))
        np.clip(self.L, -self.l_max, self.l_max, out=self.L)

    def fov_mask(self, pos: np.ndarray, yaw_deg: float, half_fov_deg: float = 60, max_range: float = 8) -> np.ndarray:
        dx, dy = self.gx - pos[0], self.gy - pos[1]
        ang = np.degrees(np.arctan2(dy, dx)) - yaw_deg
        ang = (ang + 180) % 360 - 180
        return (np.abs(ang) <= half_fov_deg) & (np.hypot(dx, dy) <= max_range)

    def probability(self) -> np.ndarray:
        return 1 / (1 + np.exp(-self.L))

    def to_json(self) -> Dict:
        p = self.probability()
        p = np.where(self.coverage, p, -1.0)      # -1 = unknown
        return {"origin": [0.0, 0.0], "cell_m": self.cell, "shape": [self.ny, self.nx],
                "values": np.round(p, 3).tolist()}
