"""Radio tomographic imaging (RTI): occupancy image from per-link shadowing and variance.

Weight model (Wilson & Patwari): pixel j affects link l if it lies inside an ellipse with foci at
the link ends, d1 + d2 < d + excess; w_lj = 1/sqrt(d). Image x solves
    min ||W x - y||^2 + alpha ||x||^2      (closed form: x = P y, P precomputed)
y_l = attenuation of link l (dB below its unoccupied baseline) + k * short-term std of its RSS.
Baseline per link = running high percentile of the link's RSS (self-calibrating), or an explicit
empty-room calibration via `calibrate()`.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from ..config import SceneConfig


class RtiImager:
    def __init__(self, cfg: SceneConfig, cell_m: Optional[float] = None,
                 excess_m: Optional[float] = None, alpha: Optional[float] = None,
                 std_weight: float = 1.5, baseline_window: int = 2000):
        p = cfg.processing
        self.cfg = cfg
        self.cell = cell_m or p.rti_cell_m
        self.excess = excess_m or p.rti_excess_path_m
        self.alpha = alpha if alpha is not None else p.rti_reg
        self.std_weight = std_weight
        self.nx = int(np.ceil(cfg.room.width / self.cell))
        self.ny = int(np.ceil(cfg.room.depth / self.cell))
        xs = (np.arange(self.nx) + 0.5) * self.cell
        ys = (np.arange(self.ny) + 0.5) * self.cell
        self.gx, self.gy = np.meshgrid(xs, ys)            # (ny, nx)
        self.links = [l for l in cfg.links]
        self.link_index = {l.id: i for i, l in enumerate(self.links)}
        self.W = self._weights()
        n_pix = self.nx * self.ny
        WtW = self.W.T @ self.W
        self.P = np.linalg.solve(WtW + self.alpha * np.eye(n_pix), self.W.T)
        self.coverage = (self.W > 0).any(axis=0).reshape(self.ny, self.nx)
        self._hist: Dict[str, Deque[float]] = {l.id: deque(maxlen=baseline_window) for l in self.links}
        self._short: Dict[str, Deque[float]] = {l.id: deque(maxlen=50) for l in self.links}
        self._calib: Dict[str, float] = {}
        self._std_hist: Dict[str, Deque[float]] = {l.id: deque(maxlen=600) for l in self.links}
        # cells next to a node are covered by every link of that node: tomography piles up there
        node_xy = np.array([cfg.node(n).position[:2] for n in {x for l in self.links for x in (l.tx, l.rx)}])
        d_node = np.min(np.hypot(self.gx[..., None] - node_xy[:, 0], self.gy[..., None] - node_xy[:, 1]), axis=-1)
        self.peak_mask = d_node > 0.6

    def _weights(self) -> np.ndarray:
        W = np.zeros((len(self.links), self.nx * self.ny))
        for i, l in enumerate(self.links):
            a = np.asarray(self.cfg.node(l.tx).position[:2], float)
            b = np.asarray(self.cfg.node(l.rx).position[:2], float)
            d = float(np.linalg.norm(a - b))
            d1 = np.hypot(self.gx - a[0], self.gy - a[1])
            d2 = np.hypot(self.gx - b[0], self.gy - b[1])
            inside = (d1 + d2) < d + self.excess
            W[i] = (inside / np.sqrt(max(d, 0.1))).reshape(-1)
        return W

    @staticmethod
    def rss_db(csi: np.ndarray) -> float:
        return float(10 * np.log10(np.mean(np.abs(csi) ** 2) + 1e-20))

    def push(self, link_id: str, csi: np.ndarray) -> None:
        if link_id not in self._hist:
            return
        r = self.rss_db(csi)
        self._hist[link_id].append(r)
        self._short[link_id].append(r)

    def calibrate(self) -> Dict[str, float]:
        """Use the current history as the empty-room baseline (call with the room empty)."""
        self._calib = {k: float(np.median(v)) for k, v in self._hist.items() if len(v)}
        return self._calib

    def measurements(self) -> np.ndarray:
        y = np.zeros(len(self.links))
        for i, l in enumerate(self.links):
            h, s = self._hist[l.id], self._short[l.id]
            if len(s) < 5:
                continue
            base = self._calib.get(l.id, float(np.percentile(h, 90)) if len(h) > 20 else None)
            cur = float(np.mean(s))
            att = max(0.0, base - cur) if base is not None else 0.0
            sd = float(np.std(s))
            sh = self._std_hist[l.id]
            sh.append(sd)
            floor = float(np.percentile(sh, 10)) if len(sh) > 30 else 0.0
            y[i] = att + self.std_weight * max(0.0, sd - floor)
        return y

    def image(self) -> np.ndarray:
        """(ny, nx) non-negative image; larger = more likely occupied."""
        x = self.P @ self.measurements()
        return np.clip(x, 0, None).reshape(self.ny, self.nx)

    def peaks(self, img: np.ndarray, max_peaks: int = 4, rel: float = 0.45,
              min_sep_m: float = 0.8, min_abs: float = 0.25) -> List[Tuple[float, float, float]]:
        """Local maxima as (x, y, strength), strongest first."""
        img = np.where(self.peak_mask, img, 0.0)
        if img.max() <= min_abs:
            return []
        out: List[Tuple[float, float, float]] = []
        flat = np.argsort(img.reshape(-1))[::-1]
        for idx in flat:
            v = img.reshape(-1)[idx]
            if v < rel * img.max() or len(out) >= max_peaks:
                break
            yy, xx = divmod(int(idx), self.nx)
            x, y = (xx + 0.5) * self.cell, (yy + 0.5) * self.cell
            if all(np.hypot(x - px, y - py) >= min_sep_m for px, py, _ in out):
                out.append((x, y, float(v)))
        return out
