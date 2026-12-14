"""Radar point clouds -> world frame, people detections and a static map with wall estimates."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from ..config import Node, SceneConfig


def sensor_to_world(points: np.ndarray, node: Node) -> np.ndarray:
    """TI sensor frame (x right, y boresight, z up) -> room frame. Keeps the 4th (doppler) column."""
    if len(points) == 0:
        return np.zeros((0, 4))
    yaw = math.radians(node.yaw_deg)
    b = np.array([math.cos(yaw), math.sin(yaw)])
    r = np.array([math.sin(yaw), -math.cos(yaw)])
    pos = np.asarray(node.position, float)
    xy = pos[:2] + points[:, 0:1] * r + points[:, 1:2] * b
    z = pos[2] + points[:, 2]
    return np.column_stack([xy, z, points[:, 3]])


def cluster_people(world: np.ndarray, static_grid: "StaticMap", eps: float = 0.45,
                   min_pts: int = 4) -> List[Tuple[float, float, int]]:
    """Points that are moving or not on mapped static structure, clustered by greedy region
    growing in xy. Returns (x, y, n_points)."""
    if len(world) == 0:
        return []
    dyn = (np.abs(world[:, 3]) > 0.08) | ~static_grid.is_static(world[:, :2])
    pts = world[dyn, :2]
    if len(pts) == 0:
        return []
    labels = -np.ones(len(pts), int)
    k = 0
    for i in range(len(pts)):
        if labels[i] >= 0:
            continue
        labels[i] = k
        stack = [i]
        while stack:
            j = stack.pop()
            near = np.where((labels < 0) & (np.hypot(*(pts - pts[j]).T) < eps))[0]
            labels[near] = k
            stack.extend(near.tolist())
        k += 1
    out = []
    for c in range(k):
        m = labels == c
        if m.sum() >= min_pts:
            cx, cy = pts[m].mean(axis=0)
            out.append((float(cx), float(cy), int(m.sum())))
    return out


class StaticMap:
    """Evidence grid of static radar returns (doppler ~ 0), decaying slowly, plus RANSAC walls."""

    def __init__(self, cfg: SceneConfig, cell_m: float = 0.1, decay: float = 0.995):
        self.cell = cell_m
        self.margin = 1.0
        self.x0, self.y0 = -self.margin, -self.margin
        self.nx = int(np.ceil((cfg.room.width + 2 * self.margin) / cell_m))
        self.ny = int(np.ceil((cfg.room.depth + 2 * self.margin) / cell_m))
        self.ev = np.zeros((self.ny, self.nx))
        self.decay = decay
        self.frames = 0

    def _idx(self, xy: np.ndarray):
        ix = np.floor((xy[:, 0] - self.x0) / self.cell).astype(int)
        iy = np.floor((xy[:, 1] - self.y0) / self.cell).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix, iy, ok

    def update(self, world: np.ndarray, exclude_xy: Optional[np.ndarray] = None,
               exclude_r: float = 0.6) -> None:
        """Add static returns. Points near people (exclude_xy) are skipped: a person standing
        still has zero Doppler too and must not become a wall."""
        self.ev *= self.decay
        self.frames += 1
        if len(world) == 0:
            return
        stat = world[np.abs(world[:, 3]) <= 0.08]
        if exclude_xy is not None and len(exclude_xy) and len(stat):
            d = np.min(np.hypot(stat[:, 0:1] - exclude_xy[None, :, 0], stat[:, 1:2] - exclude_xy[None, :, 1]), axis=1)
            stat = stat[d > exclude_r]
        ix, iy, ok = self._idx(stat[:, :2])
        np.add.at(self.ev, (iy[ok], ix[ok]), 1.0)

    def is_static(self, xy: np.ndarray, thresh: float = 3.0, radius_cells: int = 2) -> np.ndarray:
        """True where static evidence exists within +-radius_cells (dilated, so sparse wall samples
        and wall corners don't leak through as 'people')."""
        mask = self.ev > thresh
        if radius_cells > 0:
            m = mask.copy()
            for dy in range(-radius_cells, radius_cells + 1):
                for dx in range(-radius_cells, radius_cells + 1):
                    m |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            mask = m
        ix, iy, ok = self._idx(xy)
        res = np.zeros(len(xy), bool)
        res[ok] = mask[iy[ok], ix[ok]]
        return res

    def wall_points(self, thresh: float = 3.0) -> np.ndarray:
        iy, ix = np.where(self.ev > thresh)
        return np.column_stack([self.x0 + (ix + 0.5) * self.cell, self.y0 + (iy + 0.5) * self.cell])

    def estimate_walls(self, max_lines: int = 8, inlier_m: float = 0.12, min_inliers: int = 15,
                       iters: int = 300, seed: int = 0) -> List[List[float]]:
        """Sequential RANSAC line fitting on static evidence. Returns [x1, y1, x2, y2] segments."""
        pts = self.wall_points()
        rng = np.random.default_rng(seed)
        segs: List[List[float]] = []
        while len(pts) >= min_inliers and len(segs) < max_lines:
            best = None
            for _ in range(iters):
                i, j = rng.choice(len(pts), 2, replace=False)
                d = pts[j] - pts[i]
                nrm = np.linalg.norm(d)
                if nrm < 0.3:
                    continue
                n = np.array([-d[1], d[0]]) / nrm
                dist = np.abs((pts - pts[i]) @ n)
                inl = dist < inlier_m
                if best is None or inl.sum() > best.sum():
                    best = inl
            if best is None or best.sum() < min_inliers:
                break
            q = pts[best]
            c = q.mean(axis=0)
            u = np.linalg.svd(q - c)[2][0]
            s = (q - c) @ u
            # split the inliers at gaps > 0.6 m and keep the longest run
            order = np.sort(s)
            gaps = np.where(np.diff(order) > 0.6)[0]
            bounds = np.split(order, gaps + 1)
            run = max(bounds, key=lambda r: r[-1] - r[0])
            if run[-1] - run[0] > 0.8:
                a, b = c + run[0] * u, c + run[-1] * u
                segs.append([round(float(a[0]), 3), round(float(a[1]), 3),
                             round(float(b[0]), 3), round(float(b[1]), 3)])
            pts = pts[~best]
        return segs
