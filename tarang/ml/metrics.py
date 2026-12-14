"""3D pose metrics (all distances returned in millimetres when inputs are metres)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-sample mean per-joint position error. pred, gt: (N, 17, 3)."""
    return np.linalg.norm(pred - gt, axis=-1).mean(axis=-1)


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = np.empty_like(pred)
    for i, (p, g) in enumerate(zip(pred, gt)):
        mp, mg = p.mean(0), g.mean(0)
        p0, g0 = p - mp, g - mg
        np_, ng = np.linalg.norm(p0), np.linalg.norm(g0)
        if np_ < 1e-9 or ng < 1e-9:
            out[i] = p
            continue
        p0, g0 = p0 / np_, g0 / ng
        u, s, vt = np.linalg.svd(p0.T @ g0)
        r = u @ vt
        if np.linalg.det(r) < 0:
            u[:, -1] *= -1
            s[-1] *= -1
            r = u @ vt
        out[i] = s.sum() * ng * (p0 @ r) + mg
    return out


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return mpjpe(procrustes_align(pred, gt), gt)


def pck(pred: np.ndarray, gt: np.ndarray, thresh_m: float) -> float:
    return float((np.linalg.norm(pred - gt, axis=-1) < thresh_m).mean())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def summarize(pred: np.ndarray, gt: np.ndarray, samples: Optional[np.ndarray] = None,
              ref_mean_pose: Optional[np.ndarray] = None) -> Dict[str, float]:
    """pred (N,17,3) point estimate; samples (N,K,17,3) optional generative hypotheses."""
    e = mpjpe(pred, gt)
    out = {"n": int(len(gt)), "mpjpe_mm": float(e.mean() * 1000),
           "pa_mpjpe_mm": float(pa_mpjpe(pred, gt).mean() * 1000),
           "pck@50mm": pck(pred, gt, 0.05), "pck@100mm": pck(pred, gt, 0.10),
           "pck@150mm": pck(pred, gt, 0.15)}
    if ref_mean_pose is not None:
        ref = np.broadcast_to(ref_mean_pose, gt.shape)
        out["mean_pose_mpjpe_mm"] = float(mpjpe(ref, gt).mean() * 1000)
    if samples is not None and samples.shape[1] > 1:
        per = np.stack([mpjpe(samples[:, k], gt) for k in range(samples.shape[1])], axis=1)
        spread = samples.std(axis=1).mean(axis=(1, 2))
        out["min_of_k_mpjpe_mm"] = float(per.min(axis=1).mean() * 1000)
        out["mean_sample_mpjpe_mm"] = float(per.mean() * 1000)
        out["spread_mm"] = float(spread.mean() * 1000)
        out["spread_error_spearman"] = spearman(spread, e)
        # coverage: fraction of joints whose truth lies within 2 sample-std of the sample mean
        mu, sd = samples.mean(axis=1), samples.std(axis=1).clip(min=1e-6)
        out["coverage_2sigma"] = float((np.abs(gt - mu) <= 2 * sd).mean())
    return out
