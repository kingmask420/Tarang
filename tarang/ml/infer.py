"""Runtime pose estimation used by the scene engine."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ..types import PoseFrame
from .data import PoseNorm, standardize_amp
from .models import DiffusionPose, build_model


class PoseEstimator:
    def __init__(self, ckpt_path: str, device: str = "cpu", k: int = 8):
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)   # never unpickle code
        self.kind = ck["kind"]
        self.kwargs = ck["kwargs"]
        self.model = build_model(self.kind, **self.kwargs).to(device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.norm = PoseNorm(**ck["pose_norm"])
        self.device, self.k = device, k
        self.report = ck.get("report", {})
        self.n_pk = self.kwargs["n_pk"]
        self.n_rx = self.kwargs["n_rx"]
        self.n_sc = self.kwargs["n_sc"]
        self.gen = torch.Generator(device=device if device in ("cpu", "cuda") else "cpu").manual_seed(0)

    def accepts(self, n_rx: int, n_sc: int) -> bool:
        return n_rx == self.n_rx and n_sc == self.n_sc

    @torch.no_grad()
    def predict(self, window: np.ndarray, t: float, provenance: str,
                ground_truth: Optional[np.ndarray] = None) -> PoseFrame:
        """window: (n_pk, n_rx, n_sc) complex or amplitude."""
        amp = np.abs(window).astype(np.float32)[None]
        x = standardize_amp(torch.from_numpy(amp).to(self.device))
        if isinstance(self.model, DiffusionPose):
            gen = self.gen if self.gen.device.type == x.device.type else None
            s = self.norm.decode(self.model.sample(x, k=self.k, generator=gen)).cpu().numpy()[0]
            joints = self.norm.decode(self.model.point(x)).cpu().numpy()[0]
            hyps = s
        else:
            joints, hyps = self.norm.decode(self.model(x)).cpu().numpy()[0], None
        return PoseFrame(t=t, joints=joints, hypotheses=hyps, ground_truth=ground_truth,
                         model=f"{self.kind}", provenance=provenance)
