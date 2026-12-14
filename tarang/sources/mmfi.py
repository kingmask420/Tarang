"""MM-Fi dataset replay: streams WiFi CSI packets plus ground-truth 3D pose.

MM-Fi layout: <root>/E0x/S0y/A0z/wifi-csi/frameNNN.mat (CSIamp, CSIphase: 3 x 114 x 10) and
ground_truth.npy (297, 17, 3). Each frame (10 Hz) holds 10 packets, replayed at 100 Hz on link
"mmfi" so the pose estimator sees the same (3, 114, 10) window the model was trained on.
"""
from __future__ import annotations

import asyncio
import glob
import os
from typing import AsyncIterator, List, Optional

import numpy as np

from ..types import CsiFrame, PoseFrame
from .base import Frame, Source

MMFI_FC = 5.32e9      # MM-Fi WiFi: 5 GHz, 40 MHz (TP-Link N750), 114 subcarriers
MMFI_BW = 40e6


def load_mmfi_frame(path: str) -> np.ndarray:
    """(10, 3, 114) complex CSI for one MM-Fi frame (amplitude * exp(j phase) if phase exists)."""
    import scipy.io as sio
    m = sio.loadmat(path)
    amp = np.asarray(m["CSIamp"], dtype=np.float32)
    amp[~np.isfinite(amp)] = np.nan
    amp = np.where(np.isnan(amp), np.nanmean(amp) if np.isfinite(amp).any() else 0.0, amp)
    ph = np.asarray(m["CSIphase"], dtype=np.float32) if "CSIphase" in m else np.zeros_like(amp)
    ph = np.nan_to_num(ph)
    return np.transpose(amp * np.exp(1j * ph), (2, 0, 1)).astype(np.complex64)


def list_sequences(root: str, envs: Optional[List[str]] = None) -> List[str]:
    seqs = sorted(glob.glob(os.path.join(root, "E0*", "S*", "A*")))
    if envs:
        seqs = [s for s in seqs if s.split(os.sep)[-3] in envs]
    return [s for s in seqs if os.path.isfile(os.path.join(s, "ground_truth.npy"))]


class MMFiReplaySource(Source):
    kind = "mmfi"
    provenance = "replay"

    def __init__(self, root: str, envs: Optional[List[str]] = None, sequence: Optional[str] = None,
                 realtime: bool = True, loop: bool = True, link_id: str = "mmfi",
                 name: str | None = None, **_):
        super().__init__(name or "mmfi")
        self.root, self.envs, self.sequence = root, envs, sequence
        self.realtime, self.loop, self.link_id = realtime, loop, link_id

    async def frames(self) -> AsyncIterator[Frame]:
        seqs = [os.path.join(self.root, self.sequence)] if self.sequence else list_sequences(self.root, self.envs)
        if not seqs:
            raise RuntimeError(f"no MM-Fi sequences under {self.root}")
        t = 0.0
        while True:
            for seq in seqs:
                gt = np.load(os.path.join(seq, "ground_truth.npy")).astype(np.float32)
                frames = sorted(glob.glob(os.path.join(seq, "wifi-csi", "frame*.mat")))
                tag = "/".join(seq.split(os.sep)[-3:])
                for i, fp in enumerate(frames):
                    if self.stopped:
                        return
                    if os.path.getsize(fp) == 0:
                        continue
                    try:
                        pk = await asyncio.to_thread(load_mmfi_frame, fp)
                    except Exception as e:  # noqa: BLE001
                        self.errors += 1
                        self.last_error = f"{fp}: {e}"
                        continue
                    for j in range(pk.shape[0]):
                        self.frames_out += 1
                        yield CsiFrame(t=t + j * 0.01, link_id=self.link_id, csi=pk[j],
                                       center_freq_hz=MMFI_FC, bandwidth_hz=MMFI_BW, seq=i * 10 + j,
                                       source=self.name, provenance="replay",
                                       meta={"sequence": tag, "frame": i})
                    if i < len(gt):
                        yield PoseFrame(t=t, joints=gt[i], ground_truth=gt[i], model="ground-truth",
                                        provenance="replay")
                    t += 0.1
                    if self.realtime:
                        await asyncio.sleep(0.1)
                    else:
                        await asyncio.sleep(0)
            if not self.loop:
                return
