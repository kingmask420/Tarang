"""MM-Fi data preparation and leak-free splits.

`prepare_mmfi` converts the slow per-frame .mat files into one compact .npz per environment:
    amp   float16 (N, 10, 3, 114)   CSI amplitude, NaN/inf repaired
    pose  float32 (N, 17, 3)        3D joints [m]
    seq   int32   (N,)              sequence index (for splitting by whole sequence)
    subj, act  int16 (N,)
Splits never put frames of one sequence on both sides (MM-Fi frames overlap in time, so frame-
level random splits leak - the RuView review flagged this).
"""
from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

ENVS = ["E01", "E02", "E03", "E04"]


def _clean_amp(amp: np.ndarray) -> np.ndarray:
    amp = amp.astype(np.float32)
    bad = ~np.isfinite(amp)
    if bad.any():
        fill = np.nanmean(np.where(bad, np.nan, amp)) if (~bad).any() else 0.0
        amp[bad] = fill
    return amp


def prepare_mmfi(root: str, out_dir: str, envs: Sequence[str] = ENVS, verbose: bool = True) -> List[str]:
    import scipy.io as sio
    os.makedirs(out_dir, exist_ok=True)
    written = []
    seq_counter = 0
    for env in envs:
        amps, poses, seqs, subs, acts = [], [], [], [], []
        seq_dirs = sorted(glob.glob(os.path.join(root, env, "S*", "A*")))
        for sd in seq_dirs:
            gtp = os.path.join(sd, "ground_truth.npy")
            if not os.path.isfile(gtp):
                continue
            gt = np.load(gtp).astype(np.float32)
            subj = int(sd.split(os.sep)[-2][1:])
            act = int(sd.split(os.sep)[-1][1:])
            for i, fp in enumerate(sorted(glob.glob(os.path.join(sd, "wifi-csi", "frame*.mat")))):
                if i >= len(gt) or os.path.getsize(fp) == 0:
                    continue
                try:
                    a = _clean_amp(sio.loadmat(fp)["CSIamp"])          # (3, 114, 10)
                except Exception:  # noqa: BLE001
                    continue
                amps.append(np.transpose(a, (2, 0, 1)).astype(np.float16))
                poses.append(gt[i])
                seqs.append(seq_counter)
                subs.append(subj)
                acts.append(act)
            seq_counter += 1
            if verbose:
                print(f"\r{env}: {len(seq_dirs)} sequences, {len(amps)} frames", end="", flush=True)
        if verbose:
            print()
        if not amps:
            continue
        path = os.path.join(out_dir, f"mmfi_{env}.npz")
        np.savez(path, amp=np.stack(amps), pose=np.stack(poses), seq=np.array(seqs, np.int32),
                 subj=np.array(subs, np.int16), act=np.array(acts, np.int16))
        written.append(path)
    return written


def load_envs(cache_dir: str, envs: Sequence[str]) -> Dict[str, np.ndarray]:
    parts = [np.load(os.path.join(cache_dir, f"mmfi_{e}.npz")) for e in envs
             if os.path.isfile(os.path.join(cache_dir, f"mmfi_{e}.npz"))]
    if not parts:
        raise FileNotFoundError(f"no mmfi_<env>.npz for {list(envs)} in {cache_dir}; run `tarang prepare-mmfi`")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def split_by_sequence(seq: np.ndarray, val_frac: float = 0.15, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    ids = np.unique(seq)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(len(ids) * val_frac))
    val = np.isin(seq, ids[:n_val])
    return np.where(~val)[0], np.where(val)[0]


def standardize_amp(amp: torch.Tensor) -> torch.Tensor:
    """Per-sample standardisation of a (B, 10, 3, 114) amplitude batch (removes AGC/gain)."""
    m = amp.mean(dim=(1, 2, 3), keepdim=True)
    s = amp.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    return (amp - m) / s


class PoseNorm:
    """Pose normalisation: per-coordinate mean/std over the training set."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)

    @staticmethod
    def fit(poses: np.ndarray) -> "PoseNorm":
        return PoseNorm(poses.mean(axis=0), poses.std(axis=0) + 1e-4)

    def encode(self, p: torch.Tensor) -> torch.Tensor:
        return (p - torch.as_tensor(self.mean, device=p.device)) / torch.as_tensor(self.std, device=p.device)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z * torch.as_tensor(self.std, device=z.device) + torch.as_tensor(self.mean, device=z.device)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class ArrayPoseDataset(Dataset):
    def __init__(self, amp: np.ndarray, pose: np.ndarray, idx: Optional[np.ndarray] = None):
        self.amp, self.pose = amp, pose
        self.idx = np.arange(len(amp)) if idx is None else idx

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(self.amp[j].astype(np.float32)), torch.from_numpy(self.pose[j])


def synthetic_mmfi(n_seq: int = 12, frames: int = 60, seed: int = 0) -> Dict[str, np.ndarray]:
    """Tiny learnable stand-in with MM-Fi shapes (for tests / pipeline smoke runs only)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.25, (17, 3)).astype(np.float32) + np.array([0, -0.5, 3.0], np.float32)
    mix = rng.normal(0, 1, (4, 3 * 114)).astype(np.float32)
    amps, poses, seqs = [], [], []
    for s in range(n_seq):
        for f in range(frames):
            z = rng.normal(0, 1, 4).astype(np.float32)
            pose = base + 0.15 * z[:3][None, :] + 0.03 * rng.normal(size=(17, 3)).astype(np.float32)
            sig = (z @ mix).reshape(3, 114)
            amp = 10 + sig[None] + 0.3 * rng.normal(size=(10, 3, 114))
            amps.append(amp.astype(np.float16))
            poses.append(pose.astype(np.float32))
            seqs.append(s)
    return {"amp": np.stack(amps), "pose": np.stack(poses), "seq": np.array(seqs, np.int32)}


def prepare_mmfi_from_zip(zip_path: str, out_dir: str, verbose: bool = True) -> str:
    """Build mmfi_<ENV>.npz straight from an official MM-Fi environment zip (E0x.zip), reading only
    the WiFi CSI frames and ground truth from inside the archive - no 20 GB extraction needed."""
    import io
    import re
    import zipfile

    import scipy.io as sio
    z = zipfile.ZipFile(zip_path)
    names = z.namelist()
    env = names[0].split("/")[0]
    seqs: Dict[Tuple[str, str], dict] = {}
    for n in names:
        m = re.match(rf"{env}/(S\d+)/(A\d+)/(wifi-csi/frame(\d+)\.mat|ground_truth\.npy)$", n)
        if m:
            d = seqs.setdefault((m.group(1), m.group(2)), {"frames": {}, "gt": None})
            if m.group(4):
                d["frames"][int(m.group(4))] = n
            else:
                d["gt"] = n
    amps, poses, sq, sb, ac = [], [], [], [], []
    for si, ((s, a), d) in enumerate(sorted(seqs.items())):
        if d["gt"] is None:
            continue
        gt = np.load(io.BytesIO(z.read(d["gt"]))).astype(np.float32)
        for fi in sorted(d["frames"]):
            if fi - 1 >= len(gt):
                continue
            raw = z.read(d["frames"][fi])
            if not raw:
                continue
            try:
                amp = _clean_amp(sio.loadmat(io.BytesIO(raw))["CSIamp"])
            except Exception:  # noqa: BLE001
                continue
            amps.append(np.transpose(amp, (2, 0, 1)).astype(np.float16))
            poses.append(gt[fi - 1])
            sq.append(si)
            sb.append(int(s[1:]))
            ac.append(int(a[1:]))
        if verbose:
            print(f"\r{env}: {si + 1}/{len(seqs)} sequences, {len(amps)} frames", end="", flush=True)
    if verbose:
        print()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"mmfi_{env}.npz")
    np.savez(path, amp=np.stack(amps), pose=np.stack(poses), seq=np.array(sq, np.int32),
             subj=np.array(sb, np.int16), act=np.array(ac, np.int16))
    return path
