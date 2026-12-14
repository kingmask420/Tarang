"""Train and evaluate WiFi -> 3D pose models on prepared MM-Fi caches.

Protocols
  cross_env : train on --train-envs, test on --test-envs (e.g. E01 -> E04). The research target.
  in_env    : same envs, split by whole sequence (no temporal leakage). The optimistic reference.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ArrayPoseDataset, PoseNorm, load_envs, split_by_sequence, standardize_amp
from .metrics import summarize
from .models import DiffusionPose, build_model


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _model_kwargs(kind: str, amp_shape) -> dict:
    n_pk, n_rx, n_sc = amp_shape[1:]
    kw = {"n_rx": n_rx, "n_sc": n_sc, "n_pk": n_pk}
    return kw


@torch.no_grad()
def predict(model, norm: PoseNorm, loader, device: str, k: int = 8, seed: int = 0):
    model.eval()
    preds, gts, samples = [], [], []
    g = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(seed)
    for amp, pose in loader:
        x = standardize_amp(amp.to(device))
        if isinstance(model, DiffusionPose):
            s = model.sample(x, k=k, generator=g if device != "mps" else None)
            s = norm.decode(s).cpu().numpy()
            samples.append(s)
            preds.append(norm.decode(model.point(x)).cpu().numpy())
        else:
            preds.append(norm.decode(model(x)).cpu().numpy())
        gts.append(pose.numpy())
    pred, gt = np.concatenate(preds), np.concatenate(gts)
    smp = np.concatenate(samples) if samples else None
    return pred, gt, smp


def train(data_train: Dict[str, np.ndarray], data_test: Dict[str, np.ndarray], kind: str = "diffusion",
          epochs: int = 30, batch: int = 128, lr: float = 3e-4, device: str = "auto",
          out: Optional[str] = None, k_samples: int = 8, log=print, meta: Optional[dict] = None,
          max_train: Optional[int] = None) -> dict:
    device = pick_device(device)
    torch.manual_seed(0)
    tr_idx, va_idx = split_by_sequence(data_train["seq"], 0.1)
    if max_train:
        tr_idx = tr_idx[:max_train]
    norm = PoseNorm.fit(data_train["pose"][tr_idx])
    kw = _model_kwargs(kind, data_train["amp"].shape)
    model = build_model(kind, **kw).to(device)
    ds_tr = ArrayPoseDataset(data_train["amp"], data_train["pose"], tr_idx)
    ds_va = ArrayPoseDataset(data_train["amp"], data_train["pose"], va_idx)
    ds_te = ArrayPoseDataset(data_test["amp"], data_test["pose"])
    dl_tr = DataLoader(ds_tr, batch_size=batch, shuffle=True, drop_last=len(ds_tr) > batch)
    dl_va = DataLoader(ds_va, batch_size=512)
    dl_te = DataLoader(ds_te, batch_size=512)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(dl_tr)))
    log(f"device={device} model={kind} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
        f"train={len(ds_tr)} val={len(ds_va)} test={len(ds_te)}")
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for amp, pose in dl_tr:
            x = standardize_amp(amp.to(device))
            y = norm.encode(pose.to(device))
            if isinstance(model, DiffusionPose):
                loss = model.loss(x, y)
            else:
                loss = torch.nn.functional.smooth_l1_loss(model(x), y, beta=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(amp)
            n += len(amp)
        pv, gv, _ = predict(model, norm, dl_va, device, k=4)
        val = summarize(pv, gv)["mpjpe_mm"]
        if val < best:
            best, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"epoch {ep:3d} loss {tot / max(n, 1):.4f}  val MPJPE {val:7.1f} mm  ({time.time() - t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    pt, gt, st = predict(model, norm, dl_te, device, k=k_samples)
    report = summarize(pt, gt, st, ref_mean_pose=norm.mean)
    report.update({"model": kind, "epochs": epochs, "best_val_mpjpe_mm": best})
    if meta:
        report.update(meta)
    log(json.dumps(report, indent=2))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        torch.save({"kind": kind, "kwargs": kw, "state_dict": model.state_dict(), "pose_norm": norm.state(),
                    "report": report}, out)
        with open(os.path.splitext(out)[0] + "_report.json", "w") as fh:
            json.dump(report, fh, indent=2)
        log(f"saved {out}")
    return report


def train_from_cache(cache_dir: str, train_envs: Sequence[str], test_envs: Sequence[str], **kw) -> dict:
    tr = load_envs(cache_dir, train_envs)
    if set(train_envs) == set(test_envs):
        a, b = split_by_sequence(tr["seq"], 0.25, seed=1)
        te = {k: v[b] for k, v in tr.items()}
        tr = {k: v[a] for k, v in tr.items()}
        protocol = "in_env"
    else:
        te = load_envs(cache_dir, test_envs)
        protocol = "cross_env"
    meta = {"protocol": protocol, "train_envs": list(train_envs), "test_envs": list(test_envs)}
    return train(tr, te, meta=meta, **kw)
