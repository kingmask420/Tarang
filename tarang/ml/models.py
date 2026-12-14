"""Pose models: CSI encoder + (a) direct 3D regressor, (b) conditional diffusion head.

CSIEncoder: each packet (n_rx x n_sc amplitudes) is a token -> Linear -> + learned position ->
Transformer encoder -> softmax attention pooling over time (the component RuView's MM-Fi study
found mattered most).

DiffusionPose: DDPM over the 17x3 pose (normalised), eps-prediction, cosine schedule. The
denoiser is an MLP with residual blocks conditioned on the CSI embedding and the timestep (FiLM).
Sampling K hypotheses gives a spread that should grow when the model is unsure - the
uncertainty RuView's models do not provide.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

N_JOINTS = 17


class CSIEncoder(nn.Module):
    def __init__(self, n_rx: int = 3, n_sc: int = 114, n_pk: int = 10, d: int = 192,
                 layers: int = 4, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_rx, self.n_sc, self.n_pk = n_rx, n_sc, n_pk
        self.inp = nn.Sequential(nn.Linear(n_rx * n_sc, d), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.zeros(1, n_pk, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool = nn.Linear(d, 1)
        self.out_dim = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, n_pk, n_rx, n_sc) amplitudes, already standardised. Returns (B, d)."""
        b = x.shape[0]
        h = self.inp(x.reshape(b, x.shape[1], -1)) + self.pos[:, : x.shape[1]]
        h = self.enc(h)
        w = torch.softmax(self.pool(h).squeeze(-1), dim=1)
        return (h * w.unsqueeze(-1)).sum(dim=1)


class PoseRegressor(nn.Module):
    kind = "regressor"

    def __init__(self, **enc_kw):
        super().__init__()
        self.encoder = CSIEncoder(**enc_kw)
        d = self.encoder.out_dim
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, N_JOINTS * 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).view(-1, N_JOINTS, 3)


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class _ResBlock(nn.Module):
    def __init__(self, d: int, c: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.l1 = nn.Linear(d, d)
        self.film = nn.Linear(c, 2 * d)
        self.n2 = nn.LayerNorm(d)
        self.l2 = nn.Linear(d, d)

    def forward(self, h, c):
        s, b = self.film(c).chunk(2, dim=-1)
        y = self.l1(F.gelu(self.n1(h)))
        y = y * (1 + s) + b
        y = self.l2(F.gelu(self.n2(y)))
        return h + y


class DiffusionPose(nn.Module):
    kind = "diffusion"

    def __init__(self, steps: int = 100, width: int = 384, blocks: int = 4, cond_drop: float = 0.1,
                 **enc_kw):
        super().__init__()
        self.encoder = CSIEncoder(**enc_kw)
        dc = self.encoder.out_dim
        self.steps = steps
        self.cond_drop = cond_drop
        self.cdim = dc + 128
        self.inp = nn.Linear(N_JOINTS * 3, width)
        # regression anchor: diffusion models the residual around this deterministic estimate
        self.anchor = nn.Sequential(nn.Linear(dc, 256), nn.GELU(), nn.Linear(256, N_JOINTS * 3))
        self.res_scale = 0.5
        self.blocks = nn.ModuleList([_ResBlock(width, self.cdim) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, N_JOINTS * 3))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        s = 0.008
        ts = torch.linspace(0, steps, steps + 1) / steps
        ac = torch.cos((ts + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(1e-5, 0.999)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cum", torch.cumprod(1 - betas, dim=0))

    def denoise(self, xt: torch.Tensor, t: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        c = torch.cat([emb, timestep_embedding(t, 128)], dim=1)
        h = self.inp(xt.reshape(xt.shape[0], -1))
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h).view(-1, N_JOINTS, 3)

    def anchor_pose(self, emb: torch.Tensor) -> torch.Tensor:
        return self.anchor(emb).view(-1, N_JOINTS, 3)

    def loss(self, x: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """pose: normalised (B, 17, 3). Anchor regression loss + diffusion loss on the residual."""
        b = pose.shape[0]
        emb = self.encoder(x)
        anchor = self.anchor_pose(emb)
        l_anchor = F.smooth_l1_loss(anchor, pose, beta=0.1)
        res = (pose - anchor.detach()) / self.res_scale
        c = emb
        if self.training and self.cond_drop > 0:
            keep = (torch.rand(b, 1, device=x.device) > self.cond_drop).float()
            c = emb * keep
        t = torch.randint(0, self.steps, (b,), device=x.device)
        a = self.alphas_cum[t].view(b, 1, 1)
        eps = torch.randn_like(res)
        xt = a.sqrt() * res + (1 - a).sqrt() * eps
        return l_anchor + F.mse_loss(self.denoise(xt, t, c), eps)

    @torch.no_grad()
    def point(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic best estimate (the regression anchor), normalised (B, 17, 3)."""
        return self.anchor_pose(self.encoder(x))

    @torch.no_grad()
    def sample(self, x: torch.Tensor, k: int = 8, ddim_steps: int = 25, eta: float = 1.0,
               guidance: float = 1.0, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Returns (B, k, 17, 3) normalised samples (DDIM; eta=1 keeps diversity)."""
        b = x.shape[0]
        emb0 = self.encoder(x)
        anchor = self.anchor_pose(emb0).repeat_interleave(k, dim=0)
        emb = emb0.repeat_interleave(k, dim=0)
        xt = torch.randn(b * k, N_JOINTS, 3, device=x.device, generator=generator)
        ts = torch.linspace(self.steps - 1, 0, ddim_steps, device=x.device).long()
        for i, t in enumerate(ts):
            tt = t.repeat(b * k)
            eps = self.denoise(xt, tt, emb)
            if guidance != 1.0:
                eps_u = self.denoise(xt, tt, torch.zeros_like(emb))
                eps = eps_u + guidance * (eps - eps_u)
            a = self.alphas_cum[t]
            a_prev = self.alphas_cum[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            x0 = (xt - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = x0.clamp(-6, 6)
            sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).clamp(min=0).sqrt()
            dir_ = (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            noise = torch.randn(xt.shape, device=x.device, generator=generator) if i + 1 < len(ts) else 0
            xt = a_prev.sqrt() * x0 + dir_ + sigma * noise
        return (anchor + self.res_scale * xt).view(b, k, N_JOINTS, 3)


def build_model(kind: str, **kw) -> nn.Module:
    if kind == "regressor":
        return PoseRegressor(**kw)
    if kind == "diffusion":
        return DiffusionPose(**kw)
    raise ValueError(kind)
