import torch, numpy as np, json, time, sys, argparse
import torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
from tarang.ml.data import load_envs
from tarang.ml.models import CSIEncoder
p = argparse.ArgumentParser()
p.add_argument('--seqnorm', default='none')      # none | full | causal
p.add_argument('--ctx', type=int, default=1)     # consecutive frames per sample
p.add_argument('--target', default='abs')        # abs | rr (root-relative)
p.add_argument('--epochs', type=int, default=8)
p.add_argument('--d', type=int, default=128); p.add_argument('--layers', type=int, default=2)
p.add_argument('--aug', type=int, default=1); p.add_argument('--drop', type=float, default=0.2)
p.add_argument('--tag', default='x')
a = p.parse_args()
d = load_envs('data/cache', ['E01'])
amp = d['amp'].astype(np.float32); pose = d['pose']; seq = d['seq']; subj = d['subj']
# --- per-sequence normalisation (removes static, person/placement-specific CSI) ---
if a.seqnorm != 'none':
    out = np.empty_like(amp)
    for s in np.unique(seq):
        ix = np.where(seq == s)[0]
        x = amp[ix]                                   # (T,10,3,114)
        if a.seqnorm == 'full':
            mu = x.mean((0, 1), keepdims=True); sd = x.std((0, 1), keepdims=True) + 1e-3
            out[ix] = (x - mu) / sd
        else:  # causal running stats over past frames (deployable)
            fm = x.mean(1)                            # (T,3,114) frame means
            cs = np.cumsum(fm, 0); cs2 = np.cumsum((x ** 2).mean(1), 0)
            n = np.arange(1, len(ix) + 1)[:, None, None]
            mu = cs / n; var = np.maximum(cs2 / n - mu ** 2, 1e-6)
            out[ix] = (x - mu[:, None]) / np.sqrt(var)[:, None]
    amp = out
else:
    m = amp.mean((1, 2, 3), keepdims=True); s = amp.std((1, 2, 3), keepdims=True) + 1e-6
    amp = (amp - m) / s
# --- temporal context: stack previous ctx-1 frames of the same sequence (causal) ---
N = len(amp); prev = np.arange(N)
first = np.r_[True, seq[1:] != seq[:-1]]
idx_prev = np.where(first, np.arange(N), np.arange(N) - 1)
ctx_idx = [np.arange(N)]
for _ in range(a.ctx - 1):
    ctx_idx.insert(0, idx_prev[ctx_idx[0]])
ctx_idx = np.stack(ctx_idx, 1)                         # (N, ctx)
y = pose - pose[:, :1] if a.target == 'rr' else pose
tr = np.isin(subj, range(1, 8)); va = subj == 8; te = np.isin(subj, [9, 10])
mu_y = y[tr].mean(0); sd_y = y[tr].std(0) + 1e-4
class M(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = CSIEncoder(n_pk=10 * a.ctx, d=a.d, layers=a.layers, heads=4, dropout=a.drop)
        s.head = nn.Sequential(nn.Dropout(a.drop), nn.Linear(a.d, 256), nn.GELU(), nn.Linear(256, 51))
    def forward(s, x): return s.head(s.enc(x)).view(-1, 17, 3)
torch.manual_seed(0); np.random.seed(0)
model = M()
def batch(ix, train):
    x = amp[ctx_idx[ix]].reshape(len(ix), 10 * a.ctx, 3, 114)
    x = torch.from_numpy(x)
    if train and a.aug:
        b = x.shape[0]
        x = x * (1 + 0.1 * torch.randn(b, 1, 3, 114)) + 0.1 * torch.randn(b, 1, 3, 114)   # per-subcarrier gain/offset
        x = x + 0.05 * torch.randn_like(x)
    return x, torch.from_numpy((y[ix] - mu_y) / sd_y)
tri = np.where(tr)[0]; vai = np.where(va)[0]; tei = np.where(te)[0]
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
steps = a.epochs * (len(tri) // 128)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps)
@torch.no_grad()
def predict(ix):
    model.eval(); out = []
    for i in range(0, len(ix), 1024):
        x, _ = batch(ix[i:i + 1024], False); out.append(model(x).numpy())
    return np.concatenate(out) * sd_y + mu_y
def mp(p_, ix):
    g = pose[ix]
    if a.target == 'abs':
        absm = np.linalg.norm(p_ - g, axis=-1).mean() * 1000
        p_rr = p_ - p_[:, :1]
    else:
        absm = float('nan'); p_rr = p_
    rrm = np.linalg.norm(p_rr - (g - g[:, :1]), axis=-1).mean() * 1000
    return absm, rrm
best = (1e9, None, -1)
for ep in range(a.epochs):
    model.train(); t0 = time.time(); np.random.shuffle(tri)
    for i in range(0, len(tri) - 127, 128):
        x, t = batch(tri[i:i + 128], True)
        loss = F.smooth_l1_loss(model(x), t, beta=0.1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
    v = mp(predict(vai), vai)
    key = v[1]
    if key < best[0]: best = (key, {k: w.clone() for k, w in model.state_dict().items()}, ep)
    print(f'ep {ep} val(S08) abs {v[0]:.1f} rr {v[1]:.1f}  {time.time()-t0:.0f}s', flush=True)
model.load_state_dict(best[1])
pt = predict(tei); r = mp(pt, tei)
g = pose[tei]; mean_rr = (pose[tr] - pose[tr][:, :1]).mean(0)
base_rr = np.linalg.norm(mean_rr - (g - g[:, :1]), axis=-1).mean() * 1000
base_abs = np.linalg.norm(pose[tr].mean(0) - g, axis=-1).mean() * 1000
res = dict(tag=a.tag, args=vars(a), best_ep=best[2], test_abs=r[0], test_rr=r[1], base_abs=base_abs, base_rr=base_rr)
print('RESULT', json.dumps(res, default=float), flush=True)
np.save(f'pred_{a.tag}.npy', pt)
