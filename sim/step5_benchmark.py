"""Step 5 - localisation and presence benchmark on the synthetic dataset, in rooms never seen in
training. Real captures (step 3) plug into the same functions via sim/real_capture.py.

Every sample goes through the Raspberry Pi chip model first (sim/nexmon_format.py: noise, AGC
jitter, random phase, timing offset, int16), 5 packets per position, and an empty-room
calibration of 50 packets per room. Device positions and room outline are assumed known.

Methods
  centre        guess the middle of the room (knows the room size)
  fingerprint   k-nearest-neighbour on CSI amplitude (the classic WiFi approach)
                  - same-room: trained on other positions in the *test* rooms (site survey)
                  - new-room : trained on the training rooms only
  backproject   physics only: joint fit of (gain, timing, echo) per link -> echo excess length ->
                ellipse per link -> argmax of the summed map
  bp+cnn        small CNN that reads the back-projection maps (room-normalised) and refines
                the position; trained on training rooms only
Presence: AUC of the calibrated change statistic, empty vs occupied, in the test rooms.

Run: python sim/step5_benchmark.py [--data sim/data/v1] [--links 0,1 | 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from localize import argmax_xy, backproject, calibrate, direct_offset, echo_fit, stack_group  # noqa: E402
from nexmon_format import Impairments, impair, used_mask  # noqa: E402

N_PKT, N_CAL, MAP = 5, 50, 48


def load(data, links=None):
    """Rooms of a dataset release; `links` selects receivers (e.g. [0, 1] = the two Pis)."""
    rooms = []
    for f in sorted(os.listdir(data)):
        if f.startswith("room_") and f.endswith(".npz") and ".tmp" not in f:
            d = np.load(os.path.join(data, f))
            spec = json.loads(str(d["spec"]))
            sel = list(range(d["H"].shape[1])) if links is None else list(links)
            spec["rx"] = [spec["rx"][i] for i in sel]
            rooms.append({"H": d["H"][:, sel], "empty": d["empty"][sel], "pos": d["pos"], "spec": spec})
    return rooms


def chip(H, seed):
    """H (n_packets, N) -> impaired packets; float view of int16 Nexmon output."""
    return impair(H, Impairments(seed=seed)).astype(np.complex128)


def room_features(room, rid, used, seed0):
    """Per sample: aligned diff per link -> delay profiles, BP map, amplitude fingerprint, presence stat."""
    spec = room["spec"]
    tx, rxs = spec["tx"], spec["rx"]
    L, W = spec["size"][:2]
    n_links = room["H"].shape[1]
    refs, offs = [], []
    for l in range(n_links):
        cal = chip(np.repeat(room["empty"][l][None], N_CAL, 0), seed0 + 7 * l)
        ref = calibrate(cal, used)
        refs.append(ref)
        offs.append(direct_offset(ref, used))
    out = {"xy": [], "bp": [], "fp": [], "stat": [], "stat_empty": [], "maps": []}

    def process(Hs, seed, need_profiles=True):
        """Hs: (n_links, N) clean channel at one position -> features from N_PKT impaired packets."""
        from localize import align
        profs, stat, fp = [], 0.0, []
        for l in range(n_links):
            pk = chip(np.repeat(Hs[l][None], N_PKT, 0), seed + 31 * l)
            xb = stack_group(pk, used)
            diff = align(xb, refs[l], used) - refs[l]
            stat += np.linalg.norm(diff[used]) / np.linalg.norm(refs[l][used])
            if need_profiles:
                profs.append(echo_fit(xb, refs[l], used, offs[l]))
            a = np.abs(pk[:, used]).mean(0)
            fp.append(a / np.linalg.norm(a))
        return profs, stat / n_links, np.concatenate(fp)

    for i in range(len(room["pos"])):
        profs, stat, fp = process(room["H"][i], seed0 + 1000 + 97 * i)
        xs, ys, m = backproject(profs, tx, rxs, (L, W), [0.0] * n_links, sharp=True, early=False)
        out["xy"].append(room["pos"][i])
        out["bp"].append(argmax_xy(xs, ys, m))
        out["fp"].append(fp)
        out["stat"].append(stat)
        out["maps"].append(resample_map(m, xs, ys, (L, W), tx, rxs))
    for j in range(len(room["pos"])):          # same number of empty-room trials
        _, stat, _ = process(room["empty"], seed0 + 500_000 + 89 * j, need_profiles=False)
        out["stat_empty"].append(stat)
    out = {k: np.array(v) for k, v in out.items()}
    out["room"] = np.full(len(room["pos"]), rid)
    out["size"] = np.array([L, W])
    return out


def resample_map(m, xs, ys, lw, tx, rxs):
    """Back-projection map on a fixed MAP x MAP grid in room-normalised coordinates, plus a
    channel marking the radios. Returns (3, MAP, MAP) float32."""
    u = np.linspace(0, 1, MAP)
    gx = np.interp(u * lw[0], xs, np.arange(len(xs)))
    gy = np.interp(u * lw[1], ys, np.arange(len(ys)))
    iy, ix = np.meshgrid(np.round(gy).astype(int), np.round(gx).astype(int), indexing="ij")
    bp = m[iy, ix]
    bp = (bp - bp.mean()) / (bp.std() + 1e-9)
    radios = np.zeros((MAP, MAP))
    for p, val in [(tx, 1.0)] + [(r, -1.0) for r in rxs]:
        cx, cy = p[0] / lw[0] * (MAP - 1), p[1] / lw[1] * (MAP - 1)
        Y, X = np.mgrid[0:MAP, 0:MAP]
        radios += val * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / 8.0)
    peak = np.zeros((MAP, MAP))
    i = np.unravel_index(np.argmax(m), m.shape)
    peak_xy = np.array([xs[i[1]] / lw[0], ys[i[0]] / lw[1]]) * (MAP - 1)
    Y, X = np.mgrid[0:MAP, 0:MAP]
    peak = np.exp(-((X - peak_xy[0]) ** 2 + (Y - peak_xy[1]) ** 2) / 8.0)
    return np.stack([bp, radios, peak]).astype(np.float32)


def split_ids(n):
    """Fixed room split, independent of how many rooms exist: every 5th room (index % 5 == 4) is a
    test room, index % 10 == 3 is a validation room (for the CNN), the rest train."""
    return {i for i in range(n) if i % 5 == 4}, {i for i in range(n) if i % 10 == 3}


def errors(pred, true):
    e = np.linalg.norm(pred - true, axis=1)
    return {"median_m": round(float(np.median(e)), 2), "mean_m": round(float(e.mean()), 2),
            "p90_m": round(float(np.percentile(e, 90)), 2), "within_1m": round(float((e < 1).mean()), 3)}


def knn(train_x, train_y, test_x, k=5):
    d = ((test_x[:, None, :] - train_x[None]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :k]
    return train_y[idx].mean(1)


def auc(neg, pos):
    s = np.r_[neg, pos]
    r = s.argsort().argsort() + 1
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def make_net():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.f = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
                nn.Conv2d(32, 32, 3, padding=4, dilation=4), nn.GELU(), nn.Conv2d(32, 1, 1))

        def forward(s, x):                      # soft-argmax -> normalised (u, v)
            h = s.f(x).flatten(1)
            w = torch.softmax(h, 1).view(-1, MAP, MAP)
            g = torch.linspace(0, 1, MAP)
            return torch.stack([(w.sum(1) * g).sum(1), (w.sum(2) * g).sum(1)], 1)

    return Net()


def train_cnn(Xtr, ytr, Xva, yva, epochs=40, seed=0):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            x = Xt[b]
            y = yt[b]
            if True:                               # flips are valid augmentations of a room
                if torch.rand(1) < 0.5:
                    x = x.flip(3); y = torch.stack([1 - y[:, 0], y[:, 1]], 1)
                if torch.rand(1) < 0.5:
                    x = x.flip(2); y = torch.stack([y[:, 0], 1 - y[:, 1]], 1)
            loss = (net(x) - y).abs().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = (net(torch.tensor(Xva)) - torch.tensor(yva, dtype=torch.float32)).abs().sum(1).mean().item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "v1"))
    ap.add_argument("--links", default="0,1", help="receivers to use: '0,1' = two Pis, '0,1,2' = +1")
    a = ap.parse_args()
    links = [int(x) for x in a.links.split(",")]
    rooms = load(a.data, links)
    n = len(rooms)
    used = used_mask(rooms[0]["H"].shape[-1])
    test_ids, va_ids = split_ids(n)
    t0 = time.time()
    feats = [room_features(r, i, used, seed0=10_000 * (i + 1)) for i, r in enumerate(rooms)]
    print(f"features for {n} rooms in {time.time() - t0:.0f} s", flush=True)
    te = [f for i, f in enumerate(feats) if i in test_ids]
    tr = [f for i, f in enumerate(feats) if i not in test_ids]
    cat = lambda fs, k: np.concatenate([f[k] for f in fs])
    y_te = cat(te, "xy")
    res = {"links": links, "rooms_train": len(tr), "rooms_test": len(te), "samples_test": len(y_te),
           "packets_per_position": N_PKT, "calibration_packets": N_CAL}

    # centre
    res["centre"] = errors(np.concatenate([np.repeat(f["size"][None] / 2, len(f["xy"]), 0) for f in te]), y_te)
    # fingerprint, same room (site survey): 2/3 of each test room's positions train, 1/3 test
    pr, tr_y = [], []
    for f in te:
        m = len(f["xy"]); cut = 2 * m // 3
        pr.append(knn(f["fp"][:cut], f["xy"][:cut], f["fp"][cut:]))
        tr_y.append(f["xy"][cut:])
    res["fingerprint_same_room"] = errors(np.concatenate(pr), np.concatenate(tr_y))
    # fingerprint, new room: positions normalised by room size, predicted in the test room's frame
    Xn = cat(tr, "fp"); Yn = np.concatenate([f["xy"] / f["size"] for f in tr])
    pr = [knn(Xn, Yn, f["fp"]) * f["size"] for f in te]
    res["fingerprint_new_room"] = errors(np.concatenate(pr), y_te)
    # physics back-projection
    res["backproject"] = errors(cat(te, "bp"), y_te)
    # bp + cnn
    trc = [f for i, f in enumerate(feats) if i not in test_ids and i not in va_ids]
    vac = [f for i, f in enumerate(feats) if i in va_ids]
    norm = lambda fs: np.concatenate([f["xy"] / f["size"] for f in fs]).astype(np.float32)
    t1 = time.time()
    net = train_cnn(cat(trc, "maps"), norm(trc), cat(vac, "maps"), norm(vac))
    import torch
    with torch.no_grad():
        pr = [net(torch.tensor(f["maps"])).numpy() * f["size"] for f in te]
    res["bp_cnn"] = errors(np.concatenate(pr), y_te)
    os.makedirs(os.path.join(HERE, "out", "step5", f"links_{len(links)}"), exist_ok=True)
    torch.save(net.state_dict(), os.path.join(HERE, "out", "step5", f"links_{len(links)}", "bp_cnn.pt"))
    res["cnn_train_seconds"] = round(time.time() - t1)
    # presence
    res["presence_auc"] = round(auc(cat(te, "stat_empty"), cat(te, "stat")), 4)
    thr = np.percentile(cat(tr, "stat_empty"), 99)        # threshold chosen on training rooms
    res["presence_threshold_from_train"] = round(float(thr), 4)
    res["presence_tpr_test"] = round(float((cat(te, "stat") > thr).mean()), 3)
    res["presence_fpr_test"] = round(float((cat(te, "stat_empty") > thr).mean()), 3)
    res["mean_room_area_m2"] = round(float(np.mean([f["size"].prod() for f in te])), 1)

    out = os.path.join(HERE, "out", "step5", f"links_{len(links)}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    plot_examples(te, rooms, test_ids, out, net)


def plot_examples(te, rooms, test_ids, out, net):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    plt.rcParams.update({"font.size": 8})
    fig, axs = plt.subplots(2, 4, figsize=(11, 5))
    f = te[0]
    rid = int(f["room"][0])
    spec = rooms[rid]["spec"]
    L, W = spec["size"][:2]
    for ax, i in zip(axs.ravel(), range(8)):
        m = f["maps"][i, 0]
        ax.imshow(m, origin="lower", extent=[0, L, 0, W], cmap="magma")
        ax.plot(*f["xy"][i], "o", mfc="none", mec="#7fd4ff", ms=10, mew=2, label="true")
        ax.plot(*f["bp"][i], "x", color="white", ms=8, mew=2, label="back-projection")
        with torch.no_grad():
            p = net(torch.tensor(f["maps"][i:i + 1])).numpy()[0] * f["size"]
        ax.plot(*p, "+", color="#2e9e6b", ms=12, mew=2, label="bp+cnn")
        ax.plot(*spec["tx"][:2], "^", color="#d1495b", ms=8)
        for r in spec["rx"]:
            ax.plot(*r[:2], "s", color="#ffd166", ms=7)
        ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"Unseen room {rid} ({L:.1f} × {W:.1f} m): back-projection maps; ▲ AP, ■ Pis", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "examples.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
