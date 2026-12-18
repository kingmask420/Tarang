"""Step 1 - single-link baseline: a person walks known paths; record CSI; validate against physics.

Two walks in a 5 x 4 x 2.8 m concrete room with one AP and one receiver (Pi):
  * crossing : the person crosses the AP-receiver line of sight  -> shadowing check
  * lateral  : the person walks along the far wall, never crossing -> Doppler check

Two person models:
  * human3gpp : 3GPP TR 38.901 Rel-19 ISAC "human" sensing target (absorbing body + coherent
                scattering point). The recommended model.
  * box       : 0.45 x 0.28 x 1.7 m block with a tissue-like material (for comparison)

Checks, all against geometry computed independently of the ray tracer:
  1. shadowing  - received power drops when the body blocks line of sight, only near the line
  2. Doppler    - the dynamic CSI's Doppler follows -(dL/dt)/lambda of the AP -> person -> Pi path
  3. echo delay - the change versus the empty room appears at the AP -> person -> Pi path length

Outputs in sim/out/step1/: csi_<walk>_<model>.npz, room.png, csi_amp.png, doppler.png,
delay.png, summary.json.   Run:  python sim/step1_baseline.py  (CPU, ~10 min; cached afterwards)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from room import RoomSpec, SimRoom, wifi_subcarriers  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out", "step1")
FS = 100.0          # packets per second
SPEED = 1.0         # m/s
FC = 5.21e9         # Hz (channel 42, 80 MHz)
C = 299_792_458.0
LAM = C / FC
SP_HEIGHT = 1.1     # m, assumed height of the person's dominant scattering centre (for theory)
MODELS = ("human3gpp", "box")
WALKS = {
    "crossing": ((1.0, 3.2), (4.2, 0.9)),
    "lateral": ((2.67, 3.04), (0.70, 3.37)),
}


def walk(name):
    a, b = (np.array(p, float) for p in WALKS[name])
    dur = np.linalg.norm(b - a) / SPEED
    t = np.arange(0, dur, 1 / FS)
    xy = a + np.outer(t / dur, b - a)
    yaw = float(np.arctan2(*(b - a)[::-1]))
    return t, xy, yaw


def echo_length(xy, tx, rx, h=SP_HEIGHT):
    p = np.c_[xy, np.full(len(xy), h)]
    return np.linalg.norm(p - np.asarray(tx), axis=1) + np.linalg.norm(p - np.asarray(rx), axis=1)


def simulate(spec, model, t, xy, yaw, freqs):
    room = SimRoom(spec, person=model, start_xy=tuple(xy[0]), yaw=yaw, frequency=FC)
    H = np.empty((len(t), len(freqs)), np.complex64)
    t0 = time.time()
    for i, (x, y) in enumerate(xy):
        room.set_person(x, y, yaw)
        H[i] = room.cfr(freqs)[0]
    return H, time.time() - t0


def doppler_spectrogram(H, t, win=64, hop=8, nfft=512, cut=3.0):
    """STFT of the dynamic CSI (window mean removed), summed over subcarriers."""
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / FS))
    w = np.hanning(win)[:, None]
    frames, centres = [], []
    for s in range(0, len(H) - win + 1, hop):
        seg = H[s:s + win] - H[s:s + win].mean(0, keepdims=True)
        S = np.fft.fftshift(np.fft.fft(seg * w, n=nfft, axis=0), axes=0)
        frames.append((np.abs(S) ** 2).sum(1))
        centres.append(t[s + win // 2])
    S = np.array(frames)
    S[:, np.abs(f) < cut] = 0          # quasi-static energy (shadowing trend) is not Doppler
    return S, np.array(centres), f


def main():
    os.makedirs(OUT, exist_ok=True)
    spec = RoomSpec()
    freqs = wifi_subcarriers(80, FC)
    empty = SimRoom(spec, person=None, frequency=FC).cfr(freqs)[0]
    summary = {"fs_hz": FS, "speed_mps": SPEED, "fc_hz": FC, "bandwidth_mhz": 80,
               "n_subcarriers": len(freqs), "range_resolution_m": round(C / 80e6, 2),
               "max_doppler_hz": round(2 * SPEED / LAM, 1)}
    data = {}
    for wname in WALKS:
        t, xy, yaw = walk(wname)
        for model in MODELS:
            cache = os.path.join(OUT, f"csi_{wname}_{model}.npz")
            if os.path.exists(cache) and "--fresh" not in sys.argv:
                H = np.load(cache)["H"]
            else:
                H, secs = simulate(spec, model, t, xy, yaw, freqs)
                np.savez_compressed(cache, H=H, t=t, xy=xy, yaw=yaw, freqs=freqs, empty=empty,
                                    tx=spec.tx, rx=spec.rx[0], model=model, walk=wname)
                summary[f"{model}_ms_per_packet"] = round(1000 * secs / len(t))
                print(f"{wname}/{model}: {len(t)} packets, {1000 * secs / len(t):.0f} ms each", flush=True)
            data[wname, model] = (t, xy, yaw, H)

    tx, rx = np.array(spec.tx), np.array(spec.rx[0])
    e_db = 10 * np.log10(np.mean(np.abs(empty) ** 2))
    for model in MODELS:
        # 1. shadowing on the crossing walk
        t, xy, yaw, H = data["crossing", model]
        p_db = 10 * np.log10(np.mean(np.abs(H) ** 2, axis=1))
        u, v = rx[:2] - tx[:2], xy - tx[:2]
        d_los = np.abs(u[0] * v[:, 1] - u[1] * v[:, 0]) / np.linalg.norm(u)
        summary[f"{model}_max_shadowing_db"] = round(float(e_db - p_db.min()), 1)
        summary[f"{model}_shadowing_at_dist_from_los_m"] = round(float(d_los[np.argmin(p_db)]), 2)
        summary[f"{model}_shadowing_when_1m_from_los_db"] = round(float(np.median(e_db - p_db[d_los > 1.0])), 1)

        # 2. Doppler on the lateral walk
        t, xy, yaw, H = data["lateral", model]
        L = echo_length(xy, tx, rx)
        fd = -np.gradient(L, t) / LAM
        S, tc, f = doppler_spectrogram(H, t)
        th = np.interp(tc, t, fd)
        peak = f[S.argmax(1)]
        near = np.array([S[i, np.abs(f - th[i]) < 3].sum() / max(S[i].sum(), 1e-30) for i in range(len(tc))])
        summary[f"{model}_doppler_theory_hz"] = [round(float(th.min()), 1), round(float(th.max()), 1)]
        summary[f"{model}_doppler_peak_median_err_hz"] = round(float(np.median(np.abs(peak - th))), 1)
        summary[f"{model}_doppler_energy_within_3hz"] = round(float(near.mean()), 2)
        summary[f"{model}_doppler_peaks_beyond_30hz"] = round(float((np.abs(peak) > 30).mean()), 2)
        data["spec", model] = (S, tc, f, t, fd)

        # 3. echo delay on the lateral walk (change vs empty room, delay domain)
        n = 4096
        h_t = np.fft.ifft((H - empty[None]) * np.hanning(len(freqs))[None], n=n, axis=1)
        rng_m = np.arange(n) / (n * 312.5e3) * C
        est = rng_m[np.abs(h_t[:, : n // 4]).argmax(1)]
        summary[f"{model}_echo_length_median_err_m"] = round(float(np.median(np.abs(est - L))), 2)
        data["pdp", model] = (np.abs(h_t[:, : n // 8]), rng_m[: n // 8], t, L)

    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    plots(spec, data, empty)


def plots(spec, data, empty):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    L, W, _ = spec.size
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    ax.add_patch(Rectangle((0, 0), L, W, fill=False, lw=2, color="#444"))
    for b in spec.furniture:
        ax.add_patch(Rectangle((b.centre[0] - b.half[0], b.centre[1] - b.half[1]), 2 * b.half[0], 2 * b.half[1],
                               color="#a0785a" if b.material == "wood" else "#8a99a6", alpha=0.8))
        ax.text(b.centre[0], b.centre[1], b.name, ha="center", va="center", fontsize=7, color="white")
    ax.plot(*np.array([spec.tx[:2], spec.rx[0][:2]]).T, ":", color="#999", lw=1, label="line of sight")
    for wname, col in (("crossing", "#2a6fdb"), ("lateral", "#e07b39")):
        _, xy, _, _ = data[wname, MODELS[0]]
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=2, label=f"{wname} walk")
        ax.annotate("", xy=xy[-1], xytext=xy[-12], arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax.plot(*spec.tx[:2], "^", ms=10, color="#d1495b", label="AP (tx)")
    ax.plot(*spec.rx[0][:2], "s", ms=9, color="#2e9e6b", label="Pi (rx)")
    ax.set_aspect("equal"); ax.set_xlim(-0.2, L + 0.2); ax.set_ylim(-0.2, W + 0.2)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("Simulated room, 5 × 4 × 2.8 m")
    ax.legend(fontsize=7, loc="center right", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "room.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, m in zip(axs, MODELS):
        t, _, _, H = data["crossing", m]
        A = 20 * np.log10(np.abs(H) + 1e-12)
        im = ax.imshow(A.T, aspect="auto", origin="lower", extent=[t[0], t[-1], -128, 127], cmap="viridis",
                       vmin=np.percentile(A, 2), vmax=np.percentile(A, 99.5))
        ax.set_title(f"crossing walk, {m}"); ax.set_xlabel("time [s]")
    axs[0].set_ylabel("subcarrier (80 MHz)")
    fig.colorbar(im, ax=axs, label="|H| [dB]", shrink=0.9)
    fig.savefig(os.path.join(OUT, "csi_amp.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, m in zip(axs, MODELS):
        S, tc, f, t, fd = data["spec", m]
        Sd = 10 * np.log10(S + 1e-30)
        ax.imshow(Sd.T, aspect="auto", origin="lower", cmap="magma", extent=[tc[0], tc[-1], f[0], f[-1]],
                  vmin=np.percentile(Sd[S > 0], 40), vmax=Sd.max())
        ax.plot(t, fd, "--", color="#7fd4ff", lw=1.3, label="theory: AP→person→Pi")
        ax.axhspan(-3, 3, color="#222", alpha=1.0, lw=0)
        ax.set_title(f"lateral walk, {m}"); ax.set_xlabel("time [s]"); ax.set_ylim(-40, 40)
        ax.legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.85)
    axs[0].set_ylabel("Doppler [Hz]  (±3 Hz masked)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "doppler.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, m in zip(axs, MODELS):
        P, rng_m, t, Lt = data["pdp", m]
        Pd = 20 * np.log10(P + 1e-12)
        ax.imshow(Pd.T, aspect="auto", origin="lower", cmap="magma", extent=[t[0], t[-1], 0, rng_m[-1]],
                  vmin=np.percentile(Pd, 50))
        ax.plot(t, Lt, "--", color="#7fd4ff", lw=1.3, label="theory: AP→person→Pi")
        ax.set_title(f"lateral walk, {m}: change vs empty room"); ax.set_xlabel("time [s]"); ax.set_ylim(0, 25)
        ax.legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", framealpha=0.85)
    axs[0].set_ylabel("path length [m]")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "delay.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
