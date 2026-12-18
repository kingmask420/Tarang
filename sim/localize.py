"""Room-independent localisation from Nexmon-style CSI: alignment, echo extraction, back-projection.

Works on what a real deployment has:
  * impaired CSI packets from each receiver (random per-packet gain, phase and timing offset)
  * an empty-room calibration recorded once at install time
  * the positions of the AP and receivers (measured with a tape) and the room outline

Pipeline per link:
  1. align  : fit each packet to the empty-room reference (gain, common phase, timing slope)
  2. diff   : D(k) = aligned packet - reference      -> what the person changed
  3. delay  : |IFFT(D)| over excess path length relative to the direct AP-receiver path
  4. back-projection: for every grid point p, the AP -> p -> receiver echo has excess length
     |tx-p| + |p-rx| - |tx-rx|; sum each link's delay profile at that length -> a likelihood map
"""
from __future__ import annotations

import numpy as np

C = 299_792_458.0
DF = 312.5e3


def align(pkt: np.ndarray, ref: np.ndarray, used: np.ndarray, n_grid: int = 401,
          max_shift: float = 3.0, return_params: bool = False):
    """Remove a packet's gain, common phase and timing slope relative to `ref`.
    pkt, ref: (N,) complex in natural subcarrier order. Returns the aligned packet (and, with
    return_params, a function applying the same correction to another vector)."""
    N = len(pkt)
    k = np.arange(-N // 2, N // 2)[used]
    x, r = pkt[used], ref[used]
    cross = x * np.conj(r)
    d = np.linspace(-max_shift, max_shift, n_grid)
    score = np.abs(np.exp(-2j * np.pi * np.outer(d, k) / N) @ cross)
    d0 = d[score.argmax()]
    rot = np.exp(-2j * np.pi * np.arange(-N // 2, N // 2) * d0 / N)
    xr = pkt * rot
    c = np.vdot(r, xr[used]) / max(np.vdot(r, r).real, 1e-30)        # complex gain (LS)
    c = c if abs(c) > 0 else 1.0
    if return_params:
        return xr / c, (lambda v: v * rot / c)
    return xr / c


def calibrate(empty_pkts: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Average many empty-room packets into one reference (aligned to the first)."""
    ref = empty_pkts[0]
    acc = np.zeros_like(ref)
    for p in empty_pkts:
        acc += align(p, ref, used)
    return acc / len(empty_pkts)


def delay_profile(diff: np.ndarray, used: np.ndarray, n_fft: int = 2048, max_len_m: float = 20.0):
    """|IFFT| of the change, as a function of excess path length [m] relative to the
    reference's strongest (direct) path. Returns (lengths_m, profile)."""
    N = len(diff)
    w = np.zeros(N)
    w[used] = np.hanning(used.sum())
    # Natural subcarrier order (-N/2..N/2-1) zero-padded at the end: the order only multiplies the
    # result by a phase ramp, so |h| is correct. (ifftshift-then-pad would be wrong: padding an
    # FFT-ordered array treats the negative subcarriers as high positive ones.)
    h = np.fft.ifft(diff * w, n=n_fft)
    lengths = np.arange(n_fft) / (n_fft * DF) * C
    keep = lengths <= max_len_m
    return lengths[keep], np.abs(h[keep])


def direct_offset(ref: np.ndarray, used: np.ndarray, n_fft: int = 2048) -> float:
    """Path length [m] at which the reference's strongest tap sits (its timing origin)."""
    L, p = delay_profile(ref, used, n_fft, max_len_m=1e9)
    return float(L[np.argmax(p)])


def grid(room_lw, step=0.1, margin=0.25):
    xs = np.arange(margin, room_lw[0] - margin + 1e-9, step)
    ys = np.arange(margin, room_lw[1] - margin + 1e-9, step)
    return xs, ys


def leading_edge(L, prof, offset, frac=0.5, keep_m=1.9, decay_m=2.0):
    """Emphasise the earliest strong change (the direct AP -> person -> receiver echo); wall-bounced
    echoes of the person arrive later. Keeps the profile up to `keep_m` after the first sample
    above `frac` of the maximum (at or after the direct path), then decays it exponentially."""
    p = prof / max(prof.max(), 1e-30)
    after = L >= offset - 1.0
    idx = np.where(after & (p >= frac))[0]
    if len(idx) == 0:
        return prof
    L0 = L[idx[0]] + keep_m
    w = np.where(L <= L0, 1.0, np.exp(-(L - L0) / decay_m))
    return prof * w


def echo_length(L, prof, offset, frac=0.5):
    """Path length of the earliest strong change: first local maximum at/after the direct path
    whose height is >= frac x the global maximum, refined by parabolic interpolation."""
    p = prof / max(prof.max(), 1e-30)
    start = np.searchsorted(L, offset - 1.0)
    for i in range(max(start, 1), len(p) - 1):
        if p[i] >= frac and p[i] >= p[i - 1] and p[i] >= p[i + 1]:
            a, b, c = p[i - 1], p[i], p[i + 1]
            den = a - 2 * b + c
            shift = 0.5 * (a - c) / den if den != 0 else 0.0
            return float(L[i] + shift * (L[1] - L[0]))
    return float(L[np.argmax(p)])


def backproject(profiles, tx, rxs, room_lw, offsets, step=0.1, h=1.1, early=True, sharp=True, sigma=0.35):
    """profiles: list of (lengths_m, profile) per link, measured relative to each reference's
    strongest tap (which sits at `offsets[i]` metres beyond the true direct path; usually ~0).
    Returns (xs, ys, map[ny, nx]) summing each link's normalised profile at the predicted excess
    echo length."""
    xs, ys = grid(room_lw, step)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y, np.full_like(X, h)], -1)
    out = np.zeros_like(X)
    tx = np.asarray(tx, float)
    for (L, prof), rx, off in zip(profiles, rxs, offsets):
        rx = np.asarray(rx, float)
        excess = np.linalg.norm(P - tx, axis=-1) + np.linalg.norm(P - rx, axis=-1) - np.linalg.norm(tx - rx)
        if sharp:          # thin ellipse around the estimated echo length
            Lh = echo_length(L, prof, off) - off
            v = np.exp(-0.5 * ((excess - Lh) / sigma) ** 2)
        else:              # whole (broad) delay profile
            if early:
                prof = leading_edge(L, prof, off)
            v = np.interp(excess + off, L, prof / max(prof.max(), 1e-30), right=0.0)
        out += v
    return xs, ys, out


def argmax_xy(xs, ys, m):
    i = np.unravel_index(np.argmax(m), m.shape)
    return np.array([xs[i[1]], ys[i[0]]])


# --------------------------------------------------------------------------- power-domain (alignment-free)

def norm_power(pkts: np.ndarray, used: np.ndarray) -> np.ndarray:
    """|H|^2 per packet normalised to unit mean over the used subcarriers (removes AGC).
    Phase and timing offsets of the chip do not affect it at all."""
    p = np.abs(np.atleast_2d(pkts)) ** 2
    return p / p[:, used].mean(1, keepdims=True)


def excess_profile(pkts: np.ndarray, ref_power: np.ndarray, used: np.ndarray, n_fft: int = 2048,
                   max_len_m: float = 20.0):
    """Alignment-free echo profile. With a dominant direct path H0 and the person's echo D,
    |H0 + D|^2 - |H0|^2 ~ 2 Re(H0* D), whose transform over subcarriers peaks at the echo's
    *excess* path length relative to the direct path - exactly what back-projection needs.
    Returns (excess_lengths_m, profile)."""
    dp = norm_power(pkts, used).mean(0) - ref_power
    x = np.zeros(len(dp))
    x[used] = (dp[used] - dp[used].mean()) * np.hanning(used.sum())
    h = np.fft.ifft(x, n=n_fft)
    lengths = np.arange(n_fft) / (n_fft * DF) * C
    keep = lengths <= max_len_m
    return lengths[keep], np.abs(h[keep])


# --------------------------------------------------------------------------- joint echo fit

def stack_group(pkts: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Average a group of packets after aligning them to each other (all contain the same
    person, so this step is unbiased); the common gain/phase/timing is left for echo_fit."""
    first = pkts[0]
    return np.mean([align(p, first, used) for p in pkts], axis=0)


def atom_fit(x: np.ndarray, ref: np.ndarray, used: np.ndarray, atoms: np.ndarray,
             max_shift: float = 2.0, shift_step: float = 0.05, fine_step: float = 0.002) -> np.ndarray:
    """Calibration-aware matching. Model per packet (group average) x:

        x(k) = e^{j 2 pi k d / N} [ c1 ref(k) + c2 atom_j(k) ]

    with unknown timing d and complex gains c1 (gain/phase/shadowing) and c2. For each candidate
    atom j (a predicted change: one echo, or a digital twin's prediction for one position) the
    score is the fraction of the ref-only residual that the atom explains, at the timing with the
    smallest total residual (coarse then fine grid; a strong static channel misaligned by 0.02
    samples leaves a residual larger than a typical body echo). atoms: (n_atoms, N) complex."""
    N = len(x)
    k = np.arange(-N // 2, N // 2)[used]
    xu, ru = x[used], ref[used]
    A = atoms[:, used]
    rr = np.vdot(ru, ru).real
    Ao = A - (A @ ru.conj() / rr)[:, None] * ru[None]                   # orthogonal to ref
    an = np.einsum("ek,ek->e", Ao, Ao.conj()).real + 1e-30

    def evaluate(ds):
        X = xu[None, :] * np.exp(-2j * np.pi * np.outer(ds, k) / N)
        a = X @ ru.conj() / rr
        R0 = X - a[:, None] * ru[None]
        gain = np.abs(R0.conj() @ Ao.T) ** 2 / an[None]                 # (nd, n_atoms)
        r0 = np.einsum("dk,dk->d", R0, R0.conj()).real[:, None] + 1e-30
        return gain, r0

    ds = np.arange(-max_shift, max_shift + 1e-9, shift_step)
    gain, r0 = evaluate(ds)
    d0 = ds[np.argmin((r0 - gain).min(1))]
    ds = np.arange(d0 - 1.5 * shift_step, d0 + 1.5 * shift_step + 1e-9, fine_step)
    gain, r0 = evaluate(ds)
    b = np.argmin((r0 - gain).min(1))
    return gain[b] / r0[b, 0]


def echo_fit(x: np.ndarray, ref: np.ndarray, used: np.ndarray, offset: float,
             max_excess_m: float = 15.0, step_m: float = 0.1, **kw):
    """atom_fit with single-echo atoms: likelihood over the echo's excess path length e,
    for an echo at offset + e metres (offset = the reference's direct-path tap).
    Returns (excess_m, score)."""
    N = len(x)
    ex = np.arange(0.0, max_excess_m + 1e-9, step_m)
    kk = np.arange(-N // 2, N // 2)
    atoms = np.exp(-2j * np.pi * np.outer(offset + ex, kk) * DF / C)
    return ex, atom_fit(x, ref, used, atoms, **kw)
