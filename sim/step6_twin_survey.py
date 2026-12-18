"""Step 6 - inverse modelling with the digital twin: a *simulated* site survey.

WiFi fingerprinting needs a site survey: someone stands on dozens of marked spots while CSI is
recorded. Here the survey is done in the room's Sionna twin instead: for every point of a 0.2 m
grid the twin predicts how a person there changes each link's channel, D_sim(p) = H(p) - H(empty).
A measurement is localised by the grid point whose predicted change best explains it. The
comparison accounts for what a commodity chip hides: for each grid point it fits
packet = timing x (gain x empty-room reference + amount x predicted change) by least squares
(localize.atom_fit) and scores the fraction of the signal the prediction explains, summed over
links. Fitting the gain also absorbs the part of the change that looks like the static channel,
consistently for the measurement and the prediction.

Why not gradients? Sionna RT 2.2's radar-cross-section solver (used for the 3GPP human target)
does not support automatic differentiation: reverse mode needs a loop-iteration hint inside the
solver and forward mode fails on a symbolic scatter (tested; see docs/NVIDIA_6G.md). The grid
search is gradient-free and parallel, and the twin runs once per room.

Caveat (inverse crime): in simulation the twin is the same simulator that produced the data,
apart from the random 3GPP RCS draw and the chip impairments, so this is an optimistic bound.
The real test is step 3: a twin built from tape measurements against real Pi captures.

Run: python sim/step6_twin_survey.py --rooms 3   (uses the step-5 test rooms; ~3 min per room)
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
from dataset import FC  # noqa: E402
from localize import align, atom_fit, calibrate, stack_group  # noqa: E402
from nexmon_format import Impairments, impair, used_mask  # noqa: E402
from room import Box, RoomSpec, SimRoom, wifi_subcarriers  # noqa: E402
from step5_benchmark import N_CAL, N_PKT, errors, load, split_ids  # noqa: E402

GRID = 0.2


def spec_from_dict(s):
    mats = {k: ("itu", v) for k, v in s["materials"].items()}
    furn = [Box(f"f{i}", tuple(f["centre"]), tuple(f["half"]), f["material"]) for i, f in enumerate(s["furniture"])]
    return RoomSpec(size=tuple(s["size"]), materials=mats, furniture=furn, tx=tuple(s["tx"]),
                    rx=[tuple(r) for r in s["rx"]])


def twin_dictionary(spec, freqs):
    L, W = spec.size[:2]
    xs = np.arange(0.35, L - 0.35 + 1e-9, GRID)
    ys = np.arange(0.35, W - 0.35 + 1e-9, GRID)
    pts = np.array([(x, y) for x in xs for y in ys])
    empty = SimRoom(spec, person=None, frequency=FC, samples=100_000).cfr(freqs)
    room = SimRoom(spec, person="human3gpp", frequency=FC, start_xy=tuple(pts[0]), samples=100_000,
                   rcs_samples=50_000, random_rcs=False)
    D = np.empty((len(pts), len(spec.rx), len(freqs)), np.complex64)
    for i, (x, y) in enumerate(pts):
        room.set_person(float(x), float(y), 0.0)
        D[i] = room.cfr(freqs) - empty
    return pts, D, empty


def match(xbar, refs, atoms, pts, used, topk=3):
    """xbar: per link, the averaged packet group; refs: per link calibrated reference;
    atoms: per link (n_pts, N) twin predictions mapped into the reference frame."""
    score = np.zeros(len(pts))
    for l in range(len(refs)):
        score += atom_fit(xbar[l], refs[l], used, atoms[l])
    best = np.argsort(score)[-topk:]
    w = score[best] - score[best].min() + 1e-9
    return (pts[best] * w[:, None]).sum(0) / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "v1"))
    ap.add_argument("--links", default="0,1")
    ap.add_argument("--rooms", type=int, default=3)
    a = ap.parse_args()
    links = [int(x) for x in a.links.split(",")]
    rooms = load(a.data, links)
    ids = sorted(split_ids(len(rooms))[0])[: a.rooms]              # same test rooms as step 5
    freqs = wifi_subcarriers(80, FC)
    used = used_mask(len(freqs))
    est, truth, per_room = [], [], {}
    for rid in ids:
        room = rooms[rid]
        spec = spec_from_dict(room["spec"])
        t0 = time.time()
        cache = os.path.join(HERE, "out", "step6", f"twin_room{rid:04d}_{len(links)}rx.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            pts, D, empty_twin = z["pts"], z["D"], z["empty"]
        else:
            pts, D, empty_twin = twin_dictionary(spec, freqs)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez_compressed(cache, pts=pts, D=D, empty=empty_twin)
        tdict = time.time() - t0
        n_links = room["H"].shape[1]
        seed0 = 10_000 * (rid + 1)                                  # same impairment seeds as step 5
        refs, atoms = [], []
        for l in range(n_links):
            cal = impair(np.repeat(room["empty"][l][None], N_CAL, 0), Impairments(seed=seed0 + 7 * l))
            refs.append(calibrate(cal.astype(np.complex128), used))
            # map the twin's predictions into the calibrated reference's frame (the chip's gain,
            # phase and timing of the calibration): align the twin's empty room to the reference
            _, f = align(empty_twin[l].astype(np.complex128), refs[-1], used, return_params=True)
            atoms.append(np.stack([f(D[j, l].astype(np.complex128)) for j in range(len(pts))]))
        r_est = []
        for i in range(len(room["pos"])):
            xbar = []
            for l in range(n_links):
                pk = impair(np.repeat(room["H"][i, l][None], N_PKT, 0),
                            Impairments(seed=seed0 + 1000 + 97 * i + 31 * l)).astype(np.complex128)
                xbar.append(stack_group(pk, used))
            r_est.append(match(xbar, refs, atoms, pts, used))
        r_est = np.array(r_est)
        est.append(r_est); truth.append(room["pos"])
        per_room[int(rid)] = dict(errors(r_est, room["pos"]), grid_points=len(pts),
                                  twin_minutes=round(tdict / 60, 1))
        print(f"room {rid}: {per_room[int(rid)]}", flush=True)
    res = {"method": "twin dictionary (0.2 m grid), calibration-aware least-squares match (atom_fit)",
           "rooms": [int(r) for r in ids], "overall": errors(np.concatenate(est), np.concatenate(truth)),
           "per_room": per_room}
    res["links"] = links
    out = os.path.join(HERE, "out", "step6", f"links_{len(links)}")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
