"""Step 4 - domain-randomised synthetic WiFi-sensing dataset (Sionna RT, 3GPP human target).

Each room is drawn at random:
  size        L 3.5-7.0 m, W 3.0-5.5 m, H 2.5-3.2 m
  materials   walls, floor and ceiling from ITU-R P.2040 types (concrete, brick, plasterboard, ...)
  furniture   0-3 boxes along the walls (wood, chipboard, metal, glass)
  radios      one AP and three receivers mounted near walls, 0.8-2.2 m high, at least 2 m from the
              AP. Receivers 0 and 1 are the two Raspberry Pis of the reference setup; receiver 2
              is the "one more receiver" variant (e.g. an ESP32), evaluated separately
  person      3GPP TR 38.901 "human" sensing target at random free positions and headings, with
              the standard's random RCS draw per sample

Per room the file holds one empty-room response and `positions` responses with a person.
Channel: 5.21 GHz (ch 42), 80 MHz, 256 subcarriers, clean complex H (apply chip impairments
with sim/nexmon_format.py at training time, so every epoch sees fresh noise).

Usage:
  python sim/dataset.py --rooms 40 --positions 120 --out sim/data/v1          # resumable
Each room becomes room_XXXX.npz; dataset.json describes the release.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from room import Box, RoomSpec, SimRoom, wifi_subcarriers  # noqa: E402

FC, BW = 5.21e9, 80
WALLS = ["concrete", "brick", "plasterboard", "wood"]
FLOORS = ["concrete", "marble", "wood"]          # ITU "floorboard" is only defined at 50-100 GHz
CEILINGS = ["plasterboard", "ceiling_board", "concrete"]
FURN = ["wood", "chipboard", "metal", "glass"]
PERSON_HALF = 0.25          # m, keep-out radius for the 3GPP human cuboid (0.5 x 0.5 m)


def random_room(rng: np.random.Generator, n_rx: int = 3) -> RoomSpec:
    L, W, H = rng.uniform(3.5, 7.0), rng.uniform(3.0, 5.5), rng.uniform(2.5, 3.2)
    mats = {"wall": ("itu", str(rng.choice(WALLS))), "floor": ("itu", str(rng.choice(FLOORS))),
            "ceiling": ("itu", str(rng.choice(CEILINGS)))}
    for m in FURN:
        mats[m] = ("itu", m)
    furniture = []
    for i in range(rng.integers(0, 4)):
        hx, hy, hz = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.5), rng.uniform(0.2, 1.0)
        side = rng.integers(4)
        if side < 2:     # against an x-wall
            cx = hx + 0.05 if side == 0 else L - hx - 0.05
            cy = rng.uniform(hy + 0.05, W - hy - 0.05)
        else:
            hx, hy = hy, hx
            cy = hy + 0.05 if side == 2 else W - hy - 0.05
            cx = rng.uniform(hx + 0.05, L - hx - 0.05)
        furniture.append(Box(f"f{i}", (cx, cy, hz), (hx, hy, hz), str(rng.choice(FURN))))

    def wall_point():
        side = rng.integers(4)
        z = rng.uniform(0.8, 2.2)
        if side == 0:
            return (0.2, rng.uniform(0.3, W - 0.3), z)
        if side == 1:
            return (L - 0.2, rng.uniform(0.3, W - 0.3), z)
        if side == 2:
            return (rng.uniform(0.3, L - 0.3), 0.2, z)
        return (rng.uniform(0.3, L - 0.3), W - 0.2, z)

    def inside_furniture(p, margin=0.1):
        return any(all(abs(p[i] - b.centre[i]) < b.half[i] + margin for i in range(3)) for b in furniture)

    tx = wall_point()
    while inside_furniture(tx):
        tx = wall_point()
    rx = []
    while len(rx) < n_rx:
        p = wall_point()
        if inside_furniture(p):
            continue
        if np.linalg.norm(np.subtract(p[:2], tx[:2])) >= 2.0 and all(
                np.linalg.norm(np.subtract(p[:2], q[:2])) >= 1.0 for q in rx):
            rx.append(p)
    return RoomSpec(size=(L, W, H), materials=mats, furniture=furniture, tx=tx, rx=rx)


def free_positions(spec: RoomSpec, n: int, rng: np.random.Generator) -> np.ndarray:
    L, W, _ = spec.size
    out = []
    radios = [spec.tx] + list(spec.rx)
    while len(out) < n:
        x, y = rng.uniform(0.35, L - 0.35), rng.uniform(0.35, W - 0.35)
        if any(abs(x - b.centre[0]) < b.half[0] + PERSON_HALF and abs(y - b.centre[1]) < b.half[1] + PERSON_HALF
               for b in spec.furniture):
            continue
        if any(np.hypot(x - r[0], y - r[1]) < 0.45 for r in radios):
            continue
        out.append((x, y))
    return np.array(out)


def spec_to_dict(spec: RoomSpec) -> dict:
    return {"size": list(spec.size), "materials": {k: v[1] for k, v in spec.materials.items()},
            "furniture": [{"centre": list(b.centre), "half": list(b.half), "material": b.material}
                          for b in spec.furniture],
            "tx": list(spec.tx), "rx": [list(r) for r in spec.rx]}


def make_room(idx: int, positions: int, out: str, seed: int, n_rx: int = 3) -> str:
    path = os.path.join(out, f"room_{idx:04d}.npz")
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(seed * 100_003 + idx)
    spec = random_room(rng, n_rx)
    freqs = wifi_subcarriers(BW, FC)
    empty = SimRoom(spec, person=None, frequency=FC, samples=100_000).cfr(freqs)
    if np.any(np.abs(empty).sum(1) == 0):        # a radio enclosed by geometry receives nothing
        raise RuntimeError(f"room {idx}: a receiver has no propagation path; check radio placement")
    pos = free_positions(spec, positions, rng)
    yaw = rng.uniform(-np.pi, np.pi, positions)
    room = SimRoom(spec, person="human3gpp", frequency=FC, start_xy=tuple(pos[0]), yaw=float(yaw[0]),
                   samples=100_000, rcs_samples=50_000, random_rcs=True)
    H = np.empty((positions, len(spec.rx), len(freqs)), np.complex64)
    for i in range(positions):
        room.seed = int(rng.integers(1, 2**31 - 1))       # fresh 3GPP RCS draw per sample
        room.set_person(float(pos[i, 0]), float(pos[i, 1]), float(yaw[i]))
        H[i] = room.cfr(freqs)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, H=H, empty=empty.astype(np.complex64), pos=pos.astype(np.float32),
                        yaw=yaw.astype(np.float32), freqs=freqs, spec=json.dumps(spec_to_dict(spec)))
    os.replace(tmp, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", type=int, default=40)
    ap.add_argument("--positions", type=int, default=150)
    ap.add_argument("--receivers", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "data", "v1"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {"name": "tarang-sionna-v1", "simulator": "Sionna RT 2.2 (CPU, LLVM)",
            "person_model": "3GPP TR 38.901 Rel-19 human sensing target (random RCS per sample)",
            "carrier_hz": FC, "bandwidth_mhz": BW, "subcarriers": 256, "links": a.receivers,
            "rooms": a.rooms, "positions_per_room": a.positions, "seed": a.seed,
            "max_depth": 3, "license": "CC BY 4.0"}
    with open(os.path.join(a.out, "dataset.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    t0 = time.time()
    for i in range(a.rooms):
        make_room(i, a.positions, a.out, a.seed, a.receivers)
        print(f"room {i + 1}/{a.rooms} done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
