"""Step 3 - record a labelled real capture with the Raspberry Pis, and compare it with the
simulated twin of the same room. Protocol: docs/SIM2REAL_PROTOCOL.md.

  record    run on the laptop while the Pis stream CSI (tools/pi/nexmon_agent.py --server <laptop>)
            python sim/real_capture.py record --session sessions/livingroom --setup setup.json
            Walks you through: empty room, then stand on each taped spot. Saves session.json/.npz.

  evaluate  localisation + presence on the capture, and the same numbers on its Sionna twin
            python sim/real_capture.py evaluate --session sessions/livingroom [--model sim/out/step5/bp_cnn.pt]

  demo      builds a session from the simulator (no hardware) to test the whole chain
            python sim/real_capture.py demo --session /tmp/demo_session

setup.json (measured with a tape; origin = a room corner, x along the longer wall, metres):
  {"room": {"size": [L, W, H], "walls": "concrete", "floor": "marble", "ceiling": "plasterboard",
            "furniture": [{"centre": [x, y, z], "half": [hx, hy, hz], "material": "wood"}]},
   "channel": 42, "bandwidth_mhz": 80,
   "tx": {"name": "airtel-ont", "position": [x, y, z], "mac": "optional, filters other senders"},
   "rx": [{"node": "pi3b", "position": [x, y, z]}, {"node": "pi5", "position": [x, y, z]}],
   "spots": [[x, y], [x, y], ...],
   "empty_seconds": 60, "spot_seconds": 15}
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from localize import align, argmax_xy, backproject, calibrate, delay_profile, direct_offset, echo_fit, stack_group  # noqa: E402
from nexmon_format import Impairments, impair, used_mask  # noqa: E402
from tarang.sources.nexmon import RFS1_MAGIC, parse_nexmon_payload, unwrap_rfs1, valid_node_id  # noqa: E402

N_PKT = 5


# ----------------------------------------------------------------------------- record

class Receiver:
    """Collects nexmon CSI datagrams (RFS1-wrapped from the Pi agent, or raw) with laptop time."""

    def __init__(self, port=5500, tx_mac=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)
        self.tx_mac = tx_mac.lower() if tx_mac else None
        self.data = {}                          # node -> list of (t, csi)
        self.errors = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            try:
                raw, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            t = time.time()
            try:
                if raw[:4] == RFS1_MAGIC:
                    node, _, payload = unwrap_rfs1(raw)
                    if not valid_node_id(node):
                        raise ValueError("bad node id")
                else:
                    node, payload = addr[0], raw
                pkt = parse_nexmon_payload(payload)
                if self.tx_mac and pkt.src_mac != self.tx_mac:
                    continue
                self.data.setdefault(node, []).append((t, pkt.csi.copy()))
            except (ValueError, struct.error, IndexError):
                self.errors += 1

    def counts(self):
        return {k: len(v) for k, v in self.data.items()}

    def stop(self):
        self.running = False
        self.thread.join()
        self.sock.close()


def record(session, setup_path, port=5500):
    setup = json.load(open(setup_path))
    os.makedirs(session, exist_ok=True)
    rx = Receiver(port, setup["tx"].get("mac"))
    print("Listening for CSI on UDP", port, "- start nexmon_agent.py on each Pi now.")
    nodes = [r["node"] for r in setup["rx"]]
    while True:
        time.sleep(2)
        c = rx.counts()
        print("  packets so far:", c, "errors:", rx.errors)
        if all(c.get(n, 0) > 50 for n in nodes):
            break
    segs = []

    def capture(label, seconds, **kw):
        t0 = time.time()
        while time.time() - t0 < seconds:
            time.sleep(1)
            print(f"\r  {label}: {time.time() - t0:4.0f}/{seconds} s  {rx.counts()}", end="", flush=True)
        print()
        segs.append(dict(label=label, t0=t0, t1=time.time(), **kw))

    input(f"\nEMPTY ROOM: everyone leaves the room. Press Enter, then leave within 10 s ...")
    time.sleep(10)
    capture("empty", setup.get("empty_seconds", 60))
    for i, (x, y) in enumerate(setup["spots"]):
        input(f"\nSPOT {i + 1}/{len(setup['spots'])}: stand still on the tape at x={x} y={y}. Press Enter ...")
        capture("spot", setup.get("spot_seconds", 15), x=float(x), y=float(y), spot=i)
    rx.stop()
    save_session(session, setup, rx.data, segs)
    print("Saved", session)


def save_session(session, setup, data, segs):
    arrays = {}
    for node, items in data.items():
        arrays[f"{node}__t"] = np.array([t for t, _ in items])
        arrays[f"{node}__csi"] = np.stack([c for _, c in items]).astype(np.complex64)
    np.savez_compressed(os.path.join(session, "session.npz"), **arrays)
    json.dump(dict(setup, segments=segs, recorded=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(session, "session.json"), "w"), indent=2)


# ----------------------------------------------------------------------------- evaluate

def load_session(session):
    meta = json.load(open(os.path.join(session, "session.json")))
    z = np.load(os.path.join(session, "session.npz"))
    data = {r["node"]: (z[f"{r['node']}__t"], z[f"{r['node']}__csi"]) for r in meta["rx"]}
    return meta, data


def segment(t, csi, seg):
    m = (t >= seg["t0"]) & (t <= seg["t1"])
    return csi[m]


def pipeline(meta, packets_by_node, model=None):
    """packets_by_node: {node: {"empty": (P, N), "spots": [(P_i, N), ...]}} -> metrics dict."""
    nodes = [r["node"] for r in meta["rx"]]
    rx_pos = [r["position"] for r in meta["rx"]]
    tx_pos = meta["tx"]["position"]
    L, W = meta["room"]["size"][:2]
    N = packets_by_node[nodes[0]]["empty"].shape[1]
    used = used_mask(N)
    refs, offs = {}, {}
    for n in nodes:
        e = packets_by_node[n]["empty"].astype(np.complex128)
        refs[n] = calibrate(e[: 500], used)
        offs[n] = direct_offset(refs[n], used)

    def groups(arr):
        return [arr[i:i + N_PKT] for i in range(0, len(arr) - N_PKT + 1, N_PKT)]

    def feats(groups_by_node, need_profiles=True):
        profs, stat = [], 0.0
        for n in nodes:
            xb = stack_group(groups_by_node[n].astype(np.complex128), used)
            diff = align(xb, refs[n], used) - refs[n]
            stat += np.linalg.norm(diff[used]) / np.linalg.norm(refs[n][used])
            if need_profiles:
                profs.append(echo_fit(xb, refs[n], used, offs[n]))      # same method as step 5
        return profs, stat / len(nodes)

    est, truth, stats, maps = [], [], [], []
    for si, spot in enumerate(meta["spots_used"]):
        g_nodes = {n: groups(packets_by_node[n]["spots"][si]) for n in nodes}
        k = min(len(v) for v in g_nodes.values())
        for j in range(k):
            profs, s = feats({n: g_nodes[n][j] for n in nodes})
            xs, ys, m = backproject(profs, tx_pos, rx_pos, (L, W), [0.0] * len(nodes), sharp=True, early=False)
            est.append(argmax_xy(xs, ys, m)); truth.append(spot); stats.append(s)
            if model is not None:
                from step5_benchmark import resample_map
                maps.append(resample_map(m, xs, ys, (L, W), tx_pos, rx_pos))
    empty_stats = []
    held_out = {n: groups(packets_by_node[n]["empty"][500:]) for n in nodes}   # not used in calibration
    for j in range(min(len(v) for v in held_out.values())):
        empty_stats.append(feats({n: held_out[n][j] for n in nodes}, need_profiles=False)[1])
    from step5_benchmark import auc, errors
    est, truth = np.array(est), np.array(truth)
    out = {"groups": len(est), "backproject": errors(est, truth),
           "change_stat_median_occupied": round(float(np.median(stats)), 4),
           "change_stat_median_empty": round(float(np.median(empty_stats)), 4) if empty_stats else None}
    if empty_stats:
        out["presence_auc"] = round(auc(np.array(empty_stats), np.array(stats)), 4)
    if model is not None:
        import torch
        from step5_benchmark import make_net
        net = make_net()
        net.load_state_dict(torch.load(model, weights_only=True))
        net.eval()
        with torch.no_grad():
            p = net(torch.tensor(np.stack(maps))).numpy() * np.array([L, W])
        out["bp_cnn"] = errors(p, truth)
    prof_empty = {n: delay_profile(refs[n], used, max_len_m=40.0)[1] for n in nodes}
    return out, prof_empty


def real_packets(meta, data):
    out = {}
    spots = [s for s in meta["segments"] if s["label"] == "spot"]
    meta["spots_used"] = [[s["x"], s["y"]] for s in spots]
    for n, (t, csi) in data.items():
        empty = np.concatenate([segment(t, csi, s) for s in meta["segments"] if s["label"] == "empty"])
        out[n] = {"empty": empty, "spots": [segment(t, csi, s) for s in spots]}
    return out


def twin_spec(meta):
    from room import Box, RoomSpec
    r = meta["room"]
    mats = {"wall": ("itu", r.get("walls", "concrete")), "floor": ("itu", r.get("floor", "concrete")),
            "ceiling": ("itu", r.get("ceiling", "plasterboard"))}
    furn = []
    for i, f in enumerate(r.get("furniture", [])):
        mats.setdefault(f["material"], ("itu", f["material"]))
        furn.append(Box(f"f{i}", tuple(f["centre"]), tuple(f["half"]), f["material"]))
    return RoomSpec(size=tuple(r["size"]), materials=mats, furniture=furn, tx=tuple(meta["tx"]["position"]),
                    rx=[tuple(x["position"]) for x in meta["rx"]])


def twin_packets(meta, n_empty=600, n_spot=50, seed=0):
    """Simulate the session's room and spots, then pass through the chip model."""
    from room import SimRoom, wifi_subcarriers
    from nexmon_format import BW_TO_N
    spec = twin_spec(meta)
    fc = (5000 + 5 * meta.get("channel", 42)) * 1e6
    freqs = wifi_subcarriers(meta.get("bandwidth_mhz", 80), fc)
    empty = SimRoom(spec, person=None, frequency=fc, samples=100_000).cfr(freqs)
    spots = meta["spots_used"]
    room = SimRoom(spec, person="human3gpp", frequency=fc, start_xy=tuple(spots[0]), samples=100_000,
                   rcs_samples=50_000)
    Hs = []
    for (x, y) in spots:
        room.set_person(float(x), float(y), 0.0)
        Hs.append(room.cfr(freqs))
    out = {}
    for li, r in enumerate(meta["rx"]):
        n = r["node"]
        out[n] = {"empty": impair(np.repeat(empty[li][None], n_empty, 0), Impairments(seed=seed + li)),
                  "spots": [impair(np.repeat(H[li][None], n_spot, 0), Impairments(seed=seed + 100 * (k + 1) + li))
                            for k, H in enumerate(Hs)]}
    return out


def evaluate(session, model=None, twin=True):
    meta, data = load_session(session)
    real = real_packets(meta, data)
    res_real, prof_real = pipeline(meta, real, model)
    report = {"session": session, "real": res_real}
    if twin:
        sim = twin_packets(meta)
        res_sim, prof_sim = pipeline(meta, sim, model)
        report["twin"] = res_sim
        corr = {}
        for n in prof_real:
            a, b = prof_real[n], prof_sim[n]
            a, b = a / a.max(), b / b.max()
            # each calibration carries its own chip timing offset: compare over shifts of +-2 m
            best = max(np.corrcoef(np.roll(a, s)[10:-10], b[10:-10])[0, 1] for s in range(-5, 6))
            corr[n] = round(float(best), 3)
        report["empty_room_delay_profile_corr_real_vs_twin"] = corr
        report["sim_to_real_gap_median_m"] = round(res_real["backproject"]["median_m"] - res_sim["backproject"]["median_m"], 2)
    json.dump(report, open(os.path.join(session, "report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    return report


# ----------------------------------------------------------------------------- demo

def demo(session):
    """A synthetic 'capture' of the step-1 room with two Pis, written in the real session format."""
    from room import RoomSpec
    os.makedirs(session, exist_ok=True)
    spots = [[x, y] for x in (1.0, 2.0, 3.0) for y in (1.0, 2.0, 3.0)]
    spec = RoomSpec(rx=[(4.7, 3.7, 1.0), (4.7, 0.3, 1.2)])
    setup = {"room": {"size": list(spec.size), "walls": "concrete", "floor": "concrete", "ceiling": "plasterboard",
                      "furniture": [{"centre": list(b.centre), "half": list(b.half), "material": b.material}
                                    for b in spec.furniture]},
             "channel": 42, "bandwidth_mhz": 80, "tx": {"name": "sim-ap", "position": list(spec.tx)},
             "rx": [{"node": "pi3b", "position": list(spec.rx[0])}, {"node": "pi5", "position": list(spec.rx[1])}],
             "spots": spots}
    meta = dict(setup, spots_used=spots)
    pk = twin_packets(meta, n_empty=900, n_spot=100, seed=12345)    # different noise than the twin
    t, segs, data = 1_766_000_000.0, [], {n: [] for n in pk}
    dt = 0.01
    def add(label, arrs, **kw):
        nonlocal t
        t0 = t
        for i in range(len(next(iter(arrs.values())))):
            for n, a in arrs.items():
                data[n].append((t, a[i]))
            t += dt
        segs.append(dict(label=label, t0=t0, t1=t - dt, **kw))
    add("empty", {n: v["empty"] for n, v in pk.items()})
    for k, s in enumerate(spots):
        add("spot", {n: v["spots"][k] for n, v in pk.items()}, x=s[0], y=s[1], spot=k)
    save_session(session, setup, data, segs)
    print("demo session written to", session)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["record", "evaluate", "demo"])
    ap.add_argument("--session", required=True)
    ap.add_argument("--setup")
    ap.add_argument("--model")
    ap.add_argument("--port", type=int, default=5500)
    ap.add_argument("--no-twin", action="store_true")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.session, a.setup, a.port)
    elif a.cmd == "evaluate":
        evaluate(a.session, a.model, twin=not a.no_twin)
    else:
        demo(a.session)


if __name__ == "__main__":
    main()
