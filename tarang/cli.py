"""tarang command line.

  tarang serve [--config cfg.yaml] [--sim | --mmfi ROOT | --pcap FILE | --udp] [--pose-model M]
  tarang bench-sim [--seconds 60] [--people 2] [--no-radar]      accuracy vs simulator truth
  tarang make-demo-pcap out.pcap [--seconds 20]                   synthetic Nexmon capture
  tarang prepare-mmfi MMFI_ROOT CACHE_DIR [--envs E01 E04]
  tarang prepare-mmfi-zip CACHE_DIR E01.zip E04.zip              same, straight from the downloaded zips
  tarang train CACHE_DIR --train-envs E01 --test-envs E04 [--model diffusion] [--epochs 30]
  tarang check-pcap FILE                                         summarise a Nexmon capture
  tarang lte-scan FILE.cu8                                       find the LTE cell in an RTL-SDR capture
  tarang serve --lte-file capture.cu8 --lte-freq 881.5e6         cellular CSI from a capture
  tarang serve --lte-live --lte-freq 881.5e6                     cellular CSI live from an RTL-SDR
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import List, Optional

import numpy as np

from .config import SceneConfig, default_config


def _load_cfg(path: Optional[str]) -> SceneConfig:
    return SceneConfig.load(path) if path else default_config()


def cmd_serve(a) -> None:
    import uvicorn
    from .server.app import create_app
    cfg = _load_cfg(a.config)
    if a.sim or a.mmfi or a.pcap or a.udp or a.recording or a.lte_file or a.lte_live:
        cfg.sources = []
    if a.sim:
        cfg.sources.append({"type": "simulator", "people": a.people, "radar": not a.no_radar, "cellular": True})
    if a.mmfi:
        cfg.sources.append({"type": "mmfi", "root": a.mmfi, "envs": a.envs})
    if a.pcap:
        cfg.sources.append({"type": "nexmon_pcap", "path": a.pcap, "link_id": a.link, "loop": True})
    if a.udp:
        cfg.sources.append({"type": "udp", "port": a.udp_port})
    if a.recording:
        cfg.sources.append({"type": "recording", "path": a.recording, "loop": True})
    if a.lte_file or a.lte_live:
        cfg.sources.append({"type": "lte_csi", "sensor_id": a.lte_sensor, "center_freq_hz": a.lte_freq,
                            **({"iq_file": a.lte_file} if a.lte_file else {})})
    if not cfg.sources:
        cfg.sources = [{"type": "simulator", "people": 2}]
    app = create_app(cfg, pose_model=a.pose_model)
    print(f"Tarang on http://{a.host}:{a.port}  sources: {[s['type'] for s in cfg.sources]}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


async def _bench(cfg: SceneConfig, seconds: float, people: int, radar: bool, seed: int) -> dict:
    from .engine import SceneEngine
    from .sources.simulator import SimulatorSource
    src = SimulatorSource(cfg, people=people, radar=radar, cellular=False, realtime=False,
                          duration_s=seconds, seed=seed)
    eng = SceneEngine(cfg)
    errs, n_tracks, pres_ok, br_err, last = [], [], [], [], -1.0
    first_link = cfg.links[0].id
    async for fr in src.frames():
        eng.ingest(fr)
        if getattr(fr, "link_id", None) == first_link and fr.t - last >= 0.1:
            last = fr.t
            st = eng.tick(now=fr.t)
            if fr.t < 10:
                continue
            truth = st.truth_people
            pres_ok.append(st.presence == bool(truth))
            n_tracks.append(len(st.tracks))
            for p in truth:
                d = [np.hypot(t.position[0] - p["position"][0], t.position[1] - p["position"][1]) for t in st.tracks]
                errs.append(min(d) if d else np.nan)
            still = [p["breathing_bpm"] for p in truth if p["still"]]
            if st.vitals.breathing_bpm and still:
                br_err.append(min(abs(st.vitals.breathing_bpm - b) for b in still))
    e = np.array(errs, float)
    found = e[np.isfinite(e)]
    return {"seconds": seconds, "people": people, "radar": radar, "seed": seed,
            "presence_accuracy": float(np.mean(pres_ok)) if pres_ok else None,
            "person_detected_rate": float(np.isfinite(e).mean()) if len(e) else None,
            "position_error_median_m": float(np.median(found)) if len(found) else None,
            "position_error_p90_m": float(np.percentile(found, 90)) if len(found) else None,
            "mean_tracks": float(np.mean(n_tracks)) if n_tracks else None,
            "breathing_abs_error_bpm_median": float(np.median(br_err)) if br_err else None,
            "breathing_estimates": len(br_err),
            "walls_estimated": eng.walls}


def cmd_bench(a) -> None:
    cfg = _load_cfg(a.config)
    res = [asyncio.run(_bench(cfg, a.seconds, a.people, not a.no_radar, s)) for s in range(a.seeds)]
    print(json.dumps(res, indent=2))


def cmd_demo_pcap(a) -> None:
    from .sources.nexmon import build_nexmon_payload, write_pcap
    from .sources.simulator import RoomSimulator
    cfg = default_config()
    sim = RoomSimulator(cfg, n_people=1, seed=a.seed)
    link = cfg.links[0]
    fs = cfg.radio.packet_rate_hz
    payloads = []
    for i in range(int(a.seconds * fs)):
        sim.step_people(1 / fs)
        h = sim.csi_for_link(link, i / fs)[0]
        h = h / np.abs(h).mean() * 600            # int16 scale similar to real captures
        payloads.append((1_700_000_000 + i / fs, build_nexmon_payload(h, seq=i & 0xFFFF)))
    write_pcap(a.out, payloads)
    print(f"wrote {len(payloads)} packets to {a.out} (link {link.id}, simulated content)")


def cmd_check_pcap(a) -> None:
    from .sources.nexmon import iter_pcap_udp, parse_nexmon_payload
    n, bad, macs, grids, ts = 0, 0, {}, {}, []
    for t, pl in iter_pcap_udp(a.file):
        try:
            p = parse_nexmon_payload(pl)
        except ValueError:
            bad += 1
            continue
        n += 1
        ts.append(t)
        macs[p.src_mac] = macs.get(p.src_mac, 0) + 1
        g = f"ch{p.channel} {p.bandwidth_hz / 1e6:.0f} MHz {len(p.csi)} sc"
        grids[g] = grids.get(g, 0) + 1
    rate = (n - 1) / (ts[-1] - ts[0]) if n > 1 and ts[-1] > ts[0] else None
    print(json.dumps({"packets": n, "unparsable": bad, "rate_hz": rate, "transmitters": macs, "grids": grids}, indent=2))


def cmd_lte_scan(a) -> None:
    from .sources.cellular import read_cu8
    from .sources.lte import FRAME, cell_search, extract_channel
    iq = read_cu8(a.file, 0, 8 * FRAME)
    lock = cell_search(iq)
    if lock is None:
        print("no LTE cell found: check the downlink frequency, sample rate (must be 1920000) and gain")
        return
    hs = [h for _, h in extract_channel(iq, lock)]
    snr = float(np.mean(np.abs(np.mean(hs, 0)) ** 2) / max(np.mean(np.var(hs, 0)), 1e-12))
    print(json.dumps({"cell_id": lock.cell_id, "cfo_hz": round(lock.cfo_hz, 1), "pss_metric": round(lock.pss_metric, 3),
                      "slots": len(hs), "channel_snr_db": round(10 * np.log10(snr), 1)}, indent=2))


def cmd_prepare(a) -> None:
    from .ml.data import prepare_mmfi
    for p in prepare_mmfi(a.root, a.cache, envs=a.envs):
        print("wrote", p)


def cmd_prepare_zip(a) -> None:
    from .ml.data import prepare_mmfi_from_zip
    for z in a.zips:
        print("wrote", prepare_mmfi_from_zip(z, a.cache))


def cmd_train(a) -> None:
    import torch
    from .ml.train import train_from_cache
    if a.threads:
        torch.set_num_threads(a.threads)
    train_from_cache(a.cache, a.train_envs, a.test_envs, kind=a.model, epochs=a.epochs, batch=a.batch,
                     lr=a.lr, device=a.device, out=a.out, max_train=a.max_train)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="tarang", description="Tarang: radio-only 3D scene sensing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the server + dashboard")
    s.add_argument("--config")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--sim", action="store_true", help="physics simulator")
    s.add_argument("--people", type=int, default=2)
    s.add_argument("--no-radar", action="store_true")
    s.add_argument("--mmfi", help="MM-Fi root to replay (CSI + ground-truth pose)")
    s.add_argument("--envs", nargs="*", default=None)
    s.add_argument("--pcap", help="Nexmon pcap to replay")
    s.add_argument("--link", default="router-pi3b", help="link id for --pcap")
    s.add_argument("--udp", action="store_true", help="listen for live Pi/ESP32 CSI")
    s.add_argument("--udp-port", type=int, default=5500)
    s.add_argument("--recording", help="replay a .jsonl.gz recording")
    s.add_argument("--pose-model", help="trained pose checkpoint (.pt)")
    s.add_argument("--lte-file", help="RTL-SDR .cu8 capture of an LTE downlink at 1.92 MS/s")
    s.add_argument("--lte-live", action="store_true", help="live LTE cellular CSI from an RTL-SDR")
    s.add_argument("--lte-freq", type=float, default=881.5e6, help="LTE downlink centre frequency (Hz)")
    s.add_argument("--lte-sensor", default="sdr")
    s.set_defaults(fn=cmd_serve)

    b = sub.add_parser("bench-sim", help="score the pipeline against simulator ground truth")
    b.add_argument("--config")
    b.add_argument("--seconds", type=float, default=60)
    b.add_argument("--people", type=int, default=2)
    b.add_argument("--seeds", type=int, default=2)
    b.add_argument("--no-radar", action="store_true")
    b.set_defaults(fn=cmd_bench)

    d = sub.add_parser("make-demo-pcap", help="write a synthetic Nexmon pcap (for testing the reader)")
    d.add_argument("out")
    d.add_argument("--seconds", type=float, default=20)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo_pcap)

    c = sub.add_parser("check-pcap", help="summarise a Nexmon capture")
    c.add_argument("file")
    c.set_defaults(fn=cmd_check_pcap)

    ls = sub.add_parser("lte-scan", help="find the LTE cell in an RTL-SDR capture (.cu8, 1.92 MS/s)")
    ls.add_argument("file")
    ls.set_defaults(fn=cmd_lte_scan)

    p = sub.add_parser("prepare-mmfi", help="convert MM-Fi WiFi + pose to fast .npz caches")
    p.add_argument("root")
    p.add_argument("cache")
    p.add_argument("--envs", nargs="*", default=["E01", "E02", "E03", "E04"])
    p.set_defaults(fn=cmd_prepare)

    pz = sub.add_parser("prepare-mmfi-zip", help="build caches straight from MM-Fi E0x.zip files (no extraction)")
    pz.add_argument("cache")
    pz.add_argument("zips", nargs="+")
    pz.set_defaults(fn=cmd_prepare_zip)

    t = sub.add_parser("train", help="train a WiFi -> 3D pose model")
    t.add_argument("cache")
    t.add_argument("--train-envs", nargs="+", default=["E01"])
    t.add_argument("--test-envs", nargs="+", default=["E04"])
    t.add_argument("--model", choices=["diffusion", "regressor"], default="diffusion")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--device", default="auto")
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--max-train", type=int, default=None)
    t.add_argument("--out", default="models/pose_diffusion.pt")
    t.set_defaults(fn=cmd_train)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
