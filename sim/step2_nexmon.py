"""Step 2 - simulated CSI as Raspberry Pi Nexmon captures, run through Tarang's real pipeline.

Takes the step-1 walks (80 MHz) and an empty-room recording, applies chip impairments
(sim/nexmon_format.py), writes .pcap files byte-compatible with `tcpdump` captures of
nexmon_csi, then reads them back with the same code that reads a real Pi capture and runs the
engine's motion/presence statistics. Also derives 20 and 40 MHz captures.

Checks:
  * round trip: parse(pcap) reproduces the impaired CSI exactly (int16)
  * sanitisation: Tarang's phase sanitiser removes the per-packet phase offset and slope
  * detection: the motion statistic separates "walking" from "empty room" on every bandwidth

Outputs sim/out/step2/*.pcap and summary.json.  Run: python sim/step2_nexmon.py (~1 min)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from nexmon_format import Impairments, impair, used_mask, write_sim_pcap  # noqa: E402
from tarang.dsp.csi import remove_null_subcarriers, sanitize_phase  # noqa: E402
from tarang.engine import link_statistics  # noqa: E402
from tarang.sources.nexmon import iter_pcap_udp, parse_nexmon_payload  # noqa: E402

S1 = os.path.join(HERE, "out", "step1")
OUT = os.path.join(HERE, "out", "step2")
FC = 5.21e9


def subband(H, n):
    """Centre n subcarriers of a 256-subcarrier 80 MHz response (20 MHz -> 64, 40 MHz -> 128)."""
    c = H.shape[1] // 2
    return H[:, c - n // 2: c + n // 2]


def read_back(path):
    pk = [parse_nexmon_payload(p) for _, p in iter_pcap_udp(path)]
    ts = np.array([t for t, _ in iter_pcap_udp(path)])
    return ts - ts[0], np.stack([p.csi for p in pk]), pk[0]


def stats(csi, fs):
    kept, _ = remove_null_subcarriers(csi)
    return link_statistics(np.abs(kept), fs, FC)


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    walks = {}
    for w in ("crossing", "lateral"):
        d = np.load(os.path.join(S1, f"csi_{w}_human3gpp.npz"))
        walks[w] = (d["t"], d["H"].astype(np.complex64))
        empty = d["empty"].astype(np.complex64)
    fs = 1 / np.median(np.diff(walks["lateral"][0]))
    t_empty = np.arange(0, 4.0, 1 / fs)
    walks["empty"] = (t_empty, np.repeat(empty[None], len(t_empty), 0))

    rt_err, san = [], []
    for bw, n in ((80, 256), (40, 128), (20, 64)):
        for name, (t, H) in walks.items():
            Hb = subband(H, n)
            imp = Impairments(seed=hash((name, bw)) % 2**31)
            path = os.path.join(OUT, f"{name}_{bw}MHz.pcap")
            write_sim_pcap(path, Hb, t, imp=imp)
            ts, csi, first = read_back(path)
            ref = impair(Hb, imp)
            rt_err.append(float(np.abs(csi - ref).max()))
            m, p = stats(csi, fs)
            summary[f"{name}_{bw}MHz_motion"] = round(m, 2)
            summary[f"{name}_{bw}MHz_presence"] = round(p, 2)
            if name == "lateral" and bw == 80:
                u = used_mask(n)
                ph_raw = np.angle(csi[:, u] * np.conj(Hb[:, u]))
                d_san = sanitize_phase(csi[:, u]) - sanitize_phase(Hb[:, u])
                ph_san = np.angle(np.exp(1j * d_san))
                san = [float(np.std(np.unwrap(ph_raw, axis=1) - np.unwrap(ph_raw, axis=1).mean(1, keepdims=True))),
                       float(np.std(ph_san - ph_san.mean(1, keepdims=True)))]
                summary["header_check"] = {"channel": first.channel, "bandwidth_mhz": first.bandwidth_hz / 1e6,
                                           "rssi": first.rssi, "chip": hex(first.chip)}
        summary[f"motion_separation_{bw}MHz"] = round(
            min(summary[f"crossing_{bw}MHz_motion"], summary[f"lateral_{bw}MHz_motion"])
            / max(summary[f"empty_{bw}MHz_motion"], 1e-9), 1)
    summary["roundtrip_max_abs_err_int16"] = max(rt_err)
    summary["phase_error_rad_before_sanitize"] = round(san[0], 2)
    summary["phase_error_rad_after_sanitize"] = round(san[1], 3)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
