"""Record every incoming frame to a gzip JSON-lines file and replay it later.

One line per frame: {"k": kind, "t": ..., ...}; complex arrays are stored as base64 complex64.
"""
from __future__ import annotations

import asyncio
import base64
import gzip
import json
import time
from typing import Any, AsyncIterator, Dict, Optional

import numpy as np

from .sources.base import Frame, Source
from .types import CellularFrame, CsiFrame, PoseFrame, RadarFrame


def _enc(a: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    return {"d": str(a.dtype), "s": list(a.shape), "b": base64.b64encode(a.tobytes()).decode()}


def _dec(o: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    if o is None:
        return None
    return np.frombuffer(base64.b64decode(o["b"]), dtype=o["d"]).reshape(o["s"]).copy()


def frame_to_dict(f: Frame) -> Dict[str, Any]:
    if isinstance(f, CsiFrame):
        meta = {k: v for k, v in f.meta.items() if k != "truth"}
        return {"k": "csi", "t": f.t, "link": f.link_id, "csi": _enc(f.csi.astype(np.complex64)),
                "fc": f.center_freq_hz, "bw": f.bandwidth_hz, "rssi": f.rssi_dbm, "seq": f.seq,
                "src": f.source, "prov": f.provenance, "meta": meta,
                **({"truth": f.meta["truth"]} if "truth" in f.meta else {})}
    if isinstance(f, RadarFrame):
        return {"k": "radar", "t": f.t, "sid": f.sensor_id, "pts": _enc(f.points.astype(np.float32)),
                "snr": _enc(f.snr_db), "fn": f.frame_number, "src": f.source, "prov": f.provenance}
    if isinstance(f, CellularFrame):
        return {"k": "cell", "t": f.t, "sid": f.sensor_id, "fc": f.center_freq_hz, "fs": f.sample_rate_hz,
                "p": f.power_dbfs, "dh": _enc(f.doppler_hz), "dp": _enc(f.doppler_power_db),
                "src": f.source, "prov": f.provenance}
    if isinstance(f, PoseFrame):
        return {"k": "pose", "t": f.t, "j": _enc(f.joints), "gt": _enc(f.ground_truth), "m": f.model,
                "prov": f.provenance}
    raise TypeError(type(f))


def dict_to_frame(d: Dict[str, Any], provenance: Optional[str] = None) -> Frame:
    k = d["k"]
    prov = provenance or d.get("prov", "replay")
    if k == "csi":
        meta = dict(d.get("meta") or {})
        if "truth" in d:
            meta["truth"] = d["truth"]
        return CsiFrame(t=d["t"], link_id=d["link"], csi=_dec(d["csi"]), center_freq_hz=d["fc"],
                        bandwidth_hz=d["bw"], rssi_dbm=d.get("rssi"), seq=d.get("seq"),
                        source=d.get("src", "recording"), provenance=prov, meta=meta)
    if k == "radar":
        return RadarFrame(t=d["t"], sensor_id=d["sid"], points=_dec(d["pts"]), snr_db=_dec(d.get("snr")),
                          frame_number=d.get("fn"), source=d.get("src", "recording"), provenance=prov)
    if k == "cell":
        return CellularFrame(t=d["t"], sensor_id=d["sid"], center_freq_hz=d["fc"], sample_rate_hz=d["fs"],
                             power_dbfs=d["p"], doppler_hz=_dec(d.get("dh")), doppler_power_db=_dec(d.get("dp")),
                             source=d.get("src", "recording"), provenance=prov)
    if k == "pose":
        gt = _dec(d.get("gt"))
        return PoseFrame(t=d["t"], joints=_dec(d["j"]), ground_truth=gt, model=d.get("m", "none"),
                         provenance=prov)
    raise ValueError(k)


class Recorder:
    def __init__(self, path: str):
        self.path = path
        self.fh = gzip.open(path, "wt", encoding="utf-8")
        self.n = 0
        self.started = time.time()

    def write(self, f: Frame) -> None:
        self.fh.write(json.dumps(frame_to_dict(f)) + "\n")
        self.n += 1

    def close(self) -> Dict[str, Any]:
        self.fh.close()
        return {"path": self.path, "frames": self.n, "seconds": round(time.time() - self.started, 1)}


class RecordingSource(Source):
    """Replays a recording. Frames keep their original provenance tag unless it was 'live',
    which becomes 'replay' (a replayed measurement is still a measurement, not a simulation)."""
    kind = "recording"
    provenance = "replay"

    def __init__(self, path: str, realtime: bool = True, loop: bool = False, name: str | None = None, **_):
        super().__init__(name or f"rec:{path}")
        self.path, self.realtime, self.loop = path, realtime, loop

    async def frames(self) -> AsyncIterator[Frame]:
        while True:
            wall0 = time.monotonic()
            t_first = None
            with gzip.open(self.path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if self.stopped:
                        return
                    d = json.loads(line)
                    prov = d.get("prov")
                    f = dict_to_frame(d, "replay" if prov == "live" else prov)
                    t_first = f.t if t_first is None else t_first
                    if self.realtime:
                        lag = wall0 + (f.t - t_first) - time.monotonic()
                        if lag > 0:
                            await asyncio.sleep(lag)
                    elif self.frames_out % 200 == 0:
                        await asyncio.sleep(0)
                    self.frames_out += 1
                    yield f
            if not self.loop:
                return
