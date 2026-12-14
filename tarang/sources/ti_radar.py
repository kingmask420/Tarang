"""TI mmWave radar reader: IWR6843 / AWR1843 / xWR68xx with the mmWave SDK 3.x+ out-of-box demo.

Not supported: SDK 1.x/2.x firmware (36-byte header, fixed-point points, e.g. older IWR1443
images) and the People Tracking demo's compressed TLV 1020 point cloud.

Data UART frames:
  magic 02 01 04 03 06 05 08 07
  header (u32 x 8): version, totalPacketLen, platform, frameNumber, timeCpuCycles,
                    numDetectedObj, numTLVs, subFrameNumber
  TLVs: u32 type, u32 length (payload bytes, SDK 3.x), payload
    type 1 = detected points: numDetectedObj x (float x, y, z, doppler)
    type 7 = side info: numDetectedObj x (int16 snr, int16 noise), units of 0.1 dB
Sensor frame: x right, y boresight, z up. Configure the radar by sending a .cfg file to the CLI
UART (115200 baud); data arrives on the data UART (921600 baud).
"""
from __future__ import annotations

import asyncio
import struct
import time
from typing import AsyncIterator, Iterator, List, Optional, Tuple

import numpy as np

from ..types import RadarFrame
from .base import Frame, Source

MAGIC = bytes([2, 1, 4, 3, 6, 5, 8, 7])
_HDR = struct.Struct("<8I")


def parse_frames(buf: bytearray) -> Iterator[Tuple[int, np.ndarray, Optional[np.ndarray]]]:
    """Consume complete frames from `buf` (modified in place). Yields (frame_no, points, snr_db)."""
    while True:
        i = buf.find(MAGIC)
        if i < 0:
            del buf[: max(0, len(buf) - 7)]
            return
        if i > 0:
            del buf[:i]
        if len(buf) < 8 + _HDR.size:
            return
        version, total, platform, frame_no, _, n_obj, n_tlv, _ = _HDR.unpack_from(buf, 8)
        if total < 8 + _HDR.size or total > 1 << 20:
            del buf[:8]
            continue
        if len(buf) < total:
            return
        frame = bytes(buf[:total])
        del buf[:total]
        off = 8 + _HDR.size
        pts = np.zeros((0, 4), np.float32)
        snr = None
        for _ in range(n_tlv):
            if off + 8 > len(frame):
                break
            ttype, tlen = struct.unpack_from("<II", frame, off)
            off += 8
            payload = frame[off: off + tlen]
            off += tlen
            try:
                if ttype == 1 and n_obj:
                    k = min(n_obj, len(payload) // 16)
                    pts = np.frombuffer(payload[: k * 16], dtype="<f4").reshape(-1, 4).copy()
                elif ttype == 7 and n_obj:
                    k = min(n_obj, len(payload) // 4)
                    si = np.frombuffer(payload[: k * 4], dtype="<i2").reshape(-1, 2)
                    snr = si[:, 0].astype(np.float32) * 0.1
            except ValueError:
                continue                     # corrupt TLV: skip it, keep the stream alive
        pts = pts[np.all(np.isfinite(pts), axis=1)] if len(pts) else pts
        if snr is not None and len(snr) != len(pts):
            snr = None
        yield frame_no, pts, snr


def build_frame(points: np.ndarray, frame_no: int = 0, snr_db: Optional[np.ndarray] = None) -> bytes:
    """Encode a TI-style frame (tests / replay)."""
    tlvs = b""
    n = len(points)
    if n:
        tlvs += struct.pack("<II", 1, n * 16) + points.astype("<f4").tobytes()
        if snr_db is not None:
            si = np.stack([(snr_db * 10).astype("<i2"), np.zeros(n, "<i2")], axis=1)
            tlvs += struct.pack("<II", 7, n * 4) + si.tobytes()
    n_tlv = (1 if n else 0) + (1 if n and snr_db is not None else 0)
    total = 8 + _HDR.size + len(tlvs)
    return MAGIC + _HDR.pack(0x03050004, total, 0xA6843, frame_no, 0, n, n_tlv, 0) + tlvs


class TiRadarSource(Source):
    """Live TI radar over serial (pip install pyserial) or replay of a raw data-UART capture."""
    kind = "ti_radar"

    def __init__(self, sensor_id: str = "radar1", data_port: Optional[str] = None,
                 cli_port: Optional[str] = None, cfg_file: Optional[str] = None,
                 replay_file: Optional[str] = None, frame_period_s: float = 0.1,
                 name: str | None = None, **_):
        super().__init__(name or f"ti:{sensor_id}")
        self.sensor_id, self.data_port, self.cli_port = sensor_id, data_port, cli_port
        self.cfg_file, self.replay_file, self.period = cfg_file, replay_file, frame_period_s
        self.provenance = "replay" if replay_file else "live"

    async def frames(self) -> AsyncIterator[Frame]:
        buf = bytearray()
        t0 = time.monotonic()
        if self.replay_file:
            with open(self.replay_file, "rb") as fh:
                buf.extend(fh.read())
            k = 0
            for frame_no, pts, snr in parse_frames(buf):
                if self.stopped:
                    return
                await asyncio.sleep(self.period)
                self.frames_out += 1
                yield RadarFrame(t=k * self.period, sensor_id=self.sensor_id, points=pts, snr_db=snr,
                                 frame_number=frame_no, source=self.name, provenance="replay")
                k += 1
            return
        try:
            import serial  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("TiRadarSource needs pyserial: pip install pyserial") from e
        if self.cli_port and self.cfg_file:
            await asyncio.to_thread(send_config, self.cli_port, self.cfg_file)
        ser = serial.Serial(self.data_port, 921600, timeout=0.05)
        try:
            while not self.stopped:
                chunk = await asyncio.to_thread(ser.read, 4096)
                if chunk:
                    buf.extend(chunk)
                for frame_no, pts, snr in parse_frames(buf):
                    self.frames_out += 1
                    yield RadarFrame(t=time.monotonic() - t0, sensor_id=self.sensor_id, points=pts,
                                     snr_db=snr, frame_number=frame_no, source=self.name,
                                     provenance="live")
        finally:
            ser.close()


def send_config(cli_port: str, cfg_file: str) -> List[str]:  # pragma: no cover - hardware
    import serial  # type: ignore
    replies = []
    with serial.Serial(cli_port, 115200, timeout=0.3) as cli, open(cfg_file) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            cli.write((line + "\n").encode())
            time.sleep(0.05)
            replies.append(cli.read(512).decode(errors="ignore"))
    return replies
