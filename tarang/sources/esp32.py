"""ESP32 CSI readers.

* ADR-018 binary UDP frames from RuView's esp32-csi-node firmware (MIT/Apache-2.0), little-endian:
    0 u32 magic 0xC5110001 | 4 u8 node_id | 5 u8 n_antennas | 6 u16 n_subcarriers
    8 u32 freq_mhz | 12 u32 sequence | 16 i8 rssi | 17 i8 noise_floor | 18 u8 ppdu | 19 u8 flags
    20.. int8 (I, Q) pairs, n_antennas x n_subcarriers
* Espressif esp-csi serial lines: `CSI_DATA,...,"[i0 r0 i1 r1 ...]"` (imaginary first).
"""
from __future__ import annotations

import asyncio
import re
import struct
import time
from typing import AsyncIterator, Dict, Optional

import numpy as np

from ..types import CsiFrame
from .base import Frame, Source

ESP32_MAGIC = 0xC5110001
_HDR = struct.Struct("<IBBHIIbbBB")


def esp_order(csi: np.ndarray) -> np.ndarray:
    """ESP32 CSI buffers store each 64-entry LTF block as subcarriers 0..31 then -32..-1.
    Keep the first (L-LTF) block and fftshift it so index 0 is the lowest frequency.
    Other lengths (already-processed 52/56-subcarrier frames) pass through unchanged."""
    n = csi.shape[-1]
    if n >= 64 and n % 64 == 0:
        return np.fft.fftshift(csi[..., :64], axes=-1)
    return csi


def parse_adr018(data: bytes, t: float, link_map: Optional[Dict[str, str]] = None,
                 addr: str = "", source: str = "esp32") -> CsiFrame:
    if len(data) < _HDR.size:
        raise ValueError("ADR-018 frame too short")
    magic, node, n_ant, n_sc, fmhz, seq, rssi, noise, ppdu, flags = _HDR.unpack_from(data, 0)
    if magic != ESP32_MAGIC:
        raise ValueError("bad ADR-018 magic")
    need = _HDR.size + 2 * n_ant * n_sc
    if len(data) < need:
        raise ValueError(f"ADR-018 frame truncated ({len(data)} < {need})")
    iq = np.frombuffer(data[_HDR.size:need], dtype=np.int8).astype(np.float32).reshape(n_ant, n_sc, 2)
    csi = esp_order((iq[..., 0] + 1j * iq[..., 1]).astype(np.complex64))
    bw = 20e6          # LLTF block is a 20 MHz grid; HT40 extension blocks are dropped by esp_order
    link_map = link_map or {}
    key = f"esp{node}"
    link = link_map.get(key) or link_map.get(addr) or key
    return CsiFrame(t=t, link_id=link, csi=csi, center_freq_hz=fmhz * 1e6, bandwidth_hz=bw,
                    rssi_dbm=float(rssi), seq=seq, source=source, provenance="live",
                    meta={"node_id": node, "noise_floor": noise, "ppdu": ppdu, "flags": flags})


def build_adr018(csi: np.ndarray, node: int = 1, freq_mhz: int = 2437, seq: int = 0,
                 rssi: int = -50) -> bytes:
    n_ant, n_sc = csi.shape
    iq = np.stack([csi.real, csi.imag], axis=-1).round().clip(-128, 127).astype(np.int8)
    return _HDR.pack(ESP32_MAGIC, node, n_ant, n_sc, freq_mhz, seq, rssi, -92, 0, 0) + iq.tobytes()


_CSV_RE = re.compile(r"\[([-\d\s,]+)\]")


def parse_esp_csi_line(line: str) -> Optional[dict]:
    """Parse one esp-csi `CSI_DATA` line. Returns {"csi", "rssi", "mac", "seq"} or None."""
    if not line.startswith("CSI_DATA"):
        return None
    m = _CSV_RE.search(line)
    if not m:
        return None
    vals = np.array([int(v) for v in re.split(r"[\s,]+", m.group(1).strip()) if v], dtype=np.float32)
    if len(vals) < 4 or len(vals) % 2:
        return None
    csi = esp_order((vals[1::2] + 1j * vals[0::2]).astype(np.complex64))   # esp-csi: imag, real
    head = line[: m.start()].split(",")
    try:
        seq = int(head[1])
        mac = head[2]
        rssi = float(head[3])
    except (IndexError, ValueError):
        seq, mac, rssi = 0, "", None
    return {"csi": csi, "rssi": rssi, "mac": mac, "seq": seq}


class Esp32SerialSource(Source):
    """Reads esp-csi CSI_DATA lines from a serial port (needs `pip install pyserial`)."""
    kind = "esp32_serial"
    provenance = "live"

    def __init__(self, port: str, baud: int = 921600, link_id: str = "esp32",
                 center_freq_hz: float = 2.437e9, name: str | None = None, **_):
        super().__init__(name or f"serial:{port}")
        self.port, self.baud, self.link_id, self.fc = port, baud, link_id, center_freq_hz

    async def frames(self) -> AsyncIterator[Frame]:
        try:
            import serial  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Esp32SerialSource needs pyserial: pip install pyserial") from e
        ser = serial.Serial(self.port, self.baud, timeout=0.2)
        t0 = time.time()
        try:
            while not self.stopped:
                line = await asyncio.to_thread(ser.readline)
                rec = parse_esp_csi_line(line.decode(errors="ignore").strip())
                if rec is None:
                    continue
                self.frames_out += 1
                yield CsiFrame(t=time.time() - t0, link_id=self.link_id, csi=rec["csi"][None, :],
                               center_freq_hz=self.fc, bandwidth_hz=20e6, rssi_dbm=rec["rssi"],
                               seq=rec["seq"], source=self.name, provenance="live",
                               meta={"mac": rec["mac"]})
        finally:
            ser.close()
