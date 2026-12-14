"""Nexmon CSI (Broadcom BCM43455c0: Raspberry Pi 3B+/4/5) reader.

nexmon_csi emits one UDP datagram (port 5500) per received frame. Payload layout, little-endian:

  new format (after nexmon_csi PR #256)        old format (no RSSI / frame control)
  0   u16 magic 0x1111                          0   u32 magic 0x11111111
  2   i8  rssi                                  4   6B  source MAC
  3   u8  frame control                         10  u16 sequence number
  4   6B  source MAC                            12  u16 core / spatial stream
  10  u16 sequence number                       14  u16 chanspec
  12  u16 core (bits 0-2) / spatial stream (3-5) 16 u16 chip version
  14  u16 chanspec                              18  CSI
  16  u16 chip version
  18  CSI: nfft x (int16 real, int16 imag)
nfft = 64 / 128 / 256 for 20 / 40 / 80 MHz. Subcarriers arrive in FFT order and are fftshifted
here so index 0 is the lowest frequency. (RuView's in-tree parser reads frame control as two
bytes, which shifts every later field; this one follows the nexmon_csi layout.)

Three ways in:
  * NexmonPcapSource  - a tcpdump capture file (`tcpdump -i wlan0 dst port 5500 -w x.pcap`)
  * UdpIngestSource   - live, from tools/pi/nexmon_agent.py on each Pi (or raw nexmon / ESP32
                        ADR-018 datagrams sent straight to the laptop)
"""
from __future__ import annotations

import asyncio
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Dict, Iterator, List, Optional, Tuple

import numpy as np

from ..types import CsiFrame
from .base import Frame, Source

NEXMON_PORT = 5500
MAGIC_NEW = 0x1111
MAGIC_OLD = 0x11111111
RFS1_MAGIC = b"RFS1"   # wrapper used by tools/pi/nexmon_agent.py
_NODE_ID_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")


def valid_node_id(s: str) -> bool:
    return 0 < len(s) <= 32 and set(s) <= _NODE_ID_OK


@dataclass
class NexmonPacket:
    rssi: Optional[int]
    frame_control: Optional[int]
    src_mac: str
    seq: int
    core: int
    spatial_stream: int
    chanspec: int
    chip: int
    csi: np.ndarray            # (nfft,) complex64, fftshifted
    channel: int
    bandwidth_hz: float
    center_freq_hz: float


def channel_to_freq_hz(ch: int) -> float:
    if 1 <= ch <= 13:
        return (2407 + 5 * ch) * 1e6
    if ch == 14:
        return 2484e6
    return (5000 + 5 * ch) * 1e6


def parse_nexmon_payload(data: bytes) -> NexmonPacket:
    if len(data) < 18 + 64 * 4:
        raise ValueError(f"nexmon payload too short ({len(data)} bytes)")
    if struct.unpack_from("<I", data, 0)[0] == MAGIC_OLD:
        rssi, fctl, mac_off = None, None, 4
    elif struct.unpack_from("<H", data, 0)[0] == MAGIC_NEW:
        rssi, fctl, mac_off = struct.unpack_from("<b", data, 2)[0], data[3], 4
    else:
        raise ValueError("not a nexmon_csi payload (bad magic)")
    mac = ":".join(f"{b:02x}" for b in data[mac_off: mac_off + 6])
    seq, css, chanspec, chip = struct.unpack_from("<HHHH", data, mac_off + 6)
    csi_bytes = data[18:]
    nfft = len(csi_bytes) // 4
    if nfft not in (64, 128, 256):
        raise ValueError(f"unexpected CSI length: {nfft} subcarriers")
    iq = np.frombuffer(csi_bytes[: nfft * 4], dtype="<i2").astype(np.float32).reshape(nfft, 2)
    csi = np.fft.fftshift(iq[:, 0] + 1j * iq[:, 1]).astype(np.complex64)
    ch = chanspec & 0xFF
    bw = {64: 20e6, 128: 40e6, 256: 80e6}[nfft]
    return NexmonPacket(rssi=rssi, frame_control=fctl, src_mac=mac, seq=seq,
                        core=css & 0x7, spatial_stream=(css >> 3) & 0x7, chanspec=chanspec,
                        chip=chip, csi=csi, channel=ch, bandwidth_hz=bw,
                        center_freq_hz=channel_to_freq_hz(ch))


def build_nexmon_payload(csi: np.ndarray, seq: int = 0, rssi: int = -40, channel: int = 42,
                         mac: str = "aa:bb:cc:dd:ee:ff", chip: int = 0x4345, old_format: bool = False) -> bytes:
    """Inverse of parse_nexmon_payload. Used for tests and the demo tools."""
    nfft = csi.shape[-1]
    bw_bits = {64: 0x1000, 128: 0x1800, 256: 0x2000}[nfft]
    chanspec = (0xC000 if channel > 14 else 0) | bw_bits | channel
    raw = np.fft.ifftshift(csi)
    iq = np.stack([raw.real, raw.imag], axis=1).round().clip(-32768, 32767).astype("<i2")
    macb = bytes(int(x, 16) for x in mac.split(":"))
    if old_format:
        head = struct.pack("<I6sHHHH", MAGIC_OLD, macb, seq, 0, chanspec, chip)
    else:
        head = struct.pack("<Hbb6sHHHH", MAGIC_NEW, rssi, 0x08, macb, seq, 0, chanspec, chip)
    return head + iq.tobytes()


def packet_to_frame(pkt: NexmonPacket, t: float, link_id: str, provenance: str,
                    source: str) -> CsiFrame:
    return CsiFrame(t=t, link_id=link_id, csi=pkt.csi[None, :], center_freq_hz=pkt.center_freq_hz,
                    bandwidth_hz=pkt.bandwidth_hz, rssi_dbm=float(pkt.rssi) if pkt.rssi is not None else None,
                    seq=pkt.seq,
                    source=source, provenance=provenance,
                    meta={"src_mac": pkt.src_mac, "core": pkt.core, "stream": pkt.spatial_stream,
                          "chip": hex(pkt.chip), "channel": pkt.channel})


# --------------------------------------------------------------------------- pcap

def iter_pcap_udp(path: str | Path, port: int = NEXMON_PORT) -> Iterator[Tuple[float, bytes]]:
    """Yield (timestamp_s, udp_payload) for UDP packets to `port` in a classic pcap file."""
    with open(path, "rb") as fh:
        hdr = fh.read(24)
        if len(hdr) < 24:
            raise ValueError("empty pcap")
        magic = hdr[:4]
        if magic == b"\x0a\x0d\x0d\x0a":
            raise ValueError("pcapng is not supported: capture with `tcpdump -w` (pcap) or convert "
                             "with `editcap -F pcap in.pcapng out.pcap`")
        endian = {b"\xd4\xc3\xb2\xa1": "<", b"\xa1\xb2\xc3\xd4": ">",
                  b"\x4d\x3c\xb2\xa1": "<", b"\xa1\xb2\x3c\x4d": ">"}.get(magic)
        if endian is None:
            raise ValueError("not a pcap file")
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        linktype = struct.unpack(endian + "I", hdr[20:24])[0]
        while True:
            ph = fh.read(16)
            if len(ph) < 16:
                return
            sec, frac, incl, _ = struct.unpack(endian + "IIII", ph)
            pkt = fh.read(incl)
            ts = sec + frac * (1e-9 if nano else 1e-6)
            payload = _udp_payload(pkt, linktype, port)
            if payload is not None:
                yield ts, payload


def _udp_payload(pkt: bytes, linktype: int, port: int) -> Optional[bytes]:
    if linktype == 1:            # Ethernet
        off = 14
        if len(pkt) < off or struct.unpack(">H", pkt[12:14])[0] != 0x0800:
            return None
    elif linktype == 113:        # Linux cooked capture v1 (tcpdump -i any)
        off = 16
    elif linktype == 276:        # Linux cooked capture v2 (newer libpcap, -i any)
        off = 20
    elif linktype == 101:        # raw IP
        off = 0
    else:
        return None
    if len(pkt) < off + 28 or pkt[off] >> 4 != 4 or pkt[off + 9] != 17:
        return None
    ihl = (pkt[off] & 0x0F) * 4
    udp = off + ihl
    dport, ulen = struct.unpack(">HH", pkt[udp + 2: udp + 6])
    if dport != port:
        return None
    end = udp + ulen if ulen >= 8 else len(pkt)        # drop trailing FCS / padding
    return pkt[udp + 8: end]


def write_pcap(path: str | Path, payloads: List[Tuple[float, bytes]], port: int = NEXMON_PORT) -> None:
    """Write UDP payloads into an Ethernet pcap (for tests and demos)."""
    with open(path, "wb") as fh:
        fh.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, pl in payloads:
            udp = struct.pack(">HHHH", 5500, port, 8 + len(pl), 0) + pl
            ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 0, 0, 64, 17, 0,
                             bytes([10, 10, 10, 10]), bytes([255, 255, 255, 255])) + udp
            eth = b"\xff" * 6 + b"\x00\x11\x22\x33\x44\x55" + b"\x08\x00" + ip
            us_total = int(round(ts * 1e6))
            sec, usec = divmod(us_total, 1_000_000)
            fh.write(struct.pack("<IIII", sec, usec, len(eth), len(eth)) + eth)


class NexmonPcapSource(Source):
    """Replays a Nexmon pcap. `link_id` names the link (tx -> this Pi) in the scene config."""
    kind = "nexmon_pcap"
    provenance = "replay"

    def __init__(self, path: str, link_id: str = "nexmon", realtime: bool = True,
                 mac_filter: Optional[str] = None, loop: bool = False, name: str | None = None, **_):
        super().__init__(name or f"pcap:{Path(path).name}")
        self.path, self.link_id, self.realtime = path, link_id, realtime
        self.mac_filter = mac_filter.lower() if mac_filter else None
        self.loop = loop

    async def frames(self) -> AsyncIterator[Frame]:
        while True:
            t_first = None
            wall0 = time.monotonic()
            for ts, pl in iter_pcap_udp(self.path):
                if self.stopped:
                    return
                try:
                    pkt = parse_nexmon_payload(pl)
                except ValueError as e:
                    self.errors += 1
                    self.last_error = str(e)
                    continue
                if self.mac_filter and pkt.src_mac != self.mac_filter:
                    continue
                t_first = ts if t_first is None else t_first
                t = ts - t_first
                if self.realtime:
                    lag = wall0 + t - time.monotonic()
                    if lag > 0:
                        await asyncio.sleep(lag)
                elif self.frames_out % 200 == 0:
                    await asyncio.sleep(0)
                self.frames_out += 1
                yield packet_to_frame(pkt, t, self.link_id, "replay", self.name)
            if not self.loop:
                return


# --------------------------------------------------------------------------- live UDP

def wrap_rfs1(node_id: str, t_unix: float, payload: bytes) -> bytes:
    """RFS1 wrapper: magic(4) | node-id length(1) | node id | t (f64) | raw payload."""
    nid = node_id.encode()[:255]
    return RFS1_MAGIC + bytes([len(nid)]) + nid + struct.pack("<d", t_unix) + payload


def unwrap_rfs1(data: bytes) -> Tuple[str, float, bytes]:
    n = data[4]
    nid = data[5:5 + n].decode(errors="replace")
    t = struct.unpack_from("<d", data, 5 + n)[0]
    return nid, t, data[13 + n:]


class _UdpProtocol(asyncio.DatagramProtocol):
    def __init__(self, queue: asyncio.Queue):
        self.queue = queue

    def datagram_received(self, data: bytes, addr) -> None:
        try:
            self.queue.put_nowait((time.time(), data, addr))
        except asyncio.QueueFull:
            pass


class UdpIngestSource(Source):
    """Listens for CSI datagrams: RFS1-wrapped Nexmon (from the Pi agent), raw Nexmon, or
    ESP32 ADR-018 binary frames. Maps each sender to a link via `links`:
        links: {"pi3b": "router-pi3b", "esp1": "router-esp1"}  (node id or ip -> link id)
    """
    kind = "udp"
    provenance = "live"

    def __init__(self, host: str = "0.0.0.0", port: int = NEXMON_PORT,
                 links: Optional[Dict[str, str]] = None, name: str | None = None, **_):
        super().__init__(name or f"udp:{port}")
        self.host, self.port = host, port
        self.links = links or {}
        self.senders: Dict[str, dict] = {}
        self._t0: Dict[str, float] = {}

    def _link_for(self, key: str) -> str:
        return self.links.get(key, key)

    def _t(self, key: str, t_abs: float) -> float:
        t0 = self._t0.setdefault(key, t_abs)      # per-sender origin: Pi clocks are not synced
        return t_abs - t0

    async def frames(self) -> AsyncIterator[Frame]:
        from .esp32 import ESP32_MAGIC, parse_adr018
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=20000)
        transport, _ = await loop.create_datagram_endpoint(lambda: _UdpProtocol(q),
                                                           local_addr=(self.host, self.port))
        try:
            while not self.stopped:
                try:
                    t_rx, data, addr = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                try:
                    if data[:4] == RFS1_MAGIC:
                        nid, t_unix, payload = unwrap_rfs1(data)
                        if not valid_node_id(nid):
                            raise ValueError("invalid node id in RFS1 datagram")
                        pkt = parse_nexmon_payload(payload)
                        key = nid
                        frame = packet_to_frame(pkt, self._t(key, t_unix), self._link_for(nid), "live", self.name)
                    elif len(data) >= 4 and struct.unpack_from("<I", data, 0)[0] == ESP32_MAGIC:
                        key = addr[0]
                        frame = parse_adr018(data, self._t(key, t_rx), link_map=self.links, addr=addr[0],
                                             source=self.name)
                    else:
                        key = addr[0]
                        pkt = parse_nexmon_payload(data)
                        frame = packet_to_frame(pkt, self._t(key, t_rx), self._link_for(addr[0]), "live", self.name)
                except (ValueError, struct.error, IndexError) as e:
                    self.errors += 1
                    self.last_error = str(e)
                    continue
                s = self.senders.setdefault(key, {"frames": 0, "link": frame.link_id})
                s["frames"] += 1
                s["last_seen"] = time.time()
                self.frames_out += 1
                yield frame
        finally:
            transport.close()

    def status(self) -> dict:
        d = super().status()
        d["senders"] = self.senders
        d["listen"] = f"{self.host}:{self.port}"
        return d
