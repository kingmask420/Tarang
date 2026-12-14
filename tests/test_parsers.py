import asyncio
import socket
import struct

import numpy as np
import pytest

from tarang.sources.cellular import analyse_iq
from tarang.sources.esp32 import build_adr018, parse_adr018, parse_esp_csi_line
from tarang.sources.nexmon import (NexmonPcapSource, UdpIngestSource, build_nexmon_payload, iter_pcap_udp,
                                    parse_nexmon_payload, wrap_rfs1, write_pcap)
from tarang.sources.ti_radar import build_frame, parse_frames


def _rand_csi(n, seed=0):
    r = np.random.default_rng(seed)
    return (r.integers(-3000, 3000, n) + 1j * r.integers(-3000, 3000, n)).astype(np.complex64)


@pytest.mark.parametrize("nfft,bw", [(64, 20e6), (128, 40e6), (256, 80e6)])
def test_nexmon_roundtrip(nfft, bw):
    h = _rand_csi(nfft)
    pkt = parse_nexmon_payload(build_nexmon_payload(h, seq=77, rssi=-51, channel=42, mac="11:22:33:44:55:66"))
    assert np.allclose(pkt.csi, h)
    assert pkt.seq == 77 and pkt.rssi == -51 and pkt.src_mac == "11:22:33:44:55:66"
    assert pkt.bandwidth_hz == bw and pkt.channel == 42
    assert pkt.center_freq_hz == pytest.approx(5.21e9)


def test_nexmon_old_magic_and_bad_magic():
    h = _rand_csi(256)
    old = build_nexmon_payload(h, seq=5, mac="01:02:03:04:05:06", old_format=True)
    p = parse_nexmon_payload(old)
    assert np.allclose(p.csi, h) and p.seq == 5 and p.src_mac == "01:02:03:04:05:06" and p.rssi is None
    assert len(old) == len(build_nexmon_payload(h))      # both headers are 18 bytes
    with pytest.raises(ValueError):
        parse_nexmon_payload(b"\x00" * 1100)


def test_pcap_roundtrip(tmp_path):
    pls = [(1000 + i * 0.01, build_nexmon_payload(_rand_csi(256, i), seq=i)) for i in range(30)]
    p = tmp_path / "x.pcap"
    write_pcap(p, pls)
    got = list(iter_pcap_udp(p))
    assert len(got) == 30
    assert got[3][1] == pls[3][1]
    src = NexmonPcapSource(str(p), link_id="L", realtime=False)

    async def run():
        return [f async for f in src.frames()]
    frames = asyncio.run(run())
    assert len(frames) == 30 and frames[0].csi.shape == (1, 256) and frames[0].link_id == "L"
    assert frames[-1].t == pytest.approx(0.29, abs=1e-6)


def test_adr018_and_esp_csv():
    h = (np.random.default_rng(1).integers(-100, 100, (2, 64)) + 1j * np.random.default_rng(2).integers(-100, 100, (2, 64)))
    f = parse_adr018(build_adr018(h, node=3, freq_mhz=2437, seq=9), t=0.5, link_map={"esp3": "router-esp1"})
    assert f.link_id == "router-esp1" and f.csi.shape == (2, 64)
    assert np.allclose(f.csi, np.fft.fftshift(h, axes=-1))   # ESP32 stores 0..31, -32..-1
    line = 'CSI_DATA,12,aa:bb:cc:dd:ee:ff,-45,11,1,0,0,0,0,0,0,0,0,-90,0,6,0,0,0,0,8,0,"[1 2 -3 4 5 -6 7 8]"'
    rec = parse_esp_csi_line(line)
    assert rec["seq"] == 12 and rec["rssi"] == -45
    assert np.allclose(rec["csi"], [2 + 1j, 4 - 3j, -6 + 5j, 8 + 7j])


def test_ti_frames_split_across_reads():
    pts = np.array([[0.1, 1.5, 0.2, 0.0], [-0.4, 2.0, 0.0, -0.7]], np.float32)
    blob = b"junk" + build_frame(pts, 7, np.array([12.0, 20.0], np.float32)) + build_frame(pts[:1], 8)
    buf = bytearray()
    out = []
    for i in range(0, len(blob), 13):        # arrive in small serial chunks
        buf.extend(blob[i:i + 13])
        out.extend(parse_frames(buf))
    assert [o[0] for o in out] == [7, 8]
    assert np.allclose(out[0][1], pts) and np.allclose(out[0][2], [12.0, 20.0])


def test_cellular_fluctuation_doppler():
    fs = 2.4e6
    t = np.arange(int(fs * 0.5)) / fs
    iq = (1 + 0.3 * np.sin(2 * np.pi * 37 * t)) * np.exp(2j * np.pi * 1e5 * t)
    p, f, s = analyse_iq(iq.astype(np.complex64), fs)
    pos = f > 5
    assert abs(f[pos][np.argmax(s[pos])] - 37) < 3
    assert -3 < p < 3


def test_udp_ingest_rfs1():
    async def run():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s0:
            s0.bind(("127.0.0.1", 0))
            port = s0.getsockname()[1]
        src = UdpIngestSource(host="127.0.0.1", port=port, links={"pi3b": "router-pi3b"})
        got = []

        async def consume():
            async for f in src.frames():
                got.append(f)
                if len(got) == 3:
                    src.stop()
        task = asyncio.create_task(consume())
        await asyncio.sleep(0.2)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for i in range(3):
            tx.sendto(wrap_rfs1("pi3b", 100.0 + i * 0.01, build_nexmon_payload(_rand_csi(256, i), seq=i)),
                      ("127.0.0.1", port))
        tx.sendto(b"garbage", ("127.0.0.1", port))
        await asyncio.wait_for(task, 5)
        return got, src
    got, src = asyncio.run(run())
    assert [f.link_id for f in got] == ["router-pi3b"] * 3
    assert got[2].t == pytest.approx(0.02, abs=1e-6) and got[0].provenance == "live"


def test_robustness_against_bad_input():
    from tarang.types import _jsonable
    from tarang.sources.nexmon import valid_node_id
    assert _jsonable(np.array([1.0, np.nan, np.inf])) == [1.0, None, None]
    assert _jsonable(np.float32("nan")) is None
    assert valid_node_id("pi3b") and not valid_node_id("<img src=x onerror=alert(1)>")
    # corrupt TLV length must not kill the stream
    pts = np.array([[0.1, 1.5, 0.2, 0.0]], np.float32)
    good = build_frame(pts, 3)
    bad = bytearray(build_frame(pts, 2))
    struct.pack_into("<I", bad, 8 + 32 + 4, 15)          # TLV length not a multiple of 16
    buf = bytearray(bytes(bad) + good)
    out = list(parse_frames(buf))
    assert [o[0] for o in out][-1] == 3 and np.allclose(out[-1][1], pts)
