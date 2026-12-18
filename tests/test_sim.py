"""Tests for the Sionna sim-to-real tools (sim/). The ray-tracing tests are skipped when
sionna-rt is not installed (it is an optional dependency)."""
import importlib.util
import os
import sys

import numpy as np
import pytest

SIM = os.path.join(os.path.dirname(__file__), "..", "sim")
sys.path.insert(0, SIM)

from localize import align, backproject, argmax_xy, delay_profile  # noqa: E402
from nexmon_format import Impairments, impair, used_mask, write_sim_pcap  # noqa: E402

C = 299_792_458.0
DF = 312.5e3
HAS_SIONNA = importlib.util.find_spec("sionna") is not None


def channel(lengths, amps, n=256):
    k = np.arange(-n // 2, n // 2)
    return sum(a * np.exp(-2j * np.pi * k * DF * L / C) for L, a in zip(lengths, amps))


def test_used_subcarriers():
    assert [used_mask(n).sum() for n in (64, 128, 256)] == [56, 114, 242]


def test_pcap_roundtrip(tmp_path):
    from tarang.sources.nexmon import iter_pcap_udp, parse_nexmon_payload
    H = np.stack([channel([5.0, 8.0], [1.0, 0.4]) for _ in range(20)])
    imp = Impairments(seed=3)
    p = tmp_path / "x.pcap"
    write_sim_pcap(str(p), H, np.arange(20) / 100, imp=imp)
    back = np.stack([parse_nexmon_payload(pl).csi for _, pl in iter_pcap_udp(p)])
    assert np.array_equal(back, impair(H, imp))
    pkt = parse_nexmon_payload(next(iter_pcap_udp(p))[1])
    assert pkt.channel == 42 and pkt.bandwidth_hz == 80e6


def test_delay_profile_peak_at_path_length():
    # guards against reordering subcarriers before zero-padding (scrambles the delay axis)
    for L0 in (3.1, 7.3, 12.0):
        L, prof = delay_profile(channel([L0], [1.0]), used_mask(256), max_len_m=30)
        assert abs(L[np.argmax(prof)] - L0) < 0.5


def test_align_removes_chip_offsets():
    rng = np.random.default_rng(0)
    H = channel([5.0, 6.5, 9.0, 13.0], [1.0, 0.5, 0.3, 0.2])
    k = np.arange(-128, 128)
    pkt = 37.0 * np.exp(1j * (1.3 + 2 * np.pi * k * 0.6 / 256)) * H
    used = used_mask(256)
    al = align(pkt, H, used)
    assert np.linalg.norm(al[used] - H[used]) / np.linalg.norm(H[used]) < 1e-2


def _bp(rxs, p, tx=(0.3, 0.3, 1.1), room=(5.0, 4.0)):
    used = used_mask(256)
    profs, offs = [], []
    for rx in rxs:
        e = np.linalg.norm(p - tx) + np.linalg.norm(p - rx)
        profs.append(delay_profile(channel([e], [0.3]), used, max_len_m=30))   # change = echo only
        offs.append(np.linalg.norm(np.subtract(tx, rx)))
    return backproject(profs, tx, rxs, room, offs)


def test_backprojection_three_receivers_unique():
    p = np.array([2.2, 2.6, 1.1])
    xs, ys, m = _bp([(4.7, 3.7, 1.1), (4.7, 0.3, 1.1), (2.5, 3.8, 1.1)], p)
    assert np.linalg.norm(argmax_xy(xs, ys, m) - p[:2]) < 0.3


def test_backprojection_two_receivers_ambiguous():
    """One AP + two receivers: the two echo ellipses share a focus and generally cross twice.
    The true point is on the maximum ridge, but a mirror point can score as high."""
    p = np.array([2.2, 2.6, 1.1])
    xs, ys, m = _bp([(4.7, 3.7, 1.1), (4.7, 0.3, 1.1)], p)
    at_truth = m[np.argmin(abs(ys - p[1])), np.argmin(abs(xs - p[0]))]
    assert at_truth > 0.95 * m.max()


@pytest.mark.skipif(not HAS_SIONNA, reason="sionna-rt not installed")
def test_sionna_room_delays_and_motion():
    from room import RoomSpec, SimRoom, wifi_subcarriers
    spec = RoomSpec(rx=[(4.7, 3.7, 1.0)])
    f = wifi_subcarriers(80)
    empty = SimRoom(spec, person=None, samples=50_000).cfr(f)[0]
    L, prof = delay_profile(empty, used_mask(256), max_len_m=30)
    direct = np.linalg.norm(np.subtract(spec.tx, spec.rx[0]))
    assert abs(L[np.argmax(prof)] - direct) < 1.0          # baseband frequencies used correctly
    r = SimRoom(spec, person="human3gpp", start_xy=(2.0, 1.0), samples=50_000, rcs_samples=20_000)
    h0 = r.cfr(f)[0]
    r.set_person(2.01, 1.0, 0.7)
    h1 = r.cfr(f)[0]
    assert np.linalg.norm(h1 - h0) > 1e-3 * np.linalg.norm(h0)   # moving/turning changes the channel


def test_echo_fit_recovers_excess_under_chip_offsets():
    """Joint (gain, timing, echo) fit: the excess path length of a weak echo is recovered even
    though the packet has an unknown gain, phase and timing offset (as on a real chip)."""
    from localize import echo_fit
    used = used_mask(256)
    ref = channel([5.0, 5.9, 7.4, 9.8], [1.0, 0.6, 0.4, 0.25])
    k = np.arange(-128, 128)
    for excess in (2.0, 4.5, 7.0):
        x = ref * 0.9 + channel([5.0 + excess], [0.15])            # 10% shadowing + echo
        x = 41.0 * np.exp(1j * (0.7 + 2 * np.pi * k * 0.37 / 256)) * x
        ex, score = echo_fit(x, ref, used, offset=5.0)
        assert abs(ex[np.argmax(score)] - excess) < 0.4
