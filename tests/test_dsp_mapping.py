import numpy as np
import pytest

from tarang.config import default_config
from tarang.dsp.csi import hampel, power_delay_profile, sanitize_phase
from tarang.dsp.doppler import music_aoa, music_tof
from tarang.dsp.vitals import vitals_from_csi
from tarang.engine import link_statistics
from tarang.mapping.radar_map import StaticMap, sensor_to_world
from tarang.sources.simulator import RoomSimulator
from tarang.tracking.tracker import Detection, Tracker

C = 299_792_458.0


def test_sanitize_removes_offsets():
    n = 256
    k = np.arange(n) - n / 2
    base = np.exp(1j * 0.3 * np.sin(np.arange(n) / 9))
    a = base * np.exp(1j * (2.1 + 0.05 * k))
    b = base * np.exp(1j * (-0.7 - 0.02 * k))
    assert np.allclose(sanitize_phase(a), sanitize_phase(b), atol=1e-6)


def test_hampel_removes_spike():
    x = np.sin(np.linspace(0, 6, 200))
    y = x.copy()
    y[100] += 5
    assert abs(hampel(y)[100] - x[100]) < 0.05


def test_pdp_and_music_find_path_delay():
    n, bw = 256, 80e6
    f = (np.arange(n) - n / 2) * bw / n
    taus = [0, 40e-9]
    h = sum(np.exp(-2j * np.pi * f * t) for t in taus)
    d, p = power_delay_profile(h, bw)
    lag = d[np.argsort(p)[::-1]]
    assert any(abs(x - 40e-9) < 4e-9 for x in lag[:6])
    tt, ps = music_tof(h[None, :], bw, n_paths=2, sub=32)
    peaks = tt[np.argsort(ps)[::-1][:40]]
    assert np.min(np.abs(peaks - 40e-9)) < 4e-9


def test_music_aoa():
    fc, n_rx = 5.3e9, 4
    lam = C / fc
    th = np.radians(25)
    m = np.arange(n_rx)
    rng = np.random.default_rng(0)
    snaps = np.exp(-2j * np.pi * 0.5 * m * np.sin(th))[None, :, None] * \
        np.exp(1j * rng.uniform(0, 6.28, (50, 1, 30))) + 0.05 * rng.standard_normal((50, n_rx, 30))
    ang, ps = music_aoa(snaps, fc, lam / 2, n_paths=1)
    assert abs(ang[np.argmax(ps)] - 25) < 2


def _window(n_people, still, seed=3, seconds=3.0):
    cfg = default_config()
    sim = RoomSimulator(cfg, n_people=n_people, seed=seed)
    for p in sim.people:
        p.pause_s = 1e9 if still else 0
    fs = 100
    W = []
    for i in range(int(seconds * fs)):
        sim.step_people(1 / fs)
        W.append(sim.csi_for_link(cfg.links[0], i / fs))
    return np.stack(W), sim


def test_motion_presence_statistics_separate_cases():
    m_e, p_e = link_statistics(_window(0, False)[0], 100)
    m_s, p_s = link_statistics(_window(1, True)[0], 100)
    m_w, p_w = link_statistics(_window(1, False)[0], 100)
    assert m_e < 2 and p_e < 2
    assert p_s > 6 and m_s < 4
    assert m_w > 6


def test_breathing_rate_on_simulated_link():
    W, sim = _window(1, True, seed=5, seconds=30)
    v = vitals_from_csi(W, 100)
    truth = sim.people[0].breath_hz * 60
    assert v["breathing_conf"] > 0.5
    assert abs(v["breathing_bpm"] - truth) < 1.0


def test_sensor_to_world_and_walls():
    cfg = default_config()
    radar = cfg.node("radar1")
    sim = RoomSimulator(cfg, n_people=0, seed=1)
    sm = StaticMap(cfg)
    for _ in range(80):
        sm.update(sensor_to_world(sim.radar_points(radar), radar))
    walls = sm.estimate_walls()
    back = [w for w in walls if abs(w[1] - 4.0) < 0.15 and abs(w[3] - 4.0) < 0.15]
    obst = [w for w in walls if abs(w[1] - 2.6) < 0.15 and abs(w[3] - 2.6) < 0.15]
    assert back and obst
    assert abs(min(obst[0][0], obst[0][2]) - 3.2) < 0.25 and abs(max(obst[0][0], obst[0][2]) - 4.4) < 0.25


def test_tracker_follows_two_targets():
    tr = Tracker()
    rng = np.random.default_rng(0)
    for k in range(60):
        t = k * 0.1
        dets = [Detection(1 + 0.5 * t + rng.normal(0, 0.1), 1.0 + rng.normal(0, 0.1), 0.15, "radar:r"),
                Detection(4.0 + rng.normal(0, 0.1), 3 - 0.2 * t + rng.normal(0, 0.1), 0.15, "radar:r")]
        tr.update(dets, 0.1)
    ts = tr.confirmed()
    assert len(ts) == 2
    pos = sorted((round(t.position[0], 1), round(t.position[1], 1)) for t in ts)
    assert abs(pos[0][0] - 3.95) < 0.3 and abs(pos[1][1] - 1.82) < 0.3
