import asyncio

import numpy as np
import pytest

from tarang.config import default_config
from tarang.dsp.vitals import vitals_from_csi
from tarang.engine import link_statistics
from tarang.sources.lte import (FS, N_SC, SCS, LteCsiSource, cell_search, crs, extract_channel, pss, sss,
                                 synth_subframe)
from tarang.sources.simulator import RoomSimulator, lte_room_chunks


def test_sequences_have_spec_properties():
    for n2 in range(3):
        assert np.allclose(np.abs(pss(n2)), 1)
    # SSS of subframe 0 and 5 differ, and different N_ID_1 are near-orthogonal
    a, b, c = sss(10, 1, 0), sss(10, 1, 5), sss(11, 1, 0)
    assert not np.allclose(a, b) and abs(a @ c) < 0.5 * len(a)
    k, r = crs(7, 3, 4)
    assert len(k) == 12 and np.all(np.diff(k) == 6) and k[0] == (3 + 7) % 6 and np.allclose(np.abs(r), 1)


@pytest.mark.parametrize("cell,cfo,seed", [(123, 1200.0, 1), (7, -3100.0, 2), (401, 450.0, 3)])
def test_cell_search_cfo_and_channel(cell, cfo, seed):
    rng = np.random.default_rng(seed)
    f = (np.arange(N_SC) - 36) * SCS
    H = sum(a * np.exp(-2j * np.pi * f * t) for a, t in zip([1, 0.5j, 0.25], [0, 120e-9, 350e-9]))
    sig = np.concatenate([synth_subframe(cell, sf % 10, rng, np.tile(H, (14, 1))) for sf in range(50)])
    off = int(rng.integers(0, 19000))
    sig = np.concatenate([1e-3 * rng.normal(size=off) + 0j, sig])
    sig = sig * np.exp(2j * np.pi * cfo * np.arange(len(sig)) / FS)
    p = np.mean(np.abs(sig) ** 2)
    sig = sig + np.sqrt(p / 100 / 2) * (rng.normal(size=len(sig)) + 1j * rng.normal(size=len(sig)))
    lock = cell_search(sig)
    assert lock.cell_id == cell and abs(lock.cfo_hz - cfo) < 20
    hs = [h for _, h in extract_channel(sig, lock)]
    kk = np.sort(np.concatenate([crs(cell, 0, 0)[0], crs(cell, 0, 4)[0]]))
    ht, hm = H[kk], np.mean(hs, axis=0)
    assert abs(np.vdot(ht, hm)) / np.linalg.norm(ht) / np.linalg.norm(hm) > 0.99


def _lte_window(still: bool, people: int, seconds: float, seed: int = 4):
    cfg = default_config()
    sim = RoomSimulator(cfg, n_people=people, seed=seed)
    for p in sim.people:
        p.pause_s = 1e9 if still else 0
        if still:
            p.pos = np.array([2.0, 2.6])
    src = LteCsiSource(iq_chunks=lte_room_chunks(sim, cfg.node("lte").position, seconds=seconds, seed=seed),
                       provenance="simulated", realtime=False)

    async def run():
        return [f async for f in src.frames()]
    frames = asyncio.run(run())
    return np.stack([f.csi for f in frames]), sim, frames


def test_lte_presence_and_breathing_from_tower_signal():
    W_e, _, fr = _lte_window(True, 0, 6)
    assert fr[0].link_id == "cell123->sdr" and fr[0].csi.shape == (1, 24) and fr[0].provenance == "simulated"
    _, p_empty = link_statistics(W_e[-300:], 100, 881.5e6, fixed_gain=True)
    W_s, sim, _ = _lte_window(True, 1, 32)
    _, p_still = link_statistics(W_s[-300:], 100, 881.5e6, fixed_gain=True)
    assert p_empty < 2 and p_still > 10
    v = vitals_from_csi(W_s, 100)
    assert v["breathing_conf"] > 0.5 and abs(v["breathing_bpm"] - sim.people[0].breath_hz * 60) < 1.0
