"""Physics-based multi-sensor simulator.

WiFi CSI: geometric multipath channel per link
    H(f_k) = sum_p a_p * exp(-j 2 pi f_k tau_p)
  paths  = line of sight + first-order wall/obstacle reflections (image method)
           + one scattering path per person (tx -> torso -> rx)
  people = random-waypoint walkers that also stop and stand still; chest displacement from
           breathing (~5 mm) and heartbeat (~0.3 mm) modulates their path length
  body shadowing attenuates the line of sight when a person stands near the link (Fresnel
           zone) - the effect radio tomographic imaging relies on
  impairments per packet: random common phase, random timing offset (linear phase slope),
           AGC gain jitter and complex white noise, as real Nexmon/ESP32 CSI has

Radar: TI-style point cloud (sensor frame: x right, y boresight, z up) from visible wall
       samples and body points with radial velocity.
Cellular: received power with slow fading, body shadowing and a Doppler spectrum whose
       spread grows with motion near the receiver.

Everything it emits is labelled provenance="simulated".
"""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional

import numpy as np

from ..config import SceneConfig
from ..types import CellularFrame, CsiFrame, RadarFrame
from .base import Frame, Source

C = 299_792_458.0


@dataclass
class Person:
    pid: int
    pos: np.ndarray          # (2,) x, y
    vel: np.ndarray          # (2,)
    target: np.ndarray
    pause_s: float
    breath_hz: float
    heart_hz: float
    phase_b: float
    phase_h: float
    torso_z: float = 1.1


class RoomSimulator:
    def __init__(self, cfg: SceneConfig, n_people: int = 2, seed: int = 0,
                 snr_db: float = 28.0, walk_speed: float = 0.7,
                 still_fraction: float = 0.5):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.snr_db = snr_db
        self.walk_speed = walk_speed
        self.still_fraction = still_fraction
        r = cfg.radio
        n = r.n_subcarriers
        self.freqs = r.center_freq_hz + (np.arange(n) - n / 2) * (r.bandwidth_hz / n)
        self.lam = C / r.center_freq_hz
        self.people: List[Person] = [self._new_person(i) for i in range(n_people)]
        self._wall_reflect = 0.45
        self._static_paths = {l.id: self._static_paths_for(l) for l in cfg.links}
        self._fade = 0.0

    # ------------------------------------------------------------------ people
    def _rand_point(self) -> np.ndarray:
        m = 0.5
        return np.array([self.rng.uniform(m, self.cfg.room.width - m),
                         self.rng.uniform(m, self.cfg.room.depth - m)])

    def _new_person(self, pid: int) -> Person:
        return Person(pid=pid, pos=self._rand_point(), vel=np.zeros(2), target=self._rand_point(),
                      pause_s=self.rng.uniform(5, 15),
                      breath_hz=self.rng.uniform(12, 20) / 60.0,
                      heart_hz=self.rng.uniform(60, 85) / 60.0,
                      phase_b=self.rng.uniform(0, 2 * np.pi), phase_h=self.rng.uniform(0, 2 * np.pi))

    def step_people(self, dt: float) -> None:
        for p in self.people:
            if p.pause_s > 0:
                p.pause_s -= dt
                p.vel[:] = 0
                continue
            d = p.target - p.pos
            dist = float(np.linalg.norm(d))
            if dist < 0.1:
                p.target = self._rand_point()
                if self.rng.random() < self.still_fraction:
                    p.pause_s = self.rng.uniform(8, 25)
                continue
            p.vel = d / dist * self.walk_speed
            p.pos = p.pos + p.vel * min(dt, dist / self.walk_speed)

    def chest_displacement(self, p: Person, t: float) -> float:
        """Breathing + heartbeat displacement (m). Only meaningful while standing still."""
        moving = np.linalg.norm(p.vel) > 0.05
        b = 0.005 * math.sin(2 * math.pi * p.breath_hz * t + p.phase_b)
        h = 0.0003 * math.sin(2 * math.pi * p.heart_hz * t + p.phase_h)
        return 0.0 if moving else b + h

    # ------------------------------------------------------------------ geometry
    def _xyz(self, node_id: str) -> np.ndarray:
        return np.asarray(self.cfg.node(node_id).position, dtype=float)

    def _static_paths_for(self, link) -> List[tuple]:
        """(length_m, amplitude, kind) for LoS and first-order specular reflections."""
        tx, rx = self._xyz(link.tx), self._xyz(link.rx)
        paths = []
        L = float(np.linalg.norm(tx - rx))
        paths.append((L, self.lam / (4 * np.pi * L), "los"))
        for seg in self.cfg.room.walls():
            p1, p2 = np.array(seg[:2], float), np.array(seg[2:], float)
            img = _mirror(tx[:2], p1, p2)
            hit = _segment_intersection(img, rx[:2], p1, p2)
            if hit is None:
                continue
            L2d = float(np.linalg.norm(img - rx[:2]))
            Lr = math.hypot(L2d, tx[2] - rx[2])
            paths.append((Lr, self._wall_reflect * self.lam / (4 * np.pi * Lr), "wall"))
        # floor and ceiling bounce
        for zplane in (0.0, self.cfg.room.height):
            zi = 2 * zplane - tx[2]
            Lr = float(np.linalg.norm(np.array([tx[0], tx[1], zi]) - rx))
            paths.append((Lr, 0.3 * self.lam / (4 * np.pi * Lr), "floorceil"))
        return paths

    def shadowing(self, tx: np.ndarray, rx: np.ndarray, pos2: np.ndarray) -> float:
        """Linear LoS amplitude factor from a body near the link (Fresnel-zone model)."""
        p = np.array([pos2[0], pos2[1], 1.0])
        excess = np.linalg.norm(tx - p) + np.linalg.norm(p - rx) - np.linalg.norm(tx - rx)
        att_db = 9.0 * math.exp(-excess / 0.08)
        return 10 ** (-att_db / 20)

    # ------------------------------------------------------------------ WiFi
    def csi_for_link(self, link, t: float) -> np.ndarray:
        tx, rx = self._xyz(link.tx), self._xyz(link.rx)
        lengths, amps = [], []
        shadow = 1.0
        for p in self.people:
            shadow *= self.shadowing(tx, rx, p.pos)
        for (L, a, kind) in self._static_paths[link.id]:
            lengths.append(L)
            amps.append(a * (shadow if kind == "los" else 1.0))
        for p in self.people:
            body = np.array([p.pos[0], p.pos[1], p.torso_z])
            L = np.linalg.norm(tx - body) + np.linalg.norm(body - rx) + 2 * self.chest_displacement(p, t)
            amps.append(0.6 * self.lam / (4 * np.pi * L) * 1.4)
            lengths.append(L)
        lengths = np.asarray(lengths)
        amps = np.asarray(amps)
        tau = lengths / C
        H = (amps[None, :] * np.exp(-2j * np.pi * self.freqs[:, None] * tau[None, :])).sum(axis=1)
        # hardware impairments
        n = len(self.freqs)
        k = np.arange(n) - n / 2
        df = self.freqs[1] - self.freqs[0]
        cpo = self.rng.uniform(0, 2 * np.pi)
        sto = self.rng.normal(0, 25e-9)
        agc = 10 ** (self.rng.normal(0, 0.4) / 20)
        H = H * agc * np.exp(1j * (cpo - 2 * np.pi * k * df * sto))
        sig_p = np.mean(np.abs(H) ** 2)
        noise_p = sig_p / 10 ** (self.snr_db / 10)
        H = H + np.sqrt(noise_p / 2) * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
        return H[None, :].astype(np.complex64)

    # ------------------------------------------------------------------ radar
    def radar_points(self, node) -> np.ndarray:
        pos = np.asarray(node.position, float)
        yaw = math.radians(node.yaw_deg)
        b = np.array([math.cos(yaw), math.sin(yaw)])
        r = np.array([math.sin(yaw), -math.cos(yaw)])
        pts = []
        for seg in self.cfg.room.walls():
            p1, p2 = np.array(seg[:2], float), np.array(seg[2:], float)
            n = max(2, int(np.linalg.norm(p2 - p1) / 0.25))
            for s in np.linspace(0, 1, n):
                w = p1 + s * (p2 - p1)
                rel = w - pos[:2]
                rng_ = np.linalg.norm(rel)
                if rng_ < 0.3 or rng_ > 9:
                    continue
                ang = math.degrees(math.atan2(rel @ r, rel @ b))
                if abs(ang) > 60 or self.rng.random() < 0.55:
                    continue
                if self._occluded(pos[:2], w, seg):
                    continue
                z = self.rng.uniform(0.2, self.cfg.room.height - 0.2)
                pts.append([w[0], w[1], z, 0.0])
        for p in self.people:
            rel = p.pos - pos[:2]
            rng_ = np.linalg.norm(rel)
            if rng_ < 0.3:
                continue
            ang = math.degrees(math.atan2(rel @ r, rel @ b))
            if abs(ang) > 60:
                continue
            radial = float(p.vel @ (rel / rng_))
            for _ in range(self.rng.integers(6, 14)):
                a = self.rng.uniform(0, 2 * np.pi)
                pts.append([p.pos[0] + 0.18 * math.cos(a), p.pos[1] + 0.18 * math.sin(a),
                            self.rng.uniform(0.2, 1.7), radial + self.rng.normal(0, 0.05)])
        if not pts:
            return np.zeros((0, 4))
        pts = np.asarray(pts)
        pts[:, :3] += self.rng.normal(0, 0.04, size=(len(pts), 3))
        # world -> sensor frame (x right, y boresight, z up relative to sensor)
        rel = pts[:, :2] - pos[:2]
        out = np.stack([rel @ r, rel @ b, pts[:, 2] - pos[2], pts[:, 3]], axis=1)
        return out

    def _occluded(self, a: np.ndarray, b: np.ndarray, own_seg) -> bool:
        for seg in self.cfg.room.obstacles:
            if seg is own_seg:
                continue
            if _segment_intersection(a, b, np.array(seg[:2], float), np.array(seg[2:], float)) is not None:
                if np.linalg.norm(b - a) > 0.05:
                    return True
        return False

    # ------------------------------------------------------------------ cellular
    def cellular(self, node, t: float) -> CellularFrame:
        self._fade = 0.98 * self._fade + 0.02 * self.rng.normal(0, 3)
        pos = np.asarray(node.position, float)[:2]
        shadow_db, spread = 0.0, 0.5
        for p in self.people:
            d = np.linalg.norm(p.pos - pos)
            shadow_db += 2.0 * math.exp(-d / 0.8)
            spread += float(np.linalg.norm(p.vel)) * 2 * 1.9e9 / C * math.exp(-d / 3)
        f = np.linspace(-40, 40, 81)
        spec = -60 + 30 * np.exp(-(f / spread) ** 2) + self.rng.normal(0, 1, f.size)
        return CellularFrame(t=t, sensor_id=node.id, center_freq_hz=1.9e9, sample_rate_hz=2.4e6,
                             power_dbfs=-38.0 + self._fade - shadow_db, doppler_hz=f,
                             doppler_power_db=spec, source="simulator", provenance="simulated")

    def truth(self) -> List[dict]:
        return [{"id": p.pid, "position": [float(p.pos[0]), float(p.pos[1]), p.torso_z],
                 "velocity": [float(p.vel[0]), float(p.vel[1]), 0.0],
                 "breathing_bpm": p.breath_hz * 60, "heart_bpm": p.heart_hz * 60,
                 "still": bool(np.linalg.norm(p.vel) < 0.05)} for p in self.people]


class SimulatorSource(Source):
    """Streams simulated CSI (every link, packet_rate_hz), radar (10 Hz) and cellular (5 Hz)."""
    kind = "simulator"
    provenance = "simulated"

    def __init__(self, cfg: SceneConfig, people: int = 2, radar: bool = True, cellular: bool = True,
                 seed: int = 0, realtime: bool = True, duration_s: Optional[float] = None,
                 snr_db: float = 28.0, lte: bool = False, lte_cell_id: int = 123,
                 lte_freq_hz: float = 881.5e6, name: str | None = None, **_):
        super().__init__(name)
        self.cfg = cfg
        self.sim = RoomSimulator(cfg, n_people=people, seed=seed, snr_db=snr_db)
        self.radar = radar
        self.cell = cellular
        self.realtime = realtime
        self.duration_s = duration_s
        self.lte = lte
        self.lte_cell_id, self.lte_freq = lte_cell_id, lte_freq_hz

    async def frames(self) -> AsyncIterator[Frame]:
        sim = self.sim
        dt = 1.0 / self.cfg.radio.packet_rate_hz
        radars = [n for n in self.cfg.nodes if n.kind == "radar"] if self.radar else []
        cells = [n for n in self.cfg.nodes if n.kind == "cellular"] if self.cell else []
        step = 0
        loop = asyncio.get_running_loop()
        lte_nodes = [n for n in self.cfg.nodes if n.kind == "cellular"] if self.lte else []
        lte_gens, lte_streams = [], []
        if lte_nodes:
            from .lte import LteCsiStream
            for k, n in enumerate(lte_nodes):
                lte_gens.append(lte_room_chunks(sim, n.position, cell_id=self.lte_cell_id, fc=self.lte_freq,
                                                seed=k, step_people=False))
                lte_streams.append(LteCsiStream(n.id, self.lte_freq, provenance="simulated", source=self.name))
        steps_per_chunk = max(1, int(round(self.cfg.radio.packet_rate_hz * 0.1)))
        t0 = loop.time()
        while not self.stopped:
            t = step * dt
            if self.duration_s is not None and t >= self.duration_s:
                break
            sim.t = t
            sim.step_people(dt)
            for link in self.cfg.links:
                self.frames_out += 1
                yield CsiFrame(t=t, link_id=link.id, csi=sim.csi_for_link(link, t),
                               center_freq_hz=self.cfg.radio.center_freq_hz,
                               bandwidth_hz=self.cfg.radio.bandwidth_hz, rssi_dbm=-45.0,
                               seq=step & 0xFFFF, source=self.name, provenance="simulated",
                               meta={"truth": sim.truth()} if link is self.cfg.links[0] else {})
            if radars and step % max(1, int(round(self.cfg.radio.packet_rate_hz / 10))) == 0:
                for n in radars:
                    self.frames_out += 1
                    yield RadarFrame(t=t, sensor_id=n.id, points=sim.radar_points(n),
                                     frame_number=step, source=self.name, provenance="simulated")
            if cells and step % max(1, int(round(self.cfg.radio.packet_rate_hz / 5))) == 0:
                for n in cells:
                    self.frames_out += 1
                    yield sim.cellular(n, t)
            if lte_gens and step % steps_per_chunk == 0:
                for g, st in zip(lte_gens, lte_streams):
                    for fr in st.feed(next(g)):
                        fr.t = t
                        self.frames_out += 1
                        yield fr
            step += 1
            if self.realtime:
                lag = (t0 + t + dt) - loop.time()
                if lag > 0:
                    await asyncio.sleep(lag)
                elif step % 20 == 0:
                    await asyncio.sleep(0)
            elif step % 50 == 0:
                await asyncio.sleep(0)


# ---------------------------------------------------------------------- helpers

def _mirror(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    d = d / np.linalg.norm(d)
    v = p - a
    proj = a + d * (v @ d)
    return 2 * proj - p


def _segment_intersection(p1, p2, q1, q2) -> Optional[np.ndarray]:
    r = p2 - p1
    s = q2 - q1
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return None
    qp = q1 - p1
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * r
    return None


# ---------------------------------------------------------------------- LTE downlink through the room
def lte_room_chunks(sim: "RoomSimulator", rx_xyz, cell_id: int = 123, fc: float = 881.5e6,
                    seconds: Optional[float] = None, tower_az_deg: float = 30.0, snr_db: float = 25.0,
                    cfo_hz: float = 900.0, seed: int = 0, step_people: bool = True):
    """Yield 100 ms chunks of 1.92 MS/s IQ: an LTE cell's central 6 RBs as received by an SDR at
    rx_xyz. Channel = plane wave from a distant tower (direct + two wall echoes + one scattering
    path per person, with body shadowing and chest motion), updated every 1 ms subframe."""
    from .lte import FS, N_SC, SCS, synth_subframe
    rng = np.random.default_rng(seed)
    rx = np.asarray(rx_xyz, float)
    az = math.radians(tower_az_deg)
    u = np.array([math.cos(az), math.sin(az)])          # direction the wave travels FROM the tower
    lam = C / fc
    f = (np.arange(N_SC) - 36) * SCS
    static = [(0.0, 1.0), (14e-9, 0.35 * np.exp(1j * 2.1)), (31e-9, 0.2 * np.exp(-1j * 0.7))]
    sf = 0
    n_total = 0
    t = 0.0
    while seconds is None or t < seconds:
        chunk = []
        for _ in range(100):
            t = sf * 1e-3
            if step_people:
                sim.step_people(1e-3)
            H = np.zeros(N_SC, complex)
            shadow = 1.0
            for p in sim.people:
                d_perp = abs((p.pos - rx[:2]) @ np.array([-u[1], u[0]]))
                behind = (p.pos - rx[:2]) @ (-u) > 0          # person between rx and the tower side
                if behind:
                    shadow *= 10 ** (-(6.0 * math.exp(-d_perp / 0.25)) / 20)
            for tau, a in static:
                H += (a * (shadow if tau == 0 else 1.0)) * np.exp(-2j * np.pi * f * tau)
            for p in sim.people:
                body = np.array([p.pos[0], p.pos[1], p.torso_z])
                d_rx = float(np.linalg.norm(body - rx))
                extra = float((body[:2] - rx[:2]) @ u) + d_rx + 2 * sim.chest_displacement(p, t)
                amp = 0.12 / max(d_rx, 0.3)
                H += amp * np.exp(-2j * np.pi * (fc + f) * extra / C)
            x = synth_subframe(cell_id, sf % 10, rng, np.tile(H, (14, 1)))
            chunk.append(x)
            sf += 1
        x = np.concatenate(chunk)
        n = np.arange(len(x)) + n_total
        x = x * np.exp(2j * np.pi * cfo_hz * n / FS)
        n_total += len(x)
        p_sig = np.mean(np.abs(x) ** 2)
        x = x + np.sqrt(p_sig / 10 ** (snr_db / 10) / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
        yield x.astype(np.complex64)
