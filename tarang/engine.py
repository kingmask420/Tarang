"""Scene engine: fuses every source into one SceneState, published at `publish_hz`.

Per-link CSI ring buffers (one per link + subcarrier grid, never mixed)
  -> self-calibrating motion / presence statistics (energy in body bands vs the noise floor in a
     band body motion cannot reach), vitals while still, RTI shadowing image
Radar frames -> world points -> static map (walls) + people clusters
Detections (RTI peaks, radar clusters) -> multi-target Kalman tracker
Occupancy grid (log-odds, explicit unknown), pose (model output only - never animated),
cellular power / Doppler, small arrays for the live CSI plots.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

from .config import SceneConfig
from .dsp.csi import GridKey, band_energy, power_delay_profile, remove_null_subcarriers, sanitize
from .dsp.doppler import doppler_spectrogram
from .dsp.vitals import vitals_from_csi
from .mapping.occupancy import OccupancyGrid
from .mapping.radar_map import StaticMap, cluster_people, sensor_to_world
from .mapping.rti import RtiImager
from .sources.base import Source
from .tracking.tracker import Detection, Tracker
from .types import CellularFrame, CsiFrame, PoseFrame, RadarFrame, SceneState, Vitals

MOTION_THRESH = 4.0      # defaults; overridden by processing.motion_threshold / presence_threshold


@dataclass
class LinkBuffer:
    link_id: str
    grid: str
    fs_est: float = 100.0
    t: Deque[float] = field(default_factory=lambda: deque(maxlen=6000))
    csi: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=6000))
    rssi: Optional[float] = None
    fc: float = 5e9
    bw: float = 80e6
    provenance: str = "live"
    frames: int = 0
    motion: float = 0.0
    presence: float = 0.0
    keep: Optional[np.ndarray] = None
    fixed_gain: bool = False

    def window(self, seconds: float) -> np.ndarray:
        """(time, n_rx, sc) with guard / DC / null subcarriers removed (Nexmon's 256 include
        them as zeros), so they never reach phase fits, vitals or Doppler."""
        n = min(len(self.csi), max(2, int(seconds * self.fs_est)))
        w = np.stack(list(self.csi)[-n:])
        if self.keep is None or self.keep.size != w.shape[-1]:
            _, self.keep = remove_null_subcarriers(w)
        return w[..., self.keep] if self.keep.any() else w

    def update_rate(self) -> None:
        """Packet rate over the last few hundred packets (robust to WiFi delivery bursts)."""
        n = min(len(self.t), 400)
        if n > 50:
            span = self.t[-1] - self.t[-n]
            if span > 0.5:
                self.fs_est = float(np.clip((n - 1) / span, 5.0, 2000.0))


def link_statistics(win: np.ndarray, fs: float, fc: float = 5.2e9, fixed_gain: bool = False) -> tuple:
    """(motion_ratio, presence_ratio) relative to the noise floor near Nyquist.

    Body motion moves the signal at (path-length rate) / wavelength, so the motion band scales
    with the carrier: 2-30 Hz at 5 GHz WiFi, about 0.8-6 Hz for an 850-900 MHz LTE cell.
    fixed_gain sources (an SDR at fixed gain) are normalised over the window, not per packet,
    because their per-packet power is meaningful (there is no AGC to remove)."""
    nyq = fs / 2
    s = float(np.clip(fc / 5.2e9, 0.1, 2.0))
    m_lo = max(0.8, 2.0 * s)
    m_hi = min(max(30.0 * s, 6.0), 0.6 * nyq)
    hi_lo, hi_hi = 0.76 * nyq, 0.99 * nyq
    x = win
    if fixed_gain:
        x = np.abs(win) / max(float(np.abs(win).mean()), 1e-12)
    nd = band_energy(x, fs, hi_lo, hi_hi, per_packet=not fixed_gain) / max(hi_hi - hi_lo, 1e-6)
    nd = max(nd, 1e-15)
    motion = band_energy(x, fs, m_lo, m_hi, per_packet=not fixed_gain) / (nd * (m_hi - m_lo)) if m_hi > m_lo + 0.3 else 0.0
    pres = band_energy(x, fs, 0.15, m_lo, per_packet=not fixed_gain) / (nd * (m_lo - 0.15))
    return float(motion), float(pres)


class SceneEngine:
    def __init__(self, cfg: SceneConfig, pose_model: Optional[str] = None, device: str = "cpu"):
        self.cfg = cfg
        p = cfg.processing
        self.links: Dict[str, LinkBuffer] = {}
        self.rti = RtiImager(cfg) if len(cfg.links) >= 3 else None
        self.occ = OccupancyGrid(cfg.room.width, cfg.room.depth, p.rti_cell_m)
        self.static_maps: Dict[str, StaticMap] = {}
        self.radar_world: Dict[str, np.ndarray] = {}
        self.radar_dets: Dict[str, List[Detection]] = {}
        self.tracker = Tracker(bounds=(cfg.room.width, cfg.room.depth))
        self.cellular: Dict[str, CellularFrame] = {}
        self.cell_hist: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=300))
        self.pose: Optional[PoseFrame] = None
        self.pose_gt: Optional[np.ndarray] = None
        self.pose_err_hist: Deque[float] = deque(maxlen=200)
        self.truth: List[dict] = []
        self.vitals = Vitals()
        self.walls: List[List[float]] = []
        self.sources: List[Source] = []
        self.provenance: set = set()
        self.subscribers: List[Callable[[Dict[str, Any]], Any]] = []
        self.frame_hooks: List[Callable[[Any], None]] = []   # e.g. the recorder
        self.state = SceneState()
        self.view_link: Optional[str] = None
        self._last = {"vitals": 0.0, "walls": 0.0, "doppler": 0.0, "pose": 0.0, "tick": time.monotonic()}
        self._doppler: Optional[dict] = None
        self.estimator = None
        self.pose_error: Optional[str] = None
        model = pose_model or cfg.pose_model
        if model:
            self.load_pose_model(model, device)
        self.ticks = 0
        self._tasks: Dict[str, asyncio.Task] = {}
        self.last_message: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------ setup
    def load_pose_model(self, path: str, device: str = "cpu") -> None:
        try:
            from .ml.infer import PoseEstimator
            self.estimator = PoseEstimator(path, device=device)
            self.pose_error = None
        except Exception as e:  # noqa: BLE001
            self.estimator, self.pose_error = None, f"could not load pose model: {e}"

    def calibrate_empty(self) -> Dict[str, Any]:
        """Call with the room empty: sets the RTI baseline per link."""
        return {"rti": self.rti.calibrate() if self.rti else {}}

    # ------------------------------------------------------------------ ingest
    def ingest(self, frame) -> None:
        for hook in self.frame_hooks:
            try:
                hook(frame)
            except Exception:  # noqa: BLE001
                pass
        if isinstance(frame, CsiFrame):
            self._ingest_csi(frame)
        elif isinstance(frame, RadarFrame):
            self._ingest_radar(frame)
        elif isinstance(frame, CellularFrame):
            self.cellular[frame.sensor_id] = frame
            self.cell_hist[frame.sensor_id].append(frame.power_dbfs)
            self.provenance.add(frame.provenance)
        elif isinstance(frame, PoseFrame):
            self.provenance.add(frame.provenance)
            if frame.ground_truth is not None:
                self.pose_gt = frame.ground_truth
                if self.estimator is None:
                    self.pose = frame

    def _ingest_csi(self, f: CsiFrame) -> None:
        grid = GridKey.of(f.n_subcarriers, f.bandwidth_hz, f.csi.shape[0])
        key = f.link_id
        b = self.links.get(key)
        if b is None or b.grid != grid:
            b = LinkBuffer(link_id=key, grid=grid)
            b.fs_est = self.cfg.radio.packet_rate_hz
            self.links[key] = b
        b.t.append(f.t)
        b.csi.append(f.csi)
        b.rssi, b.fc, b.bw, b.provenance = f.rssi_dbm, f.center_freq_hz, f.bandwidth_hz, f.provenance
        b.fixed_gain = bool(f.meta.get("fixed_gain", False))
        b.frames += 1
        if b.frames % 20 == 0:
            b.update_rate()
        self.provenance.add(f.provenance)
        if self.rti is not None:
            self.rti.push(key, f.csi)
        if "truth" in f.meta:
            self.truth = f.meta["truth"]

    def _ingest_radar(self, f: RadarFrame) -> None:
        try:
            node = self.cfg.node(f.sensor_id)
        except KeyError:
            return
        world = sensor_to_world(f.points, node)
        sm = self.static_maps.setdefault(f.sensor_id, StaticMap(self.cfg))
        clusters = cluster_people(world, sm)
        people_xy = [(x, y) for x, y, _ in clusters] + \
                    [t.position[:2] for t in self.tracker.confirmed()]
        sm.update(world, np.array(people_xy) if people_xy else None)
        self.radar_world[f.sensor_id] = world
        self.radar_dets[f.sensor_id] = [Detection(x, y, 0.18, f"radar:{f.sensor_id}") for x, y, n in clusters]
        self.provenance.add(f.provenance)

    # ------------------------------------------------------------------ tick
    def tick(self, now: Optional[float] = None) -> SceneState:
        now = now if now is not None else time.monotonic()
        dt = max(1e-3, now - self._last["tick"])
        self._last["tick"] = now
        p = self.cfg.processing
        motion_th, pres_th = p.motion_threshold, p.presence_threshold
        radar_dets = [d for ds in self.radar_dets.values() for d in ds]
        self.radar_dets = {}
        st = SceneState(t=time.time())
        st.room = {"width": self.cfg.room.width, "depth": self.cfg.room.depth,
                   "height": self.cfg.room.height, "walls": self.cfg.room.walls()}
        st.nodes = [{"id": n.id, "kind": n.kind, "position": n.position, "yaw_deg": n.yaw_deg}
                    for n in self.cfg.nodes]

        # ---- per-link statistics
        best_still, best_pres = None, 0.0
        motions, presences = [], []
        for b in self.links.values():
            if len(b.csi) < max(20, b.fs_est):
                continue
            win = b.window(p.window_s)
            b.motion, b.presence = link_statistics(win, b.fs_est, b.fc, b.fixed_gain)
            motions.append(b.motion)
            presences.append(b.presence)
            if b.presence > best_pres:
                best_pres, best_still = b.presence, b
        link_rows = []
        for l in self.cfg.links:
            b = self.links.get(l.id)
            link_rows.append({"id": l.id, "tx": l.tx, "rx": l.rx,
                              "active": b is not None, "grid": b.grid if b else None,
                              "motion": round(b.motion, 2) if b else None,
                              "presence": round(b.presence, 2) if b else None,
                              "rate_hz": round(b.fs_est, 1) if b else None,
                              "rssi": b.rssi if b else None})
        for k, b in self.links.items():
            if k not in {l.id for l in self.cfg.links}:
                link_rows.append({"id": k, "tx": None, "rx": None, "active": True, "grid": b.grid,
                                  "motion": round(b.motion, 2), "presence": round(b.presence, 2),
                                  "rate_hz": round(b.fs_est, 1), "rssi": b.rssi, "unplaced": True})
        st.links = link_rows
        if motions:
            mot = float(np.median(motions))
            pres = float(np.max(presences))
            st.motion_index = mot
            st.presence = pres > pres_th or mot > motion_th
            st.presence_conf = float(1 - np.exp(-max(pres - 1, 0) / pres_th))
        if radar_dets:
            st.presence = True
            st.presence_conf = max(st.presence_conf, 0.9)

        # ---- vitals: only when someone is present and links are quiet
        if best_still is not None and now - self._last["vitals"] > 2.0:
            self._last["vitals"] = now
            if st.presence and best_still.motion < motion_th and \
                    len(best_still.csi) >= best_still.fs_est * min(20.0, p.vitals_window_s):
                v = vitals_from_csi(best_still.window(p.vitals_window_s), best_still.fs_est)
                self.vitals = Vitals(breathing_bpm=v["breathing_bpm"] if v["breathing_conf"] > 0.3 else None,
                                     breathing_conf=round(v["breathing_conf"], 2),
                                     heart_bpm=v["heart_bpm"] if v["heart_conf"] > 0.5 else None,
                                     heart_conf=round(v["heart_conf"], 2), link_id=best_still.link_id)
            elif not st.presence or best_still.motion >= motion_th:
                self.vitals = Vitals(link_id=best_still.link_id)
        st.vitals = self.vitals

        # ---- occupancy + detections
        self.occ.begin_update()
        dets: List[Detection] = []
        if self.rti is not None and self.links:
            img = self.rti.image()
            img = img * self.rti.peak_mask
            if st.presence:
                self.occ.add_image(img, self.rti.coverage, gain=0.6)
                # WiFi tomography with a handful of links cannot localise reliably (see docs);
                # when a radar is running it only contributes occupancy evidence, not tracks.
                if not self.static_maps:
                    for x, y, s in self.rti.peaks(img, max_peaks=2):
                        dets.append(Detection(x, y, 0.6, "wifi-rti"))
            else:
                self.occ.add_image(np.zeros_like(img), self.rti.coverage)
        for sid, world in self.radar_world.items():
            node = self.cfg.node(sid)
            mask = self.occ.fov_mask(np.asarray(node.position[:2]), node.yaw_deg)
            rd = [(d.x, d.y, 0.25) for d in radar_dets if d.source == f"radar:{sid}"]
            self.occ.add_detections(rd, mask)
        dets.extend(radar_dets)
        self.tracker.update(dets, dt)
        st.tracks = self.tracker.confirmed()
        st.occupancy = self.occ.to_json()
        st.truth_people = self.truth

        # ---- radar display + walls
        if self.radar_world:
            pts = np.concatenate(list(self.radar_world.values()))
            if len(pts) > 400:
                pts = pts[np.random.default_rng(0).choice(len(pts), 400, replace=False)]
            st.radar_points = np.round(pts, 3).tolist()
        if self.static_maps and now - self._last["walls"] > 2.0:
            self._last["walls"] = now
            segs: List[List[float]] = []
            for sm in self.static_maps.values():
                segs.extend(sm.estimate_walls())
            self.walls = segs
        st.walls_estimated = self.walls

        # ---- pose
        if self.estimator is not None and now - self._last["pose"] > 0.5:
            self._last["pose"] = now
            for b in self.links.values():
                n_rx, n_sc = b.csi[-1].shape if b.csi else (0, 0)
                if self.estimator.accepts(n_rx, n_sc) and len(b.csi) >= self.estimator.n_pk:
                    win = np.stack(list(b.csi)[-self.estimator.n_pk:])
                    self.pose = self.estimator.predict(win, b.t[-1], b.provenance, self.pose_gt)
                    break
        if self.pose is not None:
            pf = self.pose
            err = None
            if pf.ground_truth is not None and pf.model != "ground-truth":
                err = float(np.linalg.norm(pf.joints - pf.ground_truth, axis=-1).mean() * 1000)
                self.pose_err_hist.append(err)
            st.pose = {"model": pf.model, "provenance": pf.provenance, "joints": pf.joints,
                       "hypotheses": pf.hypotheses[:8] if pf.hypotheses is not None else None,
                       "ground_truth": pf.ground_truth, "spread_mm": (pf.spread_m * 1000) if pf.spread_m else None,
                       "error_mm": err,
                       "mean_error_mm": float(np.mean(self.pose_err_hist)) if self.pose_err_hist else None,
                       "pose_source": "dataset ground truth" if pf.model == "ground-truth" else "model output"}
        elif self.pose_error:
            st.pose = {"error": self.pose_error}

        # ---- cellular
        if self.cellular:
            sid, cf = next(iter(self.cellular.items()))
            hist = list(self.cell_hist[sid])
            st.cellular = {"sensor": sid, "center_mhz": cf.center_freq_hz / 1e6, "power_dbfs": cf.power_dbfs,
                           "power_hist": hist[-150:], "doppler_hz": cf.doppler_hz,
                           "doppler_db": cf.doppler_power_db, "provenance": cf.provenance}

        # ---- CSI view (one link)
        vb = self.links.get(self.view_link) if self.view_link else None
        if vb is None and self.links:
            vb = max(self.links.values(), key=lambda b: b.presence)
        if vb is not None and len(vb.csi) > 10:
            win = vb.window(2.0)
            vb_raw_n = win.shape[-1]
            s = sanitize(win[:, 0, :])
            amp = np.abs(s)
            step = max(1, amp.shape[1] // 64)
            heat = amp[-100:, ::step]
            heat = heat / max(float(np.percentile(heat, 99)), 1e-9)
            delays, pdp = power_delay_profile(s[-1:], vb.bw)
            n_show = min(len(delays), 64)
            view = {"link": vb.link_id, "grid": vb.grid, "rate_hz": round(vb.fs_est, 1),
                    "amp_heat": np.clip(heat, 0, 1.5), "pdp_m": delays[:n_show] * 299_792_458.0,
                    "pdp": pdp[0, :n_show] / max(float(pdp.max()), 1e-12)}
            if now - self._last["doppler"] > 1.0 and len(vb.csi) > 64:
                self._last["doppler"] = now
                try:
                    vel, tt, P = doppler_spectrogram(vb.window(3.0), vb.fs_est, vb.fc)
                    keep = np.abs(vel) <= 2.0
                    P = P[keep]
                    self._doppler = {"vel": vel[keep][::2], "db": (P - P.max())[::2, -40:]}
                except Exception:  # noqa: BLE001
                    self._doppler = None
            view["doppler"] = self._doppler
            st.csi_view = view

        st.provenance = sorted(self.provenance)
        st.stats = {"links_active": len(self.links),
                    "sources": [{**s.status(), "finished": getattr(s, "finished", False)} for s in self.sources],
                    "tick": self.ticks, "pose_model": (self.estimator.kind if self.estimator else None),
                    "pose_model_report": (self.estimator.report if self.estimator else None)}
        self.ticks += 1
        self.state = st
        return st

    # ------------------------------------------------------------------ run loop
    def start_source(self, src: Source) -> None:
        """Start pumping a source into the engine (call from inside the event loop)."""
        async def pump():
            try:
                async for fr in src.frames():
                    self.ingest(fr)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                src.errors += 1
                src.last_error = f"{type(e).__name__}: {e}"
            finally:
                src.finished = True
        src.finished = False
        self.sources.append(src)
        self._tasks[src.name] = asyncio.create_task(pump())

    def stop_source(self, name: str) -> bool:
        for s in list(self.sources):
            if s.name == name:
                s.stop()
                t = self._tasks.pop(name, None)
                if t:
                    t.cancel()
                self.sources.remove(s)
                return True
        return False

    async def publish_loop(self) -> None:
        period = 1.0 / self.cfg.processing.publish_hz
        while True:
            t0 = time.monotonic()
            st = self.tick()
            msg = {"type": "scene", **st.to_json()}
            self.last_message = msg
            for cb in list(self.subscribers):
                try:
                    r = cb(msg)
                    if asyncio.iscoroutine(r):
                        await r
                except Exception:  # noqa: BLE001
                    pass
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))

    async def run(self, sources: List[Source]) -> None:
        for s in sources:
            self.start_source(s)
        try:
            await self.publish_loop()
        finally:
            for s in list(self.sources):
                self.stop_source(s.name)
