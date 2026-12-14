# Architecture

## Where it comes from: the RuView review

Three research agents reviewed RuView (ruvnet/RuView, shallow clone, December 2026, about 4,000
files). Each covered one area: system architecture, signal processing and ML, and multi-modal
RF / world model. Their findings shaped this design.

**What RuView does well, and we kept:**

- **Fixed-header binary CSI frames.** We read RuView's ESP32 ADR-018 frames directly in
  `sources/esp32.py`.
- **The "grid key" rule.** Frames with different subcarrier grids (20, 40 or 80 MHz) never
  share a processing window. See `dsp/csi.py::GridKey`.
- **Messaging.** One JSON message per tick over a WebSocket, with REST for snapshots and control.
- **Honest source labels.** Every value says whether it is live, replay or simulated, and client
  simulation is off by default.
- **Front-end signal processing:** Hampel filtering (vitals), linear phase detrending,
  null/guard-subcarrier removal and band-limited vitals. The coherence score is implemented in
  `dsp/csi.py` but not yet wired into the engine.
- **Concepts** from its world-model and fusion crates: an explicit UNKNOWN state, provenance on
  every element, and inverse-variance fusion.

**What the council found missing or synthetic, and we rebuilt:**

| RuView | Finding | Tarang |
|---|---|---|
| Pose skeleton in the sensing server | procedurally animated from sine waves; `pose_keypoints` is never set | pose comes only from a trained model's output or from dataset ground truth |
| "Signal field" heatmap | not spatial: subcarrier variance drawn on a ring | real tomographic image + radar evidence on a room grid, with an UNKNOWN state |
| Nexmon / Raspberry Pi | the only parser reads frame control as 2 bytes, which shifts every later field; no server path | correct parser (old and new magic), pcap reader, live UDP from a stdlib Pi agent |
| Cellular | no SDR, LTE or passive-radar code | RTL-SDR power + fluctuation Doppler (receive only); interface ready for a coherent reference channel |
| TI / Infineon radar | only hobby UART vitals modules | TI out-of-box-demo TLV parser, live and replay, wall estimation and people clustering |
| MM-Fi pose | 2D keypoints; random-split numbers leak; no uncertainty | 3D joints, sequence-level splits, cross-environment protocol, diffusion hypotheses with calibration metrics |
| Simulator | UI mocks are sine waves (the physics one is in Rust) | NumPy multipath simulator with impairments, radar and SDR, used by the tests |

## Data flow

```
sources ──frames──▶ SceneEngine.ingest ──▶ per-link ring buffers (grid-keyed)
  simulator            │                     ├─ motion / presence statistics (vs noise floor)
  nexmon pcap / UDP    │                     ├─ vitals (motion-gated, 20–30 s)
  esp32 (ADR-018/CSV)  │                     ├─ RTI shadowing image ─┐
  ti_radar             ├─ radar → world ─▶ static map → walls      │
  cellular_sdr         │                  people clusters ───────┐ │
  mmfi replay          │                                         ▼ ▼
  recording            │                              tracker (Kalman) + occupancy grid
                       └─ pose window ─▶ PoseEstimator (regressor / diffusion)
SceneEngine.tick (publish_hz) ─▶ SceneState ─▶ WebSocket /ws/scene ─▶ dashboard
```

## Key design decisions

1. **Self-calibrating statistics.** Each link's motion statistic is the energy from 2 to 30 Hz;
   its presence statistic is the energy from 0.15 to 2 Hz. Both are divided by the noise floor
   measured near Nyquist, a band that human movement cannot reach at these packet rates. An
   empty room reads about 1, a still breathing person 18–380 (presence), and a walking person
   13–37 (motion). No empty-room calibration is needed.
2. **WiFi tomography is evidence, not truth.** With 6 links, multipath means a person anywhere
   in the room changes every link. Measured localisation is about 0.9–2.8 m, so tomography only
   feeds the occupancy grid and never creates tracks while a radar runs.
3. **Radar static map.** Static returns go into a slowly decaying evidence grid. Points near
   detected people are excluded, because a still person also has zero Doppler. Walls come from
   sequential RANSAC with gap splitting. People are clusters of points that are moving or that
   do not fall on dilated static cells.
4. **Pose uses a regression anchor plus a diffusion residual.** The best estimate is the
   deterministic anchor, so it is never worse than plain regression. The K diffusion samples
   model the spread around it, giving an uncertainty that can be calibrated.
5. **Provenance survives replay.** A recording of simulated data replays as "simulated"; a
   recording of live data replays as "replay".

## Adding a sensor

Subclass `sources.base.Source` and implement `async frames()` yielding `CsiFrame`, `RadarFrame`,
`CellularFrame` or `PoseFrame`. Then register the class in `sources/registry.py`. The engine
already handles each of these frame types.
