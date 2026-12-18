# Tarang (तरंग)

> *Tarang* means "wave" in Sanskrit and Hindi. **See the world through radio waves**: people,
> motion, breathing and rooms, sensed from WiFi, the Airtel/Jio LTE towers your phone already
> talks to, and mmWave radar. No cameras.

[![tests](https://github.com/kingmask420/Tarang/actions/workflows/ci.yml/badge.svg)](https://github.com/kingmask420/Tarang/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Open, reproducible radio sensing on cheap hardware.** Raspberry Pi WiFi CSI, passive LTE from
the towers your phone uses, and mmWave radar, fused into one live 3D scene, with benchmarks you
can rerun and a roadmap of open research problems.

[Benchmarks](BENCHMARKS.md) · [Roadmap & open problems](ROADMAP.md) · [Contributing](CONTRIBUTING.md) · [Hardware](docs/HARDWARE.md) · [Architecture](docs/ARCHITECTURE.md) · [How it was built (human + AI)](docs/AI_CONTRIBUTION.md) · [NVIDIA 6G / Sionna RT sim-to-real](docs/NVIDIA_6G.md)

![dashboard](docs/dashboard_sim.png)

Tarang reconstructs a live 3D picture of a room from radio signals only, with no cameras. It
fuses three kinds of input:

- **WiFi channel state information (CSI)**, from Raspberry Pis running Nexmon, or from ESP32 boards
- **mmWave radar point clouds**, from TI IWR6843-class boards
- **Passive cellular (LTE) channel sensing** from the towers your phone uses (Airtel, Jio, ...),
  with an RTL-SDR: the receiver locks onto the cell and measures the tower → room → SDR channel
  from LTE's public reference signals (receive only; no user data is decoded)

The result is a single scene: people's positions, motion, breathing, an occupancy map, wall
estimates and 3D pose. It is shown in a three.js dashboard and streamed over a WebSocket API.

The project is the "master version" of the ideas in
[RuView](https://github.com/ruvnet/RuView) (MIT / Apache-2.0). It keeps RuView's good contracts
and rebuilds the parts our research council found missing or simulated; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Every value carries a **provenance tag**: `simulated`, `replay` or `live`. The dashboard shows
these tags as badges, so simulated numbers are never presented as measurements. Pose is only
ever drawn from a model's output or from dataset ground truth, never animated.

## Quick start (no hardware needed)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"                                # or: pip install -e .   (no torch / serial / SDR)
tarang serve --config configs/demo_sim.yaml           # open http://127.0.0.1:8000
```

The demo is a physics simulator of a 5 × 4 m room: two people, four WiFi nodes (6 links), one
radar and one SDR. Its CSI comes from a multipath model (line of sight, wall reflections, moving
body scatterers with breathing and heartbeat, body shadowing, and real chip impairments such as
random phase and timing offsets). The pipeline does not know the people's positions or breathing
rates. The dashboard shows the true values as ghosts so you can judge the estimates.

## Running with real data

| What you have | Command |
|---|---|
| MM-Fi dataset (WiFi CSI + 3D pose) | `tarang serve --mmfi D:/data/mmfi --envs E01 E04 --pose-model models/pose_diffusion.pt` |
| A Nexmon capture from a Pi | `tarang check-pcap capture.pcap` then `tarang serve --pcap capture.pcap --link router-pi3b` |
| Live Pis (Nexmon) / ESP32 nodes | `tarang serve --config configs/home_pi.yaml --host 0.0.0.0` plus `tools/pi/setup_nexmon_csi.sh` on each Pi |
| A TI radar / RTL-SDR | add a `ti_radar` / `cellular_sdr` source to the config (see `configs/home_pi.yaml`) |
| A recording | dashboard → *Start recording*, later `tarang serve --recording rec.jsonl.gz` |

Hardware setup for the Pi 3B+, Pi 5, iPhone X, S23, radar and SDR is in
[docs/HARDWARE.md](docs/HARDWARE.md).

## Cellular (LTE) sensing

```bash
# capture 10 s of an LTE downlink (RTL-SDR, 1.92 MS/s; pick a band your SDR reaches, see docs/HARDWARE.md)
rtl_sdr -f 881500000 -s 1920000 -g 30 -n 19200000 jio_b5.cu8
tarang lte-scan jio_b5.cu8                       # cell ID, CFO, channel SNR
tarang serve --lte-file jio_b5.cu8 --lte-freq 881.5e6      # or --lte-live
```

How it works (`sources/lte.py`, 3GPP TS 36.211):

1. A cyclic-prefix and reference-signal frequency estimate corrects the SDR's oscillator error.
2. PSS/SSS cell search finds the cell ID and frame timing.
3. Each 0.5 ms slot is FFT'd and divided by the cell's known CRS, giving the channel on 24
   subcarriers (1.08 MHz).
4. The result is averaged to 100 Hz and fed to the same engine as WiFi.

Motion bands scale with the carrier frequency. In simulation, through the demo room, it finds the
cell, recovers the channel exactly, sees a still person at about 40× the noise floor, and reads
breathing within about 0.2 /min. Spatial resolution at 1.08 MHz is about 140 m, so cellular gives
presence, motion and vitals, not geometry. Wideband SDRs (20–100 MHz) are the path to cellular
ranging.

## Pose research (MM-Fi)

```bash
tarang prepare-mmfi D:/data/mmfi data/cache --envs E01 E04          # .mat -> fast .npz (once)
tarang train data/cache --train-envs E01 --test-envs E04 --model diffusion --epochs 40 --out models/pose_diffusion.pt
tarang train data/cache --train-envs E01 --test-envs E01 --model regressor --out models/pose_reg_inenv.pt   # in-room reference
```

The evaluation is leak-free: splits are always by whole sequence, never by frame. It reports:

- MPJPE, PA-MPJPE and PCK@50/100/150 mm, against a mean-pose baseline
- For the diffusion model: min-of-K error, sample spread, how well the spread tracks the actual
  error (Spearman correlation), and 2σ coverage

See [docs/RESEARCH.md](docs/RESEARCH.md).

## What works, measured

These figures come from `tarang bench-sim --seconds 60 --seeds 3` on the simulated room. They
are simulated: real rooms will differ and must be measured on real recordings.

| Capability | Result (simulated) | Notes |
|---|---|---|
| Presence (WiFi) | 100 % of ticks correct | noise-floor-referenced statistic; no empty-room calibration needed |
| Breathing rate (WiFi, person still) | median error ≈ 1 breath/min (1 or 2 people) | Butterworth + Welch peak, motion-gated; needs 20–30 s of stillness |
| Heart rate (WiFi) | experimental | shown only when confidence > 0.5; often unreliable on a 1×1 link |
| Position, radar + WiFi | median 3–5 cm; p90 0.15 m with 1 person, ≈ 1 m with 2 | p90 with 2 people is set by moments when one person is outside the single radar's ±60° view |
| Position, WiFi only (6 links) | median ≈ 0.9 m, rarely confirmed | physical limit of tomography with few links; shown as coarse occupancy |
| Walls from radar | back wall, side walls and interior obstacle recovered within ≈ 5–10 cm | RANSAC on persistent static returns; people are excluded |
| 3D pose | from a trained model on MM-Fi-shaped CSI (3 × 114) | Pi CSI (1 × 256) needs its own labelled data |
| LTE cellular link (simulated tower) | cell found, CFO within 2 Hz, breathing 15.3 vs 15.1 /min | 1.08 MHz gives no ranging; presence + vitals only |

## Layout

```
tarang/
  sources/   simulator, nexmon (pcap + live UDP), esp32, ti_radar, cellular (RTL-SDR), mmfi, registry
  dsp/       CSI sanitisation, Hampel, power-delay profile, motion statistics, vitals, Doppler, MUSIC ToF/AoA
  mapping/   radio tomographic imaging, radar static map + wall RANSAC, fused occupancy grid
  tracking/  multi-target Kalman tracker
  ml/        CSI transformer encoder, regression + diffusion pose heads, MM-Fi prep, training, metrics
  engine.py  fuses everything into a SceneState each tick
  server/    FastAPI REST + WebSocket
  dashboard/ three.js 3D scene + live panels (three.js is bundled, so it works offline)
tools/pi/    nexmon_agent.py (pure stdlib) + setup_nexmon_csi.sh
configs/     demo_sim.yaml, home_pi.yaml
tests/       32 tests: parsers, DSP, mapping, tracking, engine accuracy, server, ML
```

## Security

- The server binds to 127.0.0.1 by default. With `--host 0.0.0.0` (needed for live Pis), set an
  access token, `TARANG_TOKEN=...`, before starting. Control endpoints then need the
  `X-Tarang-Token` header, and the dashboard is opened as `http://host:8000/?token=...`.
- The WebSocket rejects pages from other origins.
- Models can only be loaded from `./models` (`TARANG_MODELS`), and are loaded with
  `torch.load(weights_only=True)`, which never unpickles code.
- Recordings can only be written to `./recordings` (`TARANG_RECORDINGS`).
- UDP node ids are validated, and all dashboard text is HTML-escaped.

## API

The WebSocket at `ws://host:8000/ws/scene` sends one JSON `scene` message per tick (10 Hz by
default). Its fields are `presence`, `motion_index`, `vitals`, `tracks`, `occupancy`,
`walls_estimated`, `radar_points`, `pose`, `cellular`, `csi_view`, `links`, `provenance`,
`truth_people` (simulator only) and `stats`. Non-finite numbers are sent as `null`.

The REST API lives under `/api/v1/`: `health`, `scene`, `config`, `sources` (GET/POST/DELETE),
`calibrate`, `view`, `record/start` (`{"name": "x.jsonl.gz"}`), `record/stop` and `pose-model`
(`{"name": "x.pt"}`).

## Safety and ethics

- Receive only on cellular bands. Never transmit, jam or decode subscriber content.
- Sniff only WiFi networks you own or are authorised to use. The CSI tools keep channel
  measurements and discard packet payloads.
- Recordings of people, including phone video used for pose labels, need consent and an IRB
  determination.
- A room's layout is sensitive. Anonymise layouts before sharing any dataset.

## Contributing

Pick a problem from [ROADMAP.md](ROADMAP.md), or record data with a Pi or an RTL-SDR in your own
room. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to add hardware, models and results.
Every benchmark number comes with the command that reproduces it.

License: MIT. Bundled three.js is MIT (see `tarang/dashboard/vendor/three/LICENSE`).
Tarang was designed and built by its project lead together with Claude (Anthropic); see
[docs/AI_CONTRIBUTION.md](docs/AI_CONTRIBUTION.md).
