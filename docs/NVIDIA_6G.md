# Tarang × NVIDIA 6G / Aerial Developer Program

This page tracks Tarang's work with NVIDIA's 6G research tools: what was set up, what we plan to build with it, and where things stand.

_Last updated: 19 Dec 2026_

---

## Summary

Tarang joined the **NVIDIA 6G Developer Program** to use **Sionna RT**, NVIDIA's open-source, differentiable radio ray tracer, for generating synthetic channel data. The aim is to fix Tarang's main bottleneck, the lack of labelled data, by training sensing models on simulated indoor scenes and measuring how well they transfer to real captures.

## Program registration

| Item | Details |
|---|---|
| Program | NVIDIA 6G Developer Program (NVIDIA AI Aerial) |
| Applicant role | Researcher: Non-Academic |
| Applicant | Om Jindal ([GitHub](https://github.com/kingmask420), [LinkedIn](https://www.linkedin.com/in/om-jindal/)) |
| Status | Access granted to the Aerial software, docs and developer forum |
| Stated purpose | Extend Tarang's sensing pipeline toward 6G integrated sensing and communication (ISAC) research, especially GPU-accelerated signal processing and learned sensing models, and share results openly |

## What the program provides

| Component | What it is | Use for Tarang |
|---|---|---|
| [Sionna](https://developer.nvidia.com/sionna) (incl. Sionna RT) | Open-source, GPU-accelerated library for link-level simulation, with a differentiable ray tracer | **Primary tool.** Synthetic CSI and channel impulse responses for indoor scenes |
| [Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran) | Software 5G/6G base station on GPUs | Not now; needs data-centre GPUs and radio hardware |
| [Aerial Framework](https://github.com/NVIDIA/aerial-framework) | Building blocks for the RAN stack | Not now |
| [Aerial Omniverse Digital Twin](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/aerial/collections/aerial-omniverse-digital-twin) | City-scale network digital twin | Later, if moving beyond room scale |
| [Documentation](https://docs.nvidia.com/aerial/) | Aerial and Sionna docs | Reference |
| [Aerial Forum](https://forums.developer.nvidia.com/c/accelerated-computing/aerial/674) | Developer forum monitored by NVIDIA engineers and solution architects | Questions and progress updates |

## Community

- **Forum thread:** "Introducing Tarang: open-source WiFi/LTE/mmWave sensing, planning Sionna RT for sim-to-real", in the Aerial Forum. It introduces the project and asks two open questions:
  1. How should moving people be represented in a Sionna RT scene (simple meshes or more detailed models) so the channel responses are useful for WiFi sensing?
  2. Are there examples or best practices for producing 20/40/80 MHz WiFi-style CSI from Sionna RT channel impulse responses, to match Nexmon captures?
- **Related threads worth following:**
  - [Exploring 28 GHz mmWave ray-tracing & custom antenna modeling with Sionna RT](https://forums.developer.nvidia.com/t/exploring-28-ghz-mmwave-ray-tracing-custom-antenna-modeling-with-nvidia-sionna-rt/392177)
  - [Evaluation metrics for synthetic vs. real data](https://forums.developer.nvidia.com/t/evaluation-metrics-for-synthetic-vs-real-data/353791)
  - [Easier way for camera + channel co-simulation in Sionna](https://forums.developer.nvidia.com/t/easier-way-for-camera-channel-co-simulation-in-sionna-or-other-nvidia-tools/392490)
  - [Seven open 6G research projects: Sionna RT digital twins, AI-RAN and FPGA co-design](https://forums.developer.nvidia.com/t/seven-open-6g-research-projects-sionna-rt-digital-twins-ai-ran-and-fpga-co-design/392525)

## Plan: Sionna RT sim-to-real

**Why.** Real WiFi CSI datasets with good labels are small and tied to specific rooms and hardware. A ray tracer can generate unlimited labelled data with known ground truth (positions, poses, room geometry).

**How.**

1. **Single-link baseline:** model one room in Sionna RT with one WiFi transmitter and receiver. Move a box-shaped "person" along a known path, record the channel impulse response over time, and plot how it changes.
2. **WiFi-style CSI:** convert simulated responses into 20/40/80 MHz subcarrier CSI matching Nexmon's format, so simulated and real data share one input pipeline.
3. **Real comparison:** capture the same room and path with the Raspberry Pi (Nexmon) and compare the simulated and real CSI.
4. **Synthetic dataset:** generate scenes with varied rooms, materials and people, with labels, stored under `sim/`.
5. **Sim-to-real benchmark:** train on synthetic data, test on real captures, and report the gap with clear metrics. Then try closing it with domain randomisation and fine-tuning on a little real data.
6. **Inverse modelling (stretch):** use Sionna RT's differentiability to estimate room and object properties from measured signals, a step toward reconstructing 3D space from radio alone.

**Hardware.** Development on an NVIDIA GPU (local or Colab); real captures on Raspberry Pi (Nexmon CSI), ESP32, RTL-SDR (passive LTE) and mmWave radar as in the main project.

## Results so far (Dec 2026)

All of this runs on a CPU (2 cores, no GPU). Code: [`sim/`](../sim/README.md).

**Step 1: single-link baseline (validated against geometry).** A person walks known paths
through a 5 × 4 m concrete room with one AP and one Pi, at 5.21 GHz and 80 MHz.

| Check | 3GPP human target | box-shaped body |
|---|---|---|
| Shadowing when crossing line of sight | 16.1 dB, peaking 7 cm from the line, 0 dB beyond 1 m | 17.6 dB |
| Doppler peak vs. bistatic theory (median error) | **1.2 Hz** | 12.6 Hz |
| Doppler energy within ±3 Hz of theory | **58 %** | 6 % |
| Peaks above 30 Hz (unphysical wall–body–wall mirror echoes) | 0 % | 17 % |
| Echo path length vs. geometry (resolution 3.75 m) | 1.1 m | 5.4 m |

**Step 2: Nexmon-format CSI.** Simulated channels pass through a chip model: noise, AGC
jitter, random phase, timing offset and int16 output. The resulting `.pcap` files are read by
Tarang's real Pi parser exactly (0 error) and accepted by `tarang check-pcap`. Phase
sanitisation cuts the chip's phase error from 0.68 rad to 0.024 rad. The motion statistic
separates walking from an empty room by 7.3× at 80 MHz, 4.1× at 40 MHz and 2.3× at 20 MHz.

**Answers to our two forum questions:**

1. *How to represent moving people.* Use Sionna RT 2.2's **3GPP TR 38.901 "human" sensing
   target** (`TR38901SensingTarget`, traced by `RCSSolver`) rather than a mesh. Mesh bodies fail
   in two ways:
   - Flat boxes act as mirrors and create strong wall–body–wall echoes at the maximum Doppler
     2v/λ.
   - Smooth curved meshes return almost no specular paths, and their diffuse echoes are not
     phase-coherent from packet to packet.

   Also, don't rotate a loaded mesh with `obj.orientation`: in 2.2 its normals don't follow.
2. *20/40/80 MHz WiFi CSI from Sionna.* Evaluate `Paths.cfr()` at **baseband** offsets
   (subcarrier index × 312.5 kHz), not absolute frequencies; the path coefficients already carry
   the carrier phase. Then apply a chip model (see `sim/nexmon_format.py`) to match Nexmon
   captures.

**A finding about the hardware: a person standing still is hard to locate with 1 AP + 2 Pis.**
Commodity WiFi chips report CSI with an unknown gain, phase and timing offset per packet. To
compare a packet with the empty room, those must be removed, and removing them also removes
the part of the person's echo that looks like the room's static channel. At 80 MHz (3.75 m
resolution) in a 5 m room, that is most of it.

We tried, in order:
- plain alignment
- an alignment-free power method
- a joint fit of gain, timing and echo, which recovers the echo's extra path length to a 1.1 m
  median (30 % within 0.5 m)

Even so, intersecting the per-receiver ellipses gives about 1.9 m median error, worse than
guessing the room centre. Two receivers also leave a mirror ambiguity, because the two ellipses
share the AP as a focus and usually cross twice.

**Steps 4–6: benchmark in unseen rooms** ([BENCHMARKS.md](../BENCHMARKS.md#simulated-rooms-sionna-rt-presence-and-localisation-in-rooms-never-seen-in-training)).
40 random rooms; 32 train and 8 test.

- **Presence transfers:** AUC 1.0 in unseen rooms, all occupied samples detected, 0.4 % false
  alarms.
- **Static localisation with 2 Pis:** centre guess 1.52 m. Fingerprinting trained in other
  rooms 1.61 m, back-projection + CNN 1.43 m, and fingerprinting with a same-room survey 1.30 m.
- **Digital-twin "simulated site survey"** (step 6): **1.18 m, 40 % within 1 m**, against
  1.77 m / 18 % for the centre guess in the same rooms; with 3 receivers 1.12 m / 45 %. This is
  an upper bound in simulation, because the twin is the generator; step 3 will measure the real
  gap.

Next directions: track a *moving* person by Doppler (accurate in step 1), and measure the
sim-to-real gap with a real capture.

## Status

| Step | Status |
|---|---|
| Join NVIDIA 6G Developer Program | ✅ Done |
| Get Aerial and Sionna access | ✅ Done |
| Introduce Tarang on the Aerial Forum | ✅ Done |
| Install Sionna and run the RT tutorials | ✅ Sionna RT 2.2.1 runs on CPU too; `sim/sionna_smoke.py` gives 256-subcarrier CSI for one link in ~1 s |
| Single-link baseline (step 1) | ✅ `sim/step1_baseline.py`, validated against geometry |
| WiFi-style CSI conversion (step 2) | ✅ `sim/step2_nexmon.py`, byte-exact Nexmon `.pcap` |
| Simulated vs. real comparison (step 3) | 🟡 Tools ready (`sim/real_capture.py`, [protocol](SIM2REAL_PROTOCOL.md)); needs a capture with the Pis |
| Synthetic dataset in `sim/` (step 4) | ✅ `sim/dataset.py`: 40 rooms × 120 positions × 3 receivers |
| Sim-to-real benchmark (step 5) | 🟡 Benchmark in unseen simulated rooms done; the real half needs the step-3 capture |
| Inverse modelling (step 6) | 🟡 Not differentiable in Sionna RT 2.2 (`RCSSolver`); done as a gradient-free "simulated site survey" (`sim/step6_twin_survey.py`) |
| Post results to the forum thread | ⬜ |
| GTC poster submission (next call) | ⬜ |

## Related NVIDIA programs

- **NVIDIA Developer Program:** tools, SDKs, NGC catalog, free DLI course pass
- **Jetson AI Lab Research Group:** open community for edge ML; monthly calls anyone can join
- **GTC poster program:** selection-based; for presenting Tarang's sim-to-real results once they exist