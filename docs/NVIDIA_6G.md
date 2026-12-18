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

## Status

| Step | Status |
|---|---|
| Join NVIDIA 6G Developer Program | ✅ Done |
| Get Aerial and Sionna access | ✅ Done |
| Introduce Tarang on the Aerial Forum | ✅ Done |
| Install Sionna and run the RT tutorials | ✅ Sionna RT 2.2.1 runs on CPU too; `sim/sionna_smoke.py` gives 256-subcarrier CSI for one link in ~1 s |
| Single-link baseline (step 1) | ⬜ Next |
| WiFi-style CSI conversion (step 2) | ⬜ |
| Simulated vs. real comparison (step 3) | ⬜ |
| Synthetic dataset in `sim/` (step 4) | ⬜ |
| Sim-to-real benchmark (step 5) | ⬜ |
| Post results to the forum thread | ⬜ |
| GTC poster submission (next call) | ⬜ |

## Related NVIDIA programs

- **NVIDIA Developer Program:** tools, SDKs, NGC catalog, free DLI course pass
- **Jetson AI Lab Research Group:** open community for edge ML; monthly calls anyone can join
- **GTC poster program:** selection-based; for presenting Tarang's sim-to-real results once they exist