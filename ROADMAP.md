# Roadmap

## Research problems (open, measurable)

Each problem comes with the baseline it has to beat; see [BENCHMARKS.md](BENCHMARKS.md).

1. **Choosing the right hypothesis.** On unseen people, at least one of our diffusion model's 8
   pose samples beats the mean-pose baseline (165 vs 185 mm), but its single best guess does not
   (190 mm). Build a selector, for example a learned scorer, temporal consistency across frames or
   bone-length plausibility, that closes this gap.
2. **Calibrated uncertainty under shift.** The fraction of joints inside the 2σ range falls from
   89 % (familiar people) to 73 % (unseen people). Calibrate it, for example with temperature on
   the diffusion noise, conformal prediction or ensembles, so the model knows when it is wrong.
3. **Self-supervised pretraining (JEPA-style)** on unlabelled CSI, including our own Pi
   recordings, then fine-tuning for pose and activity. Does it help the cross-room split?
4. **Cross-room transfer (MM-Fi E01 → E04).** Test-time adaptation and environment-invariant
   features.
5. **Commercial cellular downlink sensing with a $40 receiver.** Presence, activity and breathing
   from Airtel/Jio LTE bands 5 and 8 (RTL-SDR) with real measurements. As far as our literature
   check found, published cellular pose and health systems use operator-controlled 5G
   infrastructure (SRS/PRS); passive reception of commercial downlink at this cost is the gap.
6. **WiFi + LTE fusion.** Does adding the tower link improve presence and activity over the Pi
   links alone, especially when the WiFi links are quiet?
7. **Sim-to-real with Sionna RT.** The simulation side is done (`sim/`). Next, record one real
   room with the Pis ([protocol](docs/SIM2REAL_PROTOCOL.md)) and measure the gap. Open
   sub-problems:
   - **Track motion, not position.** A standing person is not observable with 1 AP + 2 Pis at
     80 MHz (BENCHMARKS.md), but Doppler from a walking person matches theory to 1.2 Hz. Build a
     Doppler-based tracker on simulated walks.
   - **Twin calibration.** Tune the twin's materials and device positions to the real empty-room
     capture (step 6's simulated site survey depends on it).
   - **Differentiable sensing targets.** Sionna RT 2.2's `RCSSolver` cannot be differentiated;
     contribute an upstream fix or a local linearisation (Gauss–Newton over path lengths).
8. **Few-link localisation.** Tomography with 2–6 links is coarse (~1 m). Multi-band, motion or
   learned priors?

## Engineering milestones

- [x] Physics simulator (WiFi multipath, radar, LTE downlink through the room)
- [x] Parsers: Nexmon (old + new formats), ESP32 ADR-018 and esp-csi, TI mmWave TLV, RTL-SDR
- [x] LTE receiver: PSS/SSS cell search, CFO correction, CRS channel estimation
- [x] Engine: presence and motion statistics, vitals, tomography, radar walls, Kalman tracker
- [x] Dashboard (three.js, works offline) + REST/WebSocket API
- [x] MM-Fi pipeline, regression and diffusion models, leak-free benchmarks
- [ ] First real captures: Pi 3B+/Pi 5 Nexmon in a real room; RTL-SDR LTE band 5/8
- [ ] Synchronised recording tool: CSI + LTE + phone video with automatic 2D/3D pose labels
- [ ] Open dataset release v0 (with consent and anonymisation)
- [ ] Temporal models (sequence of windows instead of a single window)
- [ ] Wideband SDR support (HackRF / bladeRF): 20 MHz LTE and 5G NR SSB
- [ ] Docker image and Raspberry Pi image

## Good first issues

- Add a `tarang record` CLI command (the API already supports recording)
- A dashboard panel that plots LTE cell ID, CFO and lock quality
- Port the coherence gate from `dsp/csi.py` into the engine
- Add Windows instructions with screenshots to docs/HARDWARE.md
