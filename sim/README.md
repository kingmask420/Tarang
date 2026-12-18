# sim/ — Sionna RT sim-to-real for WiFi sensing

Ray-traced WiFi channels of rooms with a person in them, turned into byte-exact Raspberry Pi
(Nexmon) captures, a labelled synthetic dataset, a benchmark in unseen rooms, and the tools to
compare with real captures. This is the plan in [docs/NVIDIA_6G.md](../docs/NVIDIA_6G.md).

```
pip install sionna-rt matplotlib        # Sionna RT 2.2 runs on CPU (Mitsuba LLVM); a GPU is optional
```

| Step | Script | What it does | Time (2 CPU cores) |
|---|---|---|---|
| 0 | `sionna_smoke.py` | one link in a box room → 256-subcarrier CSI | 1 s |
| 1 | `step1_baseline.py` | a person walks known paths; validates shadowing, Doppler and echo delay against geometry | 10 min |
| 2 | `step2_nexmon.py` | chip impairments + int16 → `.pcap` read by Tarang's real parser; motion detection | 1 min |
| 3 | `real_capture.py` | record a labelled capture with the Pis; compare with the room's twin ([protocol](../docs/SIM2REAL_PROTOCOL.md)) | 1 h on site |
| 4 | `dataset.py` | 40 domain-randomised rooms × 120 positions × 3 receivers | 1 h |
| 5 | `step5_benchmark.py` | localisation and presence in unseen rooms (2 or 3 receivers) | 10 min |
| 6 | `step6_twin_survey.py` | "simulated site survey": locate a person with the room's digital twin | 3 min/room |

## Results (details in [BENCHMARKS.md](../BENCHMARKS.md) and [docs/NVIDIA_6G.md](../docs/NVIDIA_6G.md))

- **Step 1:** Doppler matches bistatic theory to 1.2 Hz, and line-of-sight shadowing is 16 dB,
  but only within about 10 cm of the line. A box-shaped body fails the same checks.
- **Step 2:** byte-exact Nexmon `.pcap` files; walking is 7.3× above an empty room at 80 MHz.
- **Step 5,** 8 unseen rooms: presence detection AUC 1.0 (0.4 % false alarms). Locating a person
  standing still with 1 AP + 2 Pis is barely better than guessing the room centre (1.43 vs
  1.52 m median).
- **Step 6:** a site survey done in the room's digital twin reaches 1.18 m (40 % within 1 m) vs.
  1.77 m for the centre guess. That is an upper bound until step 3.
- `real_capture.py demo` → `evaluate` runs the full real-capture chain on a simulated session.

Building blocks: `room.py` (rooms, person models, channels), `nexmon_format.py` (chip model and
pcap), `localize.py` (calibration, alignment, delay profiles, back-projection).

## Modelling notes (lessons from building this)

- **Use the 3GPP human target, not a mesh.** `room.py` defaults to the 3GPP TR 38.901 Rel-19
  ISAC "human" sensing target: an absorbing body with a coherent scattering point, traced by
  Sionna's `RCSSolver`. Mesh people behave badly in a ray tracer:
  - Flat boxes act as mirrors: walls bounce the signal back and forth via the body, producing
    strong echoes at the maximum Doppler 2v/λ (17% of spectrogram peaks above 30 Hz in step 1).
  - Smooth curved meshes produce almost no specular paths, so their echoes come only from
    Monte-Carlo diffuse scattering, which is not phase-coherent between packets.
- **Don't rotate a loaded mesh** with `obj.orientation`: in Sionna RT 2.2 that leaves its face
  normals pointing the old way and silently breaks specular reflections. Bake the rotation into
  the scene XML instead (done in `room.py`).
- **Baseband frequencies:** `Paths.cfr()` expects frequencies relative to the carrier, because
  the path coefficients already contain the carrier phase. Passing absolute frequencies applies
  it twice.
- **Delay profiles:** zero-pad the IFFT in natural subcarrier order (−N/2…N/2−1), not after
  `ifftshift`.
- **Gradients:** the `RCSSolver` is not differentiable in Sionna RT 2.2 (reverse mode needs a
  loop-iteration hint inside the solver; forward mode fails). Step 6 therefore does a gradient-free
  search over the twin.

Outputs go to `sim/out/` and datasets to `sim/data/`. Both are git-ignored, apart from the
summary JSON files and figures quoted in the docs.
