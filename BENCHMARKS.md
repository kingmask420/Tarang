# Benchmarks

Every row can be reproduced with the command shown. Lower is better for errors (mm); higher is
better for PCK, Spearman correlation and coverage.

## WiFi CSI → 3D pose (MM-Fi)

Data: MM-Fi WiFi CSI (3 antennas × 114 subcarriers × 10 packets), 17 joints in Human3.6M order.
Splits are by whole sequence, subject or environment, never by frame.

| Protocol | Model | MPJPE | PA-MPJPE | PCK@100 mm | Mean-pose baseline | Best of 8 samples | Spread–error ρ | 2σ coverage |
|---|---|---|---|---|---|---|---|---|
| in-room (E01, held-out sequences) | diffusion v1 | **180** | 110 | 0.36 | 207 | 170 | +0.28 | 0.89 |
| unseen people (E01 S01–08 → S09–10) | diffusion v1 | **190** | 106 | 0.25 | 185 | 165 | +0.16 | 0.73 |
| unseen room (E01 → E04) | diffusion v1 | pending (E04 download) | | | | | | |

Reproduce:

```bash
tarang prepare-mmfi <MMFi root> data/cache --envs E01
tarang train data/cache --train-envs E01 --test-envs E01 --model diffusion --epochs 15 --lr 5e-4
# cross-subject: see scripts in docs/RESEARCH.md
```

What the results say:

- WiFi CSI carries real but limited pose information. The model beats the mean pose by 13 % on
  familiar people and does not beat it on unseen people.
- The best of 8 samples is good even on unseen people, so the information is there; picking the
  right sample is the open problem (ROADMAP item 1).
- Uncertainty is informative but becomes overconfident under the shift to new people (coverage
  0.89 → 0.73; ROADMAP item 2).

Training cost: about 65 s per epoch on 2 CPU cores, 3.5 M parameters.

### Diagnosis: why the cross-subject result fails (2026-12-13)

Test set: E01 subjects S09–S10. Model selection uses held-out subject S08, never the test set.
"Root-relative" means the pelvis is subtracted, so where the person stands is ignored.

| Predictor | Absolute MPJPE | Root-relative MPJPE |
|---|---|---|
| Mean training pose (no WiFi at all) | 185 | **111** |
| Diffusion v1 anchor (single-frame amplitude) | 190 | 122 |
| Small transformer, per-frame standardisation | 197 | 121 |
| + causal per-sequence normalisation of CSI | 186 | 114 |
| + 3 frames of context | 192 | 116 |
| Temporal smoothing of v1 predictions (15 frames) | 179 | 116 |
| *Oracle: mean pose of the true activity* | – | *74* |

Findings:

1. With CSI amplitude from one room and 8 training subjects, no model we tried beats the mean
   pose on root-relative error for unseen people. The best epoch is almost always epoch 0–2:
   the models learn subject-specific patterns that do not transfer.
2. Knowing only the activity would cut the error to 74 mm. A linear classifier on simple CSI
   motion statistics recognises the activity of unseen people at 17 % per 1-second window and
   24 % per sequence (chance: 3.7 %, 27 classes). There is some signal, but it is weak.
3. This matches the literature: WiFi is MM-Fi's weakest modality, and recent methods that do
   better use the CSI phase and all four environments (32 training subjects).

Next experiments: add sanitised CSI phase (MM-Fi provides it), train on E01–E04 (more people),
and a two-stage activity → pose model. Reproduce with `tools/experiments/xsubj_ablation.py` and
`tools/experiments/har_logreg.py`.

## Scene pipeline (physics simulator, `tarang bench-sim --seconds 60 --seeds 3`)

| Task | Setting | Result |
|---|---|---|
| Presence | WiFi, 6 links | 100 % of ticks correct |
| Breathing rate | WiFi, person still | median error ≈ 1 /min |
| Position | radar + WiFi, 1 person | median 3 cm, p90 0.15 m |
| Position | WiFi only, 6 links | median ≈ 0.9 m, rarely confirmed (physical limit) |
| Walls | radar | back wall, side walls, obstacle within ≈ 5–10 cm |
| LTE downlink | simulated tower, 881.5 MHz | cell ID correct, CFO error < 2 Hz, breathing 15.3 vs 15.1 /min |

These rows are simulated and are not claims about real rooms. Real-capture rows will be added
as the community records them.
