# Research protocol: WiFi → 3D pose with uncertainty

## Question

Can a conditional diffusion model give **calibrated uncertainty** for WiFi-based 3D pose? The
test is whether its sample spread grows when it is wrong, especially in an unseen room (MM-Fi
E04), while its point estimate stays as good as plain regression.

## Data

MM-Fi has 4 environments (E01–E04) with 10 subjects each and 27 actions. Each frame holds
CSIamp of 3 antennas × 114 subcarriers × 10 packets, with 17 3D joints as ground truth.
Download E01 and E04 first; E02 and E03 can come later.

`tarang prepare-mmfi ROOT CACHE` writes `mmfi_E0x.npz` files: amp float16 (N,10,3,114),
pose (N,17,3), plus seq, subj and act ids.

## Protocols

| Name | Train | Test | Purpose |
|---|---|---|---|
| in_env | E01 (75 % of sequences) | E01 (other 25 %) | optimistic in-room reference |
| cross_env | E01 | E04 | the research target |
| cross_env_full | E01–E03 | E04 | once all four are downloaded |

Splits are always by whole sequence. MM-Fi frames overlap in time, so frame-level random splits
leak information. RuView's widely quoted 82.7 % PCK uses such a split, and its own cross-room
zero-shot figure is about 10 %.

## Metrics (`ml/metrics.py`)

- **Point estimate:** MPJPE and PA-MPJPE (mm), PCK@50/100/150 mm, and the mean-pose baseline
  error. A model that cannot beat the mean pose has learned nothing.
- **Diffusion:** min-of-K MPJPE, mean sample MPJPE, spread (mm), Spearman correlation between
  spread and error (the calibration signal), and 2σ coverage (fraction of joints whose truth lies
  within 2 standard deviations of the samples).

## Suggested experiment list

1. Regressor, in_env versus cross_env: measures the domain gap.
2. Diffusion, the same two protocols: is the point estimate as good as the regressor, and does
   spread rise on E04?
3. Ablations: number of packets (10 → 5 → 1), antennas (3 → 1, as on a Pi), subcarriers resampled
   to 56 (ESP32-like).
4. Few-shot adaptation: fine-tune on N whole E04 sequences from subjects that are not in the test
   set.
5. Transfer to your own Pi: record CSI and phone video at the same time, label the video with an
   off-the-shelf 3D pose estimator, then fine-tune with `n_rx = 1, n_sc = 256`.

## Training cost

On a laptop CPU a few epochs run fine. Full runs (40 epochs, about 30k frames per environment)
need a GPU: `tarang train ... --device cuda`.
