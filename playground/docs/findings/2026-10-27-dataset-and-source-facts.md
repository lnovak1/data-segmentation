# Dataset, source and environment facts (verified 2026-10-27)

Measured on the local CariesXrays copy in `playground/dataset/` or read from a primary source. Every
dataset number below is printed by one script; image sizes come from the JPEG headers, never from the
XML `<size>` field:

```bash
.venv/Scripts/python.exe -I analysis/dataset_checks.py dataset
```

The encoder decision and its sources are in `2026-10-27-encoder-choice.md`.

## 1. The data as released

- 6,000 JPEGs and 6,000 Pascal VOC XMLs; one class, `Decay`; 13,785 boxes, one of them zero-area
  (`021468` b00 `(26, 932, 28, 932)`), so 13,784 real boxes. 34 images have no box.
- **Boxes only, no masks** (`<segmented>0</segmented>` wherever the tag appears). Segmentation targets
  are therefore filled boxes.
- The JPEGs are 3-channel but grey (dentseg measured |R−G|, |G−B| ≤ 2).
- **Real sizes:** 3,885 × 2440×1280, 1,764 × 2648×1280, 226 × 2324×1280, 121 × 2444×1280,
  2 × 1932×1280, and one each of 2648×1292 and 2648×1304. No width is a multiple of 32. The XML
  `<size>` wrongly claims 2648×1280 for 3,401 files; the boxes are in real-image coordinates.
- **Box sizes at full resolution** (shorter side): p1 23 px, p5 28, median 58, p95 106; largest box
  212×247.

## 2. Preprocessing: centre crop 1920×1280, then ×0.6 to 1152×768

- Every box is at least 429 px from the left and right edges in every size group (181 px for the two
  1932-wide images), so the sides can be cut.
- Centred crops to a common width cut no box at 2304, 2048, 1920 or 1792 px. **1920** is the widest
  that every image can reach (only two images are narrower than 2048), and it leaves at least 92 px
  between any box and the new edge.
- 1920×1280 × 0.6 = **1152×768**: both sides are multiples of 32, all images share one shape, and no
  padding is needed. (Any scale that is a multiple of 0.05 keeps both sides multiples of 32.)
- With boxes rounded outward (floor the min corner, ceil the max corner), **all 13,784 real boxes
  survive**: none crosses the crop edge, leaves the image or shrinks to zero. Shorter side after
  scaling: min 11 px (9 px with plain rounding), p1 15, p5 18, median 36.
- 5 boxes lie entirely inside a larger box in the original XMLs (`005738` b06, `024207` b03, `026399`
  b11 and b12, `027094` b02), so the union mask cannot separate them at any resolution. This matters
  only for lesion-level matching.

## 3. Same-patient candidates and the study's splits

- dentseg's candidate ranking (`data/cariesxrays/grouping/candidates.csv`, 411,213 pairs) separates
  only on ORB + RANSAC inliers. The perceptual-hash rule (distance ≤ 12) matches about 366,000 pairs:
  panoramics share one global layout. Inliers: 402,765 pairs below 15, then a long tail (2,015 pairs
  with ≥ 50, 425 with ≥ 200).
- **Decision:** every image in one of the 3,000 pairs on dentseg's review page (sheet rule: inliers ≥ 15
  or hash ≤ 12, ranked order) is set aside for a later revision: **2,441 images** in
  `data/cariesxrays/set_aside.json`. **3,559 remain, with 8,444 lesion boxes.**
- Splits of the remaining images (dentseg `make_splits`, 20% / 10% of 3,559, seed 20261011), by lesion
  count 0 / 1 / 2–3 / 4+: **train 2,490** (17 / 982 / 1,031 / 460), **val 356** (3 / 140 / 147 / 66),
  **test 713** (5 / 281 / 295 / 132).
- `prep.py` on them: 8,444 of 8,444 boxes kept; shorter side min 11 px, p1 15, p5 19, median 37; nested
  boxes left: `005738` b06, `024207` b03, `027094` b02.
- For comparison, other thresholds (images set aside / remaining): inliers ≥ 200: 529 / 5,471;
  ≥ 100: 1,276 / 4,724; ≥ 50: 1,796 / 4,204; ≥ 30: 2,050 / 3,950.

## 4. The CariesXrays paper

Chen et al., AAAI 2024, 38(20):21940–21948, DOI 10.1609/aaai.v38i20.30196; page 3 unless noted.

- **6,000 images from 5,380 distinct patients**, so at least 620 images share a patient with another
  image. The release has no patient IDs. Hence the inferred same-patient grouping before splitting.
- **The authors' split is random and per image:** 4,800 train / 1,200 test. Their implementation
  details (p. 4) mention a validation set that is never defined. Our patient-disjoint scores are not
  directly comparable with theirs.
- **Resolution:** the paper says images were resized to 1333×800; the release holds the 1280-high
  originals.
- **Counts disagree:** 13,783 instances (abstract), 13,778 (statistics section), 13,785 in the XMLs.
- **Annotation:** bounding boxes, reviewed by at least three dental professionals; images with
  artefacts, distortion or poor positioning were excluded.
- **Demographics** (Fig. 2): ages 18–80 in two bands (57% / 43%) and a 48% / 52% gender split. Check
  the order against the figure before citing.
- **Licence:** none stated. Contact e-mails are in the GitHub README.

## 5. Celo2

- `celo2/theta.state` SHA-256 `3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159`,
  Hugging Face `amoudgl/celo2` revision `cc0e7927ebe54bdaa4c538c9e7b28873721ddb87`: identical to the
  file pinned in `training/src/dentseg/optimizers/celo2_checkpoint.py`.
- `celo2_garden/celo2_call.py` is the README template: `jax` is not imported; `mult_1d`,
  `lr_schedule`, `weight_decay`, `params` and `grads` are undefined; `load_checkpoint` must be given the
  file `celo2/theta.state`. The paper gives no value for `mult_1d`.

## 6. Environment

- Windows 11 Pro; NVIDIA GeForce RTX 5070 (12 GB), driver 617.14.
- **Windows venv (development, CPU only):** Python 3.12.10, `jax`/`jaxlib` 0.12.0.1, `flax` 0.12.12,
  `optax` 0.2.8, `dm-haiku` 0.0.17, numpy 2.5.4 (`requirements-dev.txt`, `requirements-nodeps.txt`).
  flax and celo2-optax are installed without dependencies: no orbax-checkpoint version installs there.
- **GPU environment (all training):** WSL2 Ubuntu 24.04, Python 3.12.3, `jax[cuda13]` 0.12.0.1
  (jax-cuda13-plugin 0.12.0.1, cuDNN 9.27.0.42), flax 0.12.12, optax 0.2.8, celo2-optax at commit
  `bb7fd56`, frozen in `requirements-jax.txt`. JAX sees the GPU as `CudaDevice(id=0)`.
- On that stack the full suite passes (98 tests), including the Flax-vs-smp parity check at 512² and
  768×1152, with `--xla_gpu_deterministic_ops=true`.

## 7. Optimizer cost on the GPU

`bench_optim.py`: one jitted `update` on the real ResNet18-UNet parameter tree, fixed random gradients,
20 warm-up and 200 timed calls, each arm in its own process (`results/optim_bench.csv`, 2026-10-28):

| Arm | ms per update | Peak device memory | Optimizer state |
|---|---|---|---|
| Celo2 | 60.49 ± 0.83 | 1,414 MB | 219.6 MB |
| AdamW | 2.07 ± 0.47 | 468 MB | 109.3 MB |

A Celo2 update costs about 29× an AdamW update, and its state is twice as large. (Measured with the
training flags below; an earlier run under XLA's default allocator gave 61.87 and 2.24 ms.)

**WSL2 allocation cap.** Under WSL2, XLA's default device allocator (CUDA virtual memory management)
cannot hand out one block of 4 GiB or more however much memory is free, while plain `cuMemAlloc` and
`cuMemCreate` give 8 GiB. The largest block that works is not fixed: on 2026-10-28 17:18 UTC 3.99 GiB
worked and 4.00 GiB failed under every JAX allocator mode; after both runs (2026-10-29 00:01 UTC,
`analysis/alloc_cap.py`) 3.75 GiB worked and 3.9 GiB failed. With VMM off, every size up to 4.5 GiB
works both times. The train step (batch 8, 512² crops) needs one ~4.1 GiB block, so the first sweep
stopped in step 1 of both arms.
`config.apply_xla_flags` therefore adds `--xla_gpu_experimental_vmm_disabled=true` under WSL2. It
changes where memory comes from, not what is computed; env.json records it in `XLA_FLAGS`.

**Cost of determinism.** One full train step (forward, backward, update; batch 8, 512² crops), median of
15 steps after warm-up, VMM off in every row (`analysis/step_time.py`), 2026-10-28:

| Arm, matmul precision | `--xla_gpu_deterministic_ops=true` | without |
|---|---|---|
| AdamW, `highest` (fp32) | 704 ms | 116 ms |
| AdamW, `default` | 609 ms | 75 ms |
| Celo2, `highest` (fp32) | 762 ms | – |

Deterministic ops make a step about 6× slower; fp32 matmuls about 1.2–1.5×. The first comparison runs
deterministic in fp32, as the spec says: ≈ 4 min per epoch, ≈ 2.7 h per arm for 40 epochs.

## 8. First comparison: Celo2 vs AdamW (one LR, one seed)

`sweep.py --config config.cfg` in the GPU environment, 2026-10-28: LR 1e-4 for both arms, weight decay
0.1, seed 0, 40 epochs, batch 8, 512² crops, fp32 matmuls, deterministic ops. Each run is scored with its
best checkpoint by validation micro Dice; records in `runs/<arm>/lr0.0001_seed0/` and `results/index.csv`
(whose `run_dir` holds the WSL path).

| | Celo2 | AdamW |
|---|---|---|
| Best epoch (val micro Dice) | 36 | 36 |
| Val micro Dice / mean Dice | 0.7765 / 0.7207 | 0.7706 / 0.7101 |
| Test micro Dice / mean Dice | 0.7841 / 0.7094 | 0.7899 / 0.7148 |
| Test pixel precision / recall (micro) | 0.7992 / 0.7695 | 0.8206 / 0.7613 |
| Test lesion F1 / AP, IoU ≥ 0.3 | 0.7292 / 0.6466 | 0.7419 / 0.6678 |
| Test lesion F1 / AP, IoU ≥ 0.5 | 0.6441 / 0.4806 | 0.6586 / 0.5154 |
| Val micro Dice, epochs 1 / 10 / 20 / 40 | 0.469 / 0.702 / 0.738 / 0.774 | 0.370 / 0.695 / 0.749 / 0.770 |
| First epoch with val micro Dice ≥ 0.75 | 21 | 18 |
| Epoch time (median) / total | 252 s / 2.83 h | 234 s / 2.61 h |
| Peak device memory | 4,547 MB | 4,416 MB |

Lesion metrics count each box once: 853 in val and 1,720 in test (train 5,871; 8,444 in all). Validation favours Celo2 and
test favours AdamW, both by about 0.006 micro Dice. A paired bootstrap over images
(`analysis/compare_runs.py`, 10,000 resamples, seed 0) puts every difference's 95% interval across or at
zero:

| Split, metric | Celo2 − AdamW | 95% interval | Celo2 ahead |
|---|---|---|---|
| Val micro Dice | +0.0059 | [−0.0041, +0.0159] | 87.2% |
| Val mean Dice | +0.0106 | [−0.0060, +0.0280] | 88.6% |
| Test micro Dice | −0.0058 | [−0.0123, +0.0005] | 3.5% |
| Test mean Dice | −0.0054 | [−0.0169, +0.0061] | 17.1% |

The interval covers evaluation-image noise only; with one seed, seed-to-seed noise is not measured. **At
LR 1e-4 and seed 0 neither optimizer is ahead.** The question needs the LR sweep and more seeds.

Both runs used the same data (`analysis/check_same_data.py`, 2026-11-01, from the run records). Seed 0 and
all six recorded input hashes match: the three image arrays, `index.json`, `boxes.json` and the encoder. Val
(356) and test (713) have the same image ids and the same ground-truth pixels on every image, the learning
rate matches on all 12,440 steps, and train, val and test (2,490 / 356 / 713) share no image. Loss and
gradient norm are exactly equal on steps 1 and 2 and differ from step 3: step 1 has LR 0, so step 2 still
runs on the starting weights. That shows the same starting weights and the same first two batches. The records
cannot show the later batches, because the weights differ by then; those rest on the loader's
`PCG64([seed, epoch])` stream, which does not depend on the arm (`data.py`).

Neither run used early stopping or dropout (checked 2026-11-02 against `model.py`, `optim.py`, `train.py`
and the installed `celo2_optax.py`). Both trained all 40 epochs; the best checkpoint by validation micro
Dice is picked from them, which ends nothing. Label smoothing, EMA, mixed precision, gradient accumulation,
a frozen encoder and test-time augmentation are absent from both. The arms share the pretrained encoder,
BatchNorm, augmentation and lesion-centred crops, weight decay 0.1 on every parameter, warm-up plus cosine
decay, and the Dice + BCE loss. Celo2 adds only its published recipe: on parameters with ≥ 2 dimensions,
Newton–Schulz orthogonalisation and per-matrix RMS normalisation of the update, and an element-wise gradient
clip at ±1000; on 1-D parameters, AdamW with β₂ = 0.95 rather than 0.999. The clip never fired: the largest
global gradient norm in the Celo2 run was 41.6 (`grad_norm` in `steps.csv`). AdamW has no gradient clipping.
Commit c818456 landed after the runs, but it changes only bookkeeping: `loss_fn` and `train_step` are
identical before and after it.

Figure: `results/figures/first_comparison.png` (and `.pdf`), drawn from the run records alone by
`analysis/plot_comparison.py` (matplotlib 3.11.2, in `requirements-dev.txt`). It also shows two things the
table does not:
- AdamW's training loss is below Celo2's from epoch 7 to the end (0.191 vs 0.205 at epoch 40). Its
  validation loss is not lower overall: the two cross back and forth, ending at 0.310 vs 0.300.
- Validation lesion F1 at IoU ≥ 0.3 favours AdamW (0.728 vs 0.719), although validation Dice favours Celo2.

**Time.** Celo2's epoch is 18 s (8%) longer: 311 steps × about 58 ms of extra update time, as the
benchmark in §7 predicts. The spec's estimate of ≈ 1 GPU-hour per arm assumed no deterministic ops;
with them, an arm takes 2.6–2.8 h.

**Every duration measured in WSL2 is about 9% short.** In this WSL2 instance `time.perf_counter()` runs
slow:
- On 2026-10-29, one interval read 60.00 s on it, 65.45 s on `CLOCK_MONOTONIC_RAW` and about 65.7 s on
  the Windows clock.
- The runs agree. Between the Windows timestamps of `checkpoint_best` (epoch 36) and `checkpoint_last`
  (epoch 40), 1,107.6 s passed for Celo2 against 1,008.9 s of recorded `epoch_seconds`, a ratio of 1.098;
  AdamW gives 1.096. About 7 s of each window is the four checkpoint saves, which `epoch_seconds` leaves
  out, so the ratio is about 1.09.

So `step_ms`, `epoch_seconds`, `images_per_sec`, `total_seconds`, the benchmark and the step times in §7
all understate real time by about 9%: a real Celo2 epoch is about 275 s, not 252 s, and an arm takes 2.8–3.1 h.
Ratios between the arms are unaffected. The cause is WSL's clock, not the code; fix the clock (or time
with `CLOCK_MONOTONIC_RAW`) before timing the LR sweep.

**Restarts.** Both arms first stopped in step 1 on the WSL2 allocation cap (§7); each folder's
`failed_attempts/` keeps that attempt's `FAILED_1.json` and `env_1.json`. Celo2's also keeps
`env_resume_epoch1_1.json`, from a second attempt stopped by hand after 26 steps because it had recorded
itself as a resume (fixed in `train.py`, commit c0a0bc4). No stopped attempt saved a checkpoint, so both
runs trained from scratch, and each `env.json` records the flags they ran with.
