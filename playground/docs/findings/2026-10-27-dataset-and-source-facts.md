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
- WSL2 is enabled but has no Linux distribution yet. JAX on Windows is CPU-only.
- Playground venv: Python 3.12.10, `jax`/`jaxlib` 0.12.0.1, `dm-haiku` 0.0.17, numpy 2.5.4.
  `celo2-optax`, `optax` and `flax` are not installed yet.
