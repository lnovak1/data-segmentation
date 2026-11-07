# Celo2 vs AdamW on CariesXrays: a pure-JAX ResNet18-UNet study

**Date:** 2026-10-27 · **Status:** draft for review · **Location:** `playground/`

Facts this design relies on, with the scripts and sources behind them:
`docs/findings/2026-10-27-dataset-and-source-facts.md` and `docs/findings/2026-10-27-encoder-choice.md`.

## 1. Goal

Find out whether the learned optimizer **Celo2** (Moudgil et al., ICLR 2026) trains a caries segmenter
better or worse than **AdamW**, with everything else held fixed. The model is the default
ResNet18-UNet with ImageNet weights, trained in **pure JAX** on CariesXrays (Chen et al., AAAI 2024).
Every result is stored so that a paper can be written from the records alone.

**Success for this design** is a complete, reproducible first comparison: both arms trained with the
first-run settings (§5), all records written (§8), the parity test passing (§4), and the
preprocessing accounting matching the findings (13,784 boxes kept). It is not "Celo2 wins".

**Out of scope:** the LR sweep and extra seeds (they are config changes, §5), grayscale-pretrained
encoders, expert masks, the quantum-gated arms of the dentseg study, other architectures.

## 2. Decisions

| Topic | Decision |
|---|---|
| Framework | Pure JAX: Flax Linen model, optax optimizers, official `celo2-optax` |
| Question | Celo2 vs AdamW; same model, data, schedule, budget and batches |
| Model | Flax copy of smp 0.6.0 `Unet("resnet18", encoder_weights="imagenet")`, 1 output class |
| Input | Grey repeated to 3 channels, ImageNet mean/std |
| Splits | Images in the review page's 3,000 similar pairs set aside (2,441) for a later revision; the other 3,559 split 70/10/20 by dentseg's `make_splits` |
| Image size | Centre crop to 1920×1280, then ×0.6 to 1152×768; train on 512×512 crops |
| First run | One shared LR (1e-4), seed 0, 40 epochs per arm |
| Config | `config.cfg` (INI, stdlib `configparser`); lists turn a run into a sweep |
| Records | Self-describing run folders + append-only index, modelled on dentseg's `runlog.py` |
| Hardware | RTX 5070 (12 GB) through WSL2; PyTorch-only steps stay on Windows |

## 3. Data pipeline

**Working directories:** Stage A commands run from the repository root (dentseg's convention); every
other command in this spec runs from `playground/`, so `../data/` is the repository's git-ignored
`data/` folder.

### Stage A: patient-disjoint splits (Windows, dentseg's `training/.venv`, run once)

The 6,000 images come from 5,380 patients and carry no patient IDs, so same-patient pairs must be
inferred before splitting. dentseg already does this; we reuse it unchanged, from the repository root.

1. `playground/tools/zip_for_dentseg.py` writes `data/cariesxrays_src/JPEGImages.zip` and
   `Annotations.zip` from `playground/dataset/`, with entry names `JPEGImages/<id>.jpg` and
   `Annotations/<id>.xml` (forward slashes, as dentseg's member check requires; stored, not
   compressed). It runs with the playground venv.
2. `training/scripts/prepare_cariesxrays.py extract --src data/cariesxrays_src --out data/cariesxrays`
   writes grey PNGs, `boxes.json` (clipped to the real image, zero-area boxes dropped, stable box ids
   `<id>_bNN`) and `prep_report.json`.
3. `training/scripts/review_groups.py candidates`, then `sheet`, rank the candidate same-patient pairs
   (ORB keypoints + RANSAC inside the dentition) and build the review page of the 3,000 most likely.
4. **Decision (2026-10-27, replacing the manual review):** `playground/tools/set_aside_similar.py`, run
   with dentseg's venv, **sets aside every image in one of the review page's 3,000 pairs** — 2,441
   images, listed with their pairs and groups in `data/cariesxrays/set_aside.json` for a later revision
   and kept out of every split. The remaining 3,559 images are split by dentseg's `make_splits` at the
   paper's ratios (20% test, 10% val; seed 20261011), stratified by lesion count: **train 2,490, val 356,
   test 713** (`splits.json`). Its pair selection is verified identical to the page's.

`data/` is git-ignored at the repository root.

### Stage B: `prep.py` (Windows, playground venv; numpy + Pillow)

`prep.py --src ../data/cariesxrays --out ../data/cariesxrays_jax` (the defaults) reads
`{images/, boxes.json, groups.json, splits.json}` from `--src` and writes to `--out`:

- `images_{train,val,test}.npy`: uint8, N×768×1152, one row per image in `index.json` order.
- `index.json`: `{split: [image_id, ...]}`.
- `boxes.json`: `{image_id: [{box_id, xmin, ymin, xmax, ymax}, ...]}` at 1152×768 (exclusive max).
- `prep_report.json`: transform parameters, every count from the findings (boxes in and kept, smallest
  sides, nested boxes), and the SHA-256 of every input and output file.

Per image: centre crop to 1920×1280 (offsets `(W−1920)//2`, `(H−1280)//2`), resize to 1152×768
with Pillow's `BOX` filter (area averaging), shift and scale the boxes, rounding outward (floor the
min corner, ceil the max corner). **Masks are not stored**; they are drawn from the boxes when needed,
so they stay exact rectangles.

### Stage C: loader (`data.py`, runs inside training)

- **Training batches:** 8 crops of 512×512. With probability 0.5 a crop is centred on a random lesion
  box of the image plus a uniform ±128 px jitter per axis, otherwise placed uniformly; always clamped
  inside the image. An epoch is one crop per training image, in a shuffled order, last partial batch
  dropped.
- **Augmentations** (dentseg's, on the crop): horizontal flip p = 0.5; rotation ±7° and scale 0.9–1.1
  (image bilinear, mask nearest-neighbour, border 0); brightness and contrast ±0.2 and gamma 0.8–1.25
  on the image only. No vertical flips or large rotations.
- **Evaluation batches:** whole 1152×768 images, `eval_batch_size` at a time.
- **Encoding:** uint8 → ÷255 → repeated to 3 channels → ImageNet mean (0.485, 0.456, 0.406) and std
  (0.229, 0.224, 0.225); NHWC float32. Masks are float32 {0, 1}, shape (…, 1).
- **Determinism:** every random choice comes from `numpy.random.Generator(PCG64([seed, epoch]))`, so
  both arms see identical batches for a given seed. A background thread prefetches 4 batches.

## 4. Model (`model.py`)

A Flax Linen copy of smp 0.6.0's default Unet with a ResNet18 encoder (identical to 0.5.0, which
dentseg uses; see the encoder note).

- **Encoder:** 7×7/2 conv (no bias) → BN → ReLU [64 ch, ½] → 3×3/2 max-pool → `layer1` 2×BasicBlock
  [64, ¼] → `layer2` [128, ⅛] → `layer3` [256, 1/16] → `layer4` [512, 1/32]. BasicBlock: 3×3 conv →
  BN → ReLU → 3×3 conv → BN, plus the identity or a 1×1/2 conv + BN shortcut, then ReLU.
- **Decoder:** 5 blocks with 256, 128, 64, 32, 16 channels. Each: nearest-neighbour resize to the next
  skip's size, concatenate the skip (256, 128, 64, 64, none), then twice 3×3 conv (no bias) + BN + ReLU.
- **Head:** 3×3 conv, 16 → 1, with bias; outputs logits.
- **Flax specifics:** NHWC, kernels (kh, kw, in, out); explicit symmetric padding everywhere (stem 3,
  3×3 convs 1, max-pool 1 with −∞), never `'SAME'`; BatchNorm `momentum=0.9`, `epsilon=1e-5`; fp32.
- **Weights:** the encoder comes from `smp-hub/resnet18.imagenet` at revision
  `3f2325ff978283d47aa6a1d6878ca20565622683` (`model.safetensors`, read with `safetensors.numpy`; no
  torch). Its SHA-256 is pinned in `config.cfg` on first download and checked on every load. Decoder
  and head are initialised as smp does: Kaiming-uniform (fan_in, ReLU) for decoder convs,
  Xavier-uniform for the head, BN γ = 1 and β = 0, biases 0.
- **Converter:** `convert_smp_state(arrays) → {"params", "batch_stats"}` maps smp names to the Flax
  tree (conv OIHW → HWIO with `(2, 3, 1, 0)`; BN weight/bias → scale/bias; running mean/var →
  batch_stats; `num_batches_tracked` dropped). It fails on any unmapped or missing tensor. The same
  function loads the encoder alone and, in the parity test, the whole reference model.
- **Parity gate:** `tools/export_smp_reference.py` runs on Windows in a separate `.venv-torch` (CPU
  torch + `segmentation-models-pytorch==0.6.0`; dentseg's venv pins `<0.6`). It builds the smp model
  with a fixed seed, sets every BN's running stats and affine parameters to seeded random values (so a
  wrong BN mapping cannot pass), and saves the full state as safetensors plus inputs and eval-mode
  outputs at 512×512 and 768×1152 as `.npz`. The Flax model must match to a max absolute difference
  of 1e-4 with `matmul_precision = highest`. **No training run starts before this test passes.**

## 5. Optimizers, schedule and configuration

### `optim.py`, built from `celo2_garden/celo2_call.py`

The garden snippet stays as it is; `build_optimizer(cfg, arm, total_steps)` is its completed form.

- **Celo2 arm:** `optax.multi_transform` with
  - `"celo2"` for every parameter with ndim ≥ 2: `chain(scale_by_celo2(theta, orthogonalize=True),
    add_decayed_weights(wd), scale_by_learning_rate(schedule))`;
  - `"adam"` for ndim ≤ 1 (biases, BN scale/bias): `adamw(mult_1d × schedule, 0.9, 0.95,
    weight_decay=wd)`.
  - `theta = load_checkpoint("celo2/theta.state")`, refused unless its SHA-256 is `3cc2eb5f…49159`.
  - Flax kernels are (kh, kw, in, out), so Celo2's last-two-axes rule acts on each tap's in×out
    matrix as the authors intended; no permutation is needed.
- **AdamW arm:** `optax.adamw(schedule, b1=0.9, b2=0.999, eps=1e-8, weight_decay=wd)` on all
  parameters.
- **Shared:** schedule `optax.warmup_cosine_decay_schedule(0, lr, warmup_steps=0.05·total,
  decay_steps=total, end_value=0)`, stepped per optimizer step; weight decay 0.1 on all parameters in
  both arms; BN statistics are not parameters and are never optimised.

### `config.cfg`

```ini
[run]
arms  = celo2, adamw
seeds = 0                    ; later: 0, 1, 2
runs_dir = runs
results_dir = results

[data]
dir = ../data/cariesxrays_jax ; on WSL: --data-dir ~/caries-jax/data
crop = 512
lesion_crop_prob = 0.5

[model]
encoder_repo = smp-hub/resnet18.imagenet
encoder_revision = 3f2325ff978283d47aa6a1d6878ca20565622683
encoder_sha256 =             ; filled on first download

[train]
epochs = 40
batch_size = 8
eval_batch_size = 4
warmup_frac = 0.05
threshold = 0.5
matmul_precision = highest
deterministic = true

[loss]
bce_weight = 1.0
dice_weight = 1.0

[optim.celo2]
lr = 1e-4                    ; later: 1e-5, 3e-5, 1e-4, 3e-4, 1e-3
weight_decay = 0.1
mult_1d = 1.0
theta = celo2/theta.state
theta_sha256 = 3cc2eb5faa73dc2636257cff206e5e146ffbfc69f1497cb069173c119fa49159

[optim.adamw]
lr = 1e-4                    ; later: its own 5-value list
weight_decay = 0.1
```

A single value means one run; a comma list means a sweep over it. Unknown sections or keys are an
error. **The full scenario later** (each arm's 5-LR sweep picked on val, then the best LR × 3 seeds)
is an edit of the `lr`, `seeds` and `epochs` lines, with the chosen LRs written back by hand.

## 6. Training (`train.py`, `sweep.py`)

- `train.run(cfg, arm, lr, seed) → run_dir`. Two jitted functions with fixed shapes:
  `train_step(state, images, masks)` (BN in training mode, loss, gradients, `tx.update`, apply; returns
  loss, gradient norm and update norm) and `eval_step(variables, images)` (BN in inference mode).
  Shapes (8, 512, 512, 3) and (eval_batch_size, 768, 1152, 3) mean exactly two compilations.
- Validation on all val images after every epoch; `checkpoint_best/` keeps the best val micro Dice,
  `checkpoint_last/` is rewritten every epoch. A run folder without `DONE.json` resumes from
  `checkpoint_last/` (same RNG stream, by epoch).
- Each epoch reaches the disk in a safe order, its rows and then its checkpoints, each file whole, and is then
  copied to `run.backup_dir`, a folder on another physical disk with the layout of `run.runs_dir`. If the run's
  own disk is lost, pointing `run.runs_dir` at the backup resumes the run (added 2026-11-02; see
  `docs/findings/2026-11-02-crash-recovery.md`).
- At the end: load `checkpoint_best/`, evaluate val and test once, write the records, write
  `DONE.json`, append to `results/index.csv`.
- `sweep.py --config config.cfg` runs every arm × LR × seed in order and skips folders with `DONE.json`.
- `jax_default_matmul_precision` and XLA's deterministic-ops flag follow the config and are recorded.
  Celo2's Newton–Schulz step is matrix products, hence `highest` by default; the first run measures the
  cost.

## 7. Loss and metrics

- **Loss** (`losses.py`): `bce_weight · BCE-with-logits + dice_weight · (1 − soft Dice)`, soft Dice over
  the whole batch with smoothing 1 (dentseg's `DiceBCELoss`).
- **Pixel metrics** (`metrics.py`), at threshold 0.5, at 1152×768 against the filled scaled boxes:
  true/false positive/negative counts per image; micro Dice, IoU, precision and recall from summed
  counts; mean per image. An image with no lesion and no prediction scores Dice = IoU = 1; precision = 1
  when nothing is predicted; recall = 1 when there is nothing to find. **Val micro Dice selects the
  checkpoint and is the headline number.** Computed every epoch.
- **Lesion metrics** (final evaluation only): threshold, 8-connected components (`scipy.ndimage.label`),
  one box per component scored by its peak probability; greedy matching to ground-truth boxes by
  descending score at IoU 0.3 and 0.5, each ground truth matched once. Precision, recall and F1 from
  components at 0.5; VOC all-points average precision from components extracted at 0.05. Nested
  ground-truth boxes (5 known) are kept as they are and reported.
- **Optimizer cost** (`bench_optim.py`): times `tx.update` alone on the real parameter tree for each
  arm (20 warm-up and 200 timed steps, `block_until_ready`), plus peak device memory; written to
  `results/optim_bench.csv`.

## 8. Records for the paper (`records.py`)

**Run folder** `runs/<arm>/lr<lr>_seed<seed>/`:

- `config.cfg`: the exact snapshot used.
- `env.json`: versions of Python, jax, jaxlib, the CUDA plugin, flax, optax and celo2-optax (with its
  git commit); GPU, driver, host; repository commit; start time; matmul precision and determinism
  flags; SHA-256 of `theta.state`, the encoder weights, `index.json`, `boxes.json` and every
  `images_<split>.npy`.
- `steps.csv`: step, epoch, lr, loss, grad_norm, update_norm, step_ms.
- `epochs.csv`: epoch, train_loss, val_loss, val Dice / IoU / precision / recall (micro and mean),
  epoch_seconds, images_per_sec, peak_mem_mb.
- `checkpoint_best/`, `checkpoint_last/`: params, batch_stats, optimizer state and epoch, written with
  `flax.serialization.to_bytes` and read back with `from_bytes` against a freshly initialised template
  (no orbax dependency). The RNG position is the epoch itself (§3).
- `<split>_per_image.csv`, `<split>_lesions.csv`, `<split>_summary.json` for val and test.
- `predictions_<split>/<id>.png`: 8-bit probability maps at 1152×768.
- `DONE.json`, written last; `FAILED.json` with the error if the run stops.

**Index:** `results/index.csv`, one row per finished run, never rewritten: run_dir, arm, lr,
weight_decay, seed, epochs, best_epoch, best_val_dice, final_val_dice, test_dice, total_seconds.

**Elsewhere:** `set_aside.json`, `groups.json` and `splits.json` from Stage A; our
`prep_report.json`; dated facts in `docs/findings/`; this spec; scripts in `analysis/`. A later
`analysis/figures.py` reads only `runs/` and `results/` and never retrains.

**Git:** `playground/` is untracked today. Proposed: track code, configs, docs, findings and the CSV/JSON
results; keep the dataset, `.npy`, checkpoints and prediction PNGs out of git (a `playground/.gitignore`)
and back them up separately. Committing is the user's call.

## 9. Visualisation (`viz_layers.py`)

Draws images from `data/cariesxrays_jax/` at 1152×768 with switchable layers, in the annotator's
style (`annotator/web/js/saved-layer.js`):

- `fill`: the filled ground-truth boxes, the training target, tinted at 45% opacity;
- `outline`: box edges;
- `labels`: box ids (`b00`, `b01`, …);
- `pred`: a run's thresholded prediction from `predictions_<split>/`, in a second colour at 45%.

CLI: `--split val --ids … | --sample 20 --seed 0`, `--layers fill,outline,labels,pred`, `--run <run_dir>`
(for `pred`), `--out outputs/layers/`. PNGs only; nothing is modified.

## 10. Environment

- **Windows** (PyTorch-only work, CPU is enough): dentseg's `training/.venv` for Stage A; the
  playground venv plus Pillow for `prep.py`, `viz_layers.py` and `tools/zip_for_dentseg.py`;
  `playground/.venv-torch` (CPU torch, `segmentation-models-pytorch==0.6.0`, safetensors) for
  `tools/export_smp_reference.py`.
- **WSL2** (training): the user installs Ubuntu 24.04 (`wsl --install -d Ubuntu-24.04`); the Windows
  NVIDIA driver provides CUDA inside WSL. Python 3.12 venv with `jax[cuda13]` 0.12.0.1, `flax` 0.12.12,
  `optax` 0.2.8, `celo2-optax` at commit `bb7fd561872f427ce47f97bc97992de009d5b313` (the commit
  dentseg's port is verified against), `safetensors`, `huggingface_hub`, `numpy`, `scipy`,
  `opencv-python-headless`, `pytest`. Exact versions are frozen into `requirements-jax.txt` once
  `jax.devices()` shows the GPU.
- **Version risk:** `celo2-optax` uses `dm-haiku`, and that commit is only verified (by dentseg's
  `jaxref` extra) with jax 0.11.2, flax 0.12.10, optax 0.2.8 and dm-haiku 0.0.17. The first install step
  runs one Celo2 update on a toy tree under jax 0.12.0.1; if that fails, the environment drops to that
  verified set, and the choice is recorded in `env.json`.
- `data/cariesxrays_jax/` is copied into the WSL filesystem for read speed. **Runs are written to
  `playground/runs/` on D:**, so nothing exists only inside WSL.
- If no GPU is visible, training refuses to start unless `--device cpu` is given explicitly.

## 11. Files and responsibilities

| File | Does | Depends on |
|---|---|---|
| `config.cfg`, `config.py` | settings; typed parsing, lists, unknown-key errors, snapshot | stdlib |
| `tools/zip_for_dentseg.py` | dataset folders → the two zips dentseg reads | stdlib |
| `prep.py` | Stage B: crop, scale, boxes, `.npy`, report | numpy, Pillow |
| `data.py` | crops, augmentation, encoding, prefetch | numpy, OpenCV |
| `model.py` | Flax ResNet18-UNet, init, converter, weight download | flax, safetensors, huggingface_hub |
| `optim.py` | Celo2 and AdamW arms, schedule, parameter routing | optax, celo2-optax |
| `losses.py`, `metrics.py` | loss; pixel and lesion metrics | jax, numpy, scipy |
| `records.py` | run folders, CSVs, env, DONE/FAILED, index | stdlib, jax |
| `train.py`, `sweep.py` | one run; a sweep over the config lists | all above |
| `bench_optim.py` | optimizer-update timing and memory | model, optim |
| `viz_layers.py` | annotation-layer PNGs | numpy, Pillow |
| `tools/export_smp_reference.py` | smp 0.6.0 reference state and outputs | torch, smp |
| `analysis/dataset_checks.py` | the findings' dataset numbers (exists) | numpy |
| `tests/` | §13 | pytest |

## 12. Errors: fail loudly, never silently

- Celo2 `theta.state` or encoder SHA-256 mismatch → refuse to start.
- `prep.py`: an image smaller than 1920×1280, a box crossing the crop edge or vanishing after scaling,
  or splits that share a group → stop with the offending ids; nothing is written.
- Converter: any unmapped, missing or wrongly shaped tensor → error naming it.
- Non-finite loss → the run stops, writes `FAILED.json` (step, epoch, last metrics) and keeps
  `checkpoint_last/`; the sweep moves on and reports it.
- Input height or width not a multiple of 32 → assertion in the model.
- No GPU visible → refuse unless `--device cpu`.

## 13. Testing (pytest, in the WSL venv; test-driven)

- **Parity:** Flax vs the smp 0.6.0 reference at 512×512 and 768×1152, max abs diff ≤ 1e-4 (skipped
  with a clear message until the reference files exist; it gates training).
- **Model:** every feature-map shape and the logit shape at both sizes; the converter maps each
  reference tensor exactly once.
- **Prep:** synthetic images and boxes: offsets, outward rounding, the box-crossing error, report counts.
  On the real data, the report must say 13,784 boxes kept, smallest side 11 px, 5 nested boxes.
- **Data:** crops always 512×512; lesion-centred crops contain their box centre before augmentation;
  masks stay binary after augmentation; same seed and epoch → identical batches.
- **Loss and metrics:** hand-made cases, including the empty-image conventions, matching at both IoU
  thresholds, and AP on a tiny known example.
- **Optimizers:** routing (4-D kernels → Celo2, 1-D → AdamW); hash refusal; 3 steps of each arm on a
  tiny model change the parameters and stay finite.
- **Records and training:** a 2-step run on a tiny synthetic dataset writes every file in §8 and
  `DONE.json`; a second call skips it; a run interrupted after epoch 1 resumes.
- **Config:** single values, lists, and unknown-key errors.

## 14. What the user does

- Install Ubuntu 24.04 in WSL2.
- Later: revise the 2,441 set-aside images (`data/cariesxrays/set_aside.json`, Stage A, step 4); images
  confirmed as unrelated can return to the study through a new split.
- Decide what to commit (§8).
- Before publishing: CariesXrays has no stated licence; contact the authors (e-mails in its README).
