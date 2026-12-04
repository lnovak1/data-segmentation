# Decision register

Every choice that shapes the study is recorded here, with why it was made, what was rejected, and where (if
anywhere) it belongs in the article. Code and configuration that implement a decision cite its id (`D08`).

**Rules.** The register is append-only: a decision that changes is not edited away but marked
`superseded by Dxx`, and the new entry says what changed and why. A decision is recorded in the same commit
that makes it. Changing anything `docs/protocol.md` fixes after the `protocol-v1` tag needs an entry first.

**Fields.** *Date / decided by* · *Status* · *Decision* · *Why* · *Alternatives rejected* · *Evidence* ·
*Article* (the section, with a draft sentence, or "not for article").

D24 and D25 were reserved for the learning rates the screen selects for Celo2 and AdamW; they were added on
2026-11-10, after the screen, and sit at their reserved place.

---

## D01 · One pipeline: JAX/Flax with the official celo2-optax

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** The study runs only on the JAX/Flax code (a Flax copy of segmentation-models-pytorch 0.6.0's
  ResNet18-UNet; the authors' official `celo2-optax` at commit `bb7fd56`). The PyTorch pipeline and its own
  Celo2 port are removed (recoverable from tag `archive/pre-mlops`).
- **Why:** Celo2's reference implementation is JAX, so no port has to be trusted; one pipeline is one thing to
  review.
- **Alternatives rejected:** keep the PyTorch pipeline with a ported Celo2; keep both pipelines.
- **Evidence:** parity test against smp 0.6.0 (max abs difference ≤ 1e-4), `tests/parity/test_parity.py`.
- **Article:** Methods (implementation) — "Models were trained in JAX/Flax; Celo2 used the authors' official
  Optax implementation (commit bb7fd56)."

## D02 · Two arms only: Celo2 and AdamW

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** The study compares Celo2 with AdamW. The quantum-kernel and gate arms of earlier designs leave
  this study.
- **Why:** focus; one clear question.
- **Alternatives rejected:** a quantum decoder layer (design of 2026-10-26); a Muon arm (rejected 2026-10-18,
  kept as future work).
- **Evidence:** —
- **Article:** Methods (scope) — "We compare Celo2 with AdamW, the standard optimizer for fine-tuning
  pretrained networks."

## D03 · Dataset: COCO 2017 as binary person segmentation; CariesXrays optional later

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** COCO 2017 is the study's dataset, cast as binary person segmentation. CariesXrays may be added
  later through the same code and is not committed to the article.
- **Why:** a well-known, well-structured public dataset that reviewers can inspect and reproduce.
- **Alternatives rejected:** CariesXrays first (no stated licence, boxes only); multi-class COCO (changes the
  model head, loss and metrics); COCO panoptic.
- **Evidence:** —
- **Article:** Methods (data) — "We use COCO 2017 (Lin et al., 2014), cast as binary segmentation of the
  person class."

## D04 · Task definition

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** The target is the union of non-crowd person masks. Crowd person regions and image padding are
  ignored (label 255) in loss and metrics. Images without a person, including images with no annotation at
  all, are negatives. Grayscale and CMYK images are converted to RGB; EXIF orientation is not applied.
- **Why:** crowd masks are coarse outlines, so scoring against them would punish correct predictions;
  negatives test false positives; annotations refer to the stored pixel grid.
- **Alternatives rejected:** crowd as foreground; dropping person-free images.
- **Evidence:** `tests/unit/test_coco.py`.
- **Article:** Methods — "Crowd regions were excluded from the loss and the metrics."

## D05 · Test set: all 5,000 val2017 images, evaluated once per finished model

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** The held-out test set is all of COCO `val2017`. It is scored only by the final evaluation,
  behind the test lock (`docs/protocol.md`).
- **Why:** `test2017` labels are not public; `val2017` is disjoint from `train2017` and is the standard
  public evaluation set.
- **Alternatives rejected:** a test set carved from `train2017`; the COCO evaluation server (it has no binary
  person task).
- **Evidence:** `tests/unit/test_stages.py` (test lock).
- **Article:** Methods.

## D06 · Pool: 20,000 train2017 images, seed 20261107, stratified by person-area bin

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** The cross-validation pool is 20,000 images drawn from `train2017` with seed 20261107,
  stratified by person-area bin (none; small; large, split at the median person-area fraction of images with a
  person) in proportion to `train2017`'s own shares. Pool images that duplicate a test image are dropped
  without top-up.
- **Why:** the compute budget (≈ 49 GPU-hours for the whole study) with 16,000 train images per fold.
- **Alternatives rejected:** all of `train2017` with a step cap; a 5,000-image pool.
- **Evidence:** `manifests/coco_person_v1.json` (`counts`).
- **Article:** Methods; Limitations — "a 20k subset of train2017".

## D07 · 5-fold stratified group cross-validation

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** scikit-learn `StratifiedGroupKFold` (5 folds, shuffled, seed 20261107), strata = the D06 bins,
  groups = the D08 near-duplicate groups. In run *k* the validation set is fold *k* and the train set the
  other four folds.
- **Why:** every pool image validates exactly once; the folds give a paired, repeated comparison.
- **Alternatives rejected:** one fixed train/validation split; nested cross-validation (≈ 5× the cost);
  Monte-Carlo re-splits (overlapping).
- **Evidence:** `tests/unit/test_manifest.py`.
- **Article:** Methods.

## D08 · Near-duplicates grouped, never split across folds

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted (refined by D35: a third link rule, photos uploaded together; and by D36: drops follow
  chains of links)
- **Decision:** Two images are linked if their perceptual hashes differ in at most 8 bits or their encoder
  features have cosine ≥ 0.95. Connected components of the links are groups, and a group stays in one fold.
  Pool images linked to a test image are dropped from the pool. The thresholds are finalised from the leakage
  audit before `protocol-v1`.
- **Why:** blocks near-copies and same-scene shots from leaking between training and validation, and from
  the pool into test.
- **Alternatives rejected:** plain random k-fold; dropping every similar image (wastes data).
- **Evidence:** the leakage audit summary in `docs/findings/` (written after the manifest job).
- **Article:** Methods (leakage control) — "Near-duplicate images were grouped by perceptual hashing and
  feature similarity, and each group was assigned to a single fold."

## D09 · Preprocessing, augmentation and evaluation resolution

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** Long side resized to 512 (area averaging), padded to 512×512 (padding ignored), ImageNet mean
  and standard deviation, threshold 0.5, metrics at 512×512 over non-ignored pixels. Training-only
  augmentation: horizontal flip, scale 0.75–1.25 with a random 512 crop, brightness and contrast ±0.2.
- **Why:** one fixed shape (one compilation for training, one for evaluation); nothing is fitted on the data.
- **Alternatives rejected:** metrics at original resolution (more code, small difference).
- **Evidence:** `tests/unit/test_cache.py`, `tests/unit/test_augment.py`.
- **Article:** Methods; Limitations — "metrics were computed at the network's 512-pixel resolution".

## D10 · LR screen on fold 0, fixed selection rule

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** Both arms are screened on fold 0 over {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}. The highest validation
  micro Dice wins, ties go to the smaller LR. If the winner is at an edge of what was tried, the next
  half-decade value beyond it is run first, at most twice per side. Code applies the rule.
- **Why:** equal tuning effort for both arms at a fifth of the cost of screening on every fold.
- **Alternatives rejected:** screening on all folds (≈ 135 GPU-hours); per-arm grids.
- **Evidence:** `tests/unit/test_stages.py`.
- **Article:** Methods; Limitations — "fold 0's validation score is optimistic because the LR was chosen on
  it; test scores are unaffected."

## D11 · Equal step budget: 12,500 steps at batch 8, validation every 1,250 steps

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** Every run takes 12,500 optimizer steps at batch size 8. The best of the 10 validation
  checkpoints by validation micro Dice is the run's model; ties go to the earlier step.
- **Why:** equal compute for both arms, within the budget.
- **Alternatives rejected:** epoch-based budgets; early stopping.
- **Evidence:** `configs/coco_person.cfg`.
- **Article:** Methods.

## D12 · Reporting and statistics fixed before training

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** Primary: the test micro Dice difference Celo2 − AdamW paired by fold, with its mean and 95%
  t-interval (4 degrees of freedom). Secondary: a paired bootstrap over test images for the fold ensembles;
  each arm's mean ± sd of all metrics; the cross-validated validation scores; training curves; optimizer cost;
  wall-clock time. No p-value headline.
- **Why:** with 5 folds a significance test is weak; the effect size with its interval is informative.
- **Alternatives rejected:** a Wilcoxon signed-rank test as primary (cannot reach p < 0.05 with 5 pairs).
- **Evidence:** `src/segstudy/stats.py`, `tests/unit/test_stats.py`.
- **Article:** Methods (statistics); Results.

## D13 · Shared optimization settings

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** Weight decay 0.1 in both arms; linear warm-up over 5% of the steps, then cosine decay to 0;
  AdamW with β = (0.9, 0.999), ε = 1e-8; Celo2 on parameters with ≥ 2 dimensions and AdamW β = (0.9, 0.95) at
  `mult_1d` = 1 on 1-D parameters; BatchNorm statistics never optimised; float32, matmul precision "highest".
- **Why:** carried from the 2026-10-27 design, following the Celo2 authors' recommended use.
- **Alternatives rejected:** per-arm weight decay.
- **Evidence:** `src/segstudy/optim/`.
- **Article:** Methods.

## D14 · CariesXrays phase, if it happens: fresh test set; pilot discarded

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted (applies only if the dental phase happens)
- **Decision:** 20% test plus 5 folds re-drawn from the 3,559 usable images; the pilot runs are not reported.
- **Why:** the pilot evaluated the old 713-image test set once.
- **Alternatives rejected:** keep the old test set with a caveat.
- **Evidence:** —
- **Article:** Methods (dental phase only).

## D15 · Self-hosted MLflow as the single source of results

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** Every run logs its git commit, manifest hash, train/validation (or test) id-list hashes, config
  hash and environment to the MLflow server on the training PC. The report is built from MLflow only.
- **Why:** one place for every number; every number traceable to code and data.
- **Alternatives rejected:** hand-written run folders and CSV indexes; a hosted MLflow.
- **Evidence:** `tests/integration/test_train.py`.
- **Article:** Reproducibility statement.

## D16 · Limitation: possible overlap between ImageNet pretraining and COCO

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** reported, not checked.
- **Why:** external to the study, identical for both arms, standard practice.
- **Alternatives rejected:** —
- **Evidence:** —
- **Article:** Limitations.

## D17 · Plain package; annotator moved out; old work archived

- **Date / decided by:** 2026-11-07 · Leonardo Novak
- **Status:** accepted
- **Decision:** A flat `segstudy` package without architectural layers; the annotator in its own repository;
  the dentseg and quantum code deleted, recoverable from `archive/pre-mlops`.
- **Why:** a study for an article, not a product.
- **Alternatives rejected:** layered (DDD) architecture; Hydra; Kedro/DVC pipelines.
- **Evidence:** —
- **Article:** not for article.

## D18 · No MLflow model registry

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** best checkpoints are run artifacts; no registry.
- **Why:** a study has no deployment.
- **Alternatives rejected:** registering each fold model.
- **Evidence:** —
- **Article:** not for article.

## D19 · Code and protocol frozen before training; every job runs from a pushed commit

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** The `protocol-v1` tag is created before the first training job. Each job runs in a clean
  worktree of a pushed commit; screen, CV and test jobs (and so the test lock) require a descendant of
  `protocol-v1`. A protocol change after the freeze needs a register entry first.
- **Why:** pre-registration: the protocol, data manifest and code cannot drift after results exist.
- **Alternatives rejected:** running from a working directory; rsync of uncommitted code.
- **Evidence:** `tests/integration/test_worker.py`.
- **Article:** Reproducibility — "The protocol, data manifest and code were frozen (git tag protocol-v1)
  before any training run."

## D20 · MLflow server without Docker

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** the server runs from the locked environment, started by `server/wsl/start.sh`.
- **Why:** one fewer moving part on Windows.
- **Alternatives rejected:** Docker Compose.
- **Evidence:** —
- **Article:** not for article.

## D21 · Backups after every job

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** after every job the worker copies the MLflow database (SQLite online backup) and new artifacts
  to `D:\segstudy-backup`; a failed backup is reported, never fatal.
- **Why:** otherwise the results live only inside the WSL disk image.
- **Alternatives rejected:** no backups; backups that can fail a job.
- **Evidence:** `tests/integration/test_worker.py`.
- **Article:** not for article.

## D22 · Seed = fold index, shared by both arms

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** in fold *k* both arms use seed *k*: identical data order, augmentation and decoder
  initialisation.
- **Why:** a paired comparison by fold.
- **Alternatives rejected:** independent seeds per arm; several seeds per fold (cost).
- **Evidence:** `tests/integration/test_train.py` (seed tag).
- **Article:** Methods; Limitations — "initialisation variance is not separated from fold variance".

## D23 · Per-sample random keys; runs resumable at any step

- **Date / decided by:** 2026-11-07 · Leonardo Novak, with Claude
- **Status:** accepted
- **Decision:** every random draw is keyed by (seed, fold, epoch, sample index).
- **Why:** an interrupted run's result equals an uninterrupted run's.
- **Alternatives rejected:** a sequential random stream.
- **Evidence:** `tests/integration/test_train.py::test_resume_equals_uninterrupted_and_logs_each_step_once`.
- **Article:** Reproducibility (optional).

## D24 · Celo2's learning rate: 1e-5

- **Date / decided by:** 2026-11-10 · the rule of D10, applied by code (`segstudy submit cv`); recorded by Claude
  for Leonardo Novak's review
- **Status:** accepted
- **Decision:** Celo2 runs the cross-validation, and so the test evaluation, at a peak learning rate of 1e-5.
- **Why:** on fold 0 it has the highest best-checkpoint validation micro Dice of the rates tried, 0.8679. It was
  the lowest rate of the grid, so D10's extension ran 3e-6 first; that scored 0.8588, which leaves 1e-5 inside
  the tried range.
- **Alternatives rejected:** by the rule, 3e-6 (0.8588), 3e-5 (0.8443), 1e-4 (0.8026), 3e-4 (0.7850) and
  1e-3 (0.7668). No rate diverged.
- **Evidence:** `docs/findings/2026-11-10-lr-screen.md`; MLflow experiment `coco-person`: screen parent
  `cb79a8f7966a4d8d8cb92fca5bb0baa4`, selected run `8efd4d388c0c41d68d7dbeeba6610c56`, extension run
  `8e9bd35fb6d2403398b6144a283a1190`; the tags `lr_selected` and `selection_note` of the CV parent
  `b8aeabe818de4764b0be5d550ddf1258`.
- **Article:** Methods (learning-rate selection); Results (screen table) — "For Celo2 the screen selected a peak
  learning rate of 1e-5. It was the lowest rate of the grid, so 3e-6 was also run, as the rule requires, and
  scored lower."

## D25 · AdamW's learning rate: 1e-4

- **Date / decided by:** 2026-11-10 · the rule of D10, applied by code (`segstudy submit cv`); recorded by Claude
  for Leonardo Novak's review
- **Status:** accepted
- **Decision:** AdamW runs the cross-validation, and so the test evaluation, at a peak learning rate of 1e-4.
- **Why:** on fold 0 it has the highest best-checkpoint validation micro Dice of the grid, 0.8715, with a lower
  score on each side, so it is inside the grid and no extension was owed.
- **Alternatives rejected:** by the rule, 1e-5 (0.8490), 3e-5 (0.8673), 3e-4 (0.8566) and 1e-3 (0.8172). No
  rate diverged.
- **Evidence:** `docs/findings/2026-11-10-lr-screen.md`; MLflow experiment `coco-person`: screen parent
  `476e4e13b86e46ba99d281fc5c6569b5`, selected run `9aec4aa5206b4117b052f047c37d5648`; the tags `lr_selected`
  and `selection_note` of the CV parent `a15386adef314e3d90ab9c591be33ab5`.
- **Article:** Methods (learning-rate selection); Results (screen table) — "For AdamW the screen selected a peak
  learning rate of 1e-4, inside the grid. Celo2 was screened at six rates and AdamW at five, because only
  Celo2's best rate was at an edge of the grid."

## D26 · Pinned Celo2 weight revision

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** `theta.state` is fetched from Hugging Face `amoudgl/celo2` at revision
  `cc0e7927ebe54bdaa4c538c9e7b28873721ddb87` and refused unless its SHA-256 is `3cc2eb5f…49159`.
- **Why:** the weights must be the exact file the study pins.
- **Alternatives rejected:** an unpinned "latest" download.
- **Evidence:** `tests/unit/test_weights_fetch.py`.
- **Article:** Reproducibility (with D01).

## D27 · A pixel that is both crowd and person counts as person

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** where a non-crowd person mask overlaps a crowd region, the pixel is labelled person (1), not
  ignore.
- **Why:** the instance outline is the precise annotation.
- **Alternatives rejected:** crowd always wins (ignore).
- **Evidence:** `tests/unit/test_coco.py::test_non_crowd_person_overrides_crowd`.
- **Article:** Methods (with D04).

## D28 · Fold ensemble from the stored 8-bit maps

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** the fold ensemble is the rounded mean of the five models' 8-bit probability maps, thresholded
  at ⌈0.5 · 255⌉ = 128.
- **Why:** the maps are what is stored, so the ensemble can be recomputed without inference; the difference
  from averaging float probabilities is at most 1/255 at the boundary.
- **Alternatives rejected:** averaging float probabilities (needs the models at report time).
- **Evidence:** `tests/integration/test_test_stage.py`.
- **Article:** Methods (with D12).

## D29 · Bootstrap settings

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** 10,000 resamples of the test images, seed 20261107, percentile 95% interval.
- **Why:** standard settings; the fixed seed makes the interval reproducible.
- **Alternatives rejected:** BCa intervals (more machinery for little change at n = 5,000).
- **Evidence:** `tests/unit/test_stats.py`.
- **Article:** Methods (with D12).

## D30 · Near-duplicate features use the training encoder

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** the manifest's encoder features come from the study's ImageNet ResNet18 encoder, on images
  resized to 256×256 with area averaging; the manifest records whether the encoder was pretrained.
- **Why:** the same pinned weights the study trains from; no extra model.
- **Alternatives rejected:** a separate image-retrieval model (another dependency to pin).
- **Evidence:** `manifests/coco_person_v1.json` (`params.encoder_pretrained`).
- **Article:** Methods (with D08).

## D31 · A run's settings are immutable once recorded

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** a run that has recorded its config identity, manifest or fold refuses to continue with
  different ones, even before its first checkpoint; changed settings need a new job.
- **Why:** MLflow parameters cannot change, and a run must describe exactly one setting.
- **Alternatives rejected:** restarting silently with the new settings.
- **Evidence:** `tests/integration/test_train.py::test_resume_refuses_changed_config_or_manifest`.
- **Article:** not for article.

## D32 · Exactly-once metrics and whole-file checkpoints

- **Date / decided by:** 2026-11-07 · Claude (implementation; carries the 2026-11-02 crash-recovery work)
- **Status:** accepted
- **Decision:** metric rows not yet sent to MLflow are stored inside `checkpoint_last/`; checkpoints are written
  as a temporary file, fsynced and renamed; a resumed run sends only the rows MLflow lacks.
- **Why:** a crash or reboot neither loses nor duplicates a metric, and never leaves half a checkpoint.
- **Alternatives rejected:** logging every step immediately (duplicates on resume).
- **Evidence:** `tests/integration/test_train.py`.
- **Article:** Reproducibility (optional).

## D33 · Jobs need a clean, pushed tree

- **Date / decided by:** 2026-11-07 · Claude (implementation), recorded for review
- **Status:** accepted
- **Decision:** `segstudy submit` refuses a working tree with uncommitted changes or untracked files, and a
  HEAD that is not on GitHub.
- **Why:** a job runs from its commit on the PC; anything not committed and pushed would silently be missing.
- **Alternatives rejected:** warning instead of refusing.
- **Evidence:** `tests/integration/test_queue.py`.
- **Article:** not for article.

## D34 · The screen is complete before the CV; a diverged LR counts as the worst

- **Date / decided by:** 2026-11-07 · Claude (fix from the final code review), recorded for review
- **Status:** accepted (refines D10)
- **Decision:** `submit cv` refuses until every screen job of the arm, grid and extensions alike, has a final
  outcome: finished, or diverged (non-finite loss, tagged `diverged=true`). A killed job, or one that failed for
  another reason, blocks the CV until it is resumed. A diverged LR counts as tried with the worst score, so it
  can neither win nor be owed again. If every LR diverges, nothing proceeds without a new decision entry.
- **Why:** selecting from an incomplete grid would break the equal tuning effort D10 promises; and without a
  final outcome for divergence, an edge LR that diverges would be owed forever and the CV could never start.
- **Alternatives rejected:** ignoring unfinished runs (silent); re-running a diverged LR with another seed.
- **Evidence:** `tests/unit/test_stages.py::test_a_diverged_lr_counts_as_tried_with_the_worst_score`,
  `tests/integration/test_queue.py::test_cv_refuses_a_killed_or_failed_screen_job`.
- **Article:** Methods — "A learning rate whose training diverged counted as tried with the worst score; the
  cross-validation started only once every screened learning rate had a final outcome."

## D35 · Photos uploaded together are linked too (refines D08)

- **Date / decided by:** 2026-11-08 · Leonardo Novak, with Claude
- **Status:** accepted (refines D08)
- **Decision:** besides D08's pHash and feature rules, two images are linked if their Flickr photo ids (from
  COCO's `flickr_url`) differ by at most 2,000,000 *and* their encoder features have cosine ≥ 0.85
  (`data.flickr_max_id_gap`, `data.flickr_min_cosine`). Links group pool images and drop pool images linked to
  a test image, as in D08. pHash ≤ 8 bits and cosine ≥ 0.95 stay as they were.
- **Why:** the first manifest's audit (run `6f82c760`) passed D08's thresholds, but its page showed about 23
  same-shoot pairs (burst shots, the same people a moment later) split across folds and between pool and test,
  at cosine 0.921–0.949, while look-alikes from different scenes reached 0.93. No cosine cut-off separates them.
  Flickr numbers photos in upload order, so one person's photos of one event have nearby ids: 22 of the 23
  same-shoot pairs were at most 1.12 million ids apart, and 38 of 41 look-alikes were at least 92 million
  apart (the other 3, at 33 thousand to 1.86 million, are photos of the same event). The id alone is not
  enough: 6% of test photos have an unrelated pool photo within 10,000 ids. So the rule needs both: close ids
  and features above the typical nearest neighbour (median 0.837).
- **Alternatives rejected:** cosine ≥ 0.92 (still misses same-shoot pairs below it, and chains look-alikes such
  as ski slopes into large groups); keeping D08 alone and reporting the leak as a limitation (avoidable leakage
  into test); the Flickr id alone (links thousands of unrelated photos); a stronger image-retrieval model
  (another model to pin, and still a similarity cut-off).
- **Evidence:** `docs/findings/2026-11-08-leakage-audit.md` (the labelled pairs, the id gaps, the rebuilt
  manifest's audit); `tests/unit/test_similarity.py::test_flickr_links_need_close_ids_and_similar_features`,
  `tests/unit/test_audit.py::test_audit_flags_a_pool_image_uploaded_with_a_test_image`,
  `tests/integration/test_jobs.py::test_manifest_job_logs_manifest_and_audit`.
- **Article:** Methods (leakage control, with D08) — "Because COCO images are Flickr photos, images uploaded
  close together (Flickr ids within 2 million) and visually similar (cosine ≥ 0.85) were also grouped, which
  keeps burst shots of one scene in one fold."

## D36 · A pool image connected to a test image through any chain of links is dropped (refines D08)

- **Date / decided by:** 2026-11-08 · Leonardo Novak, with Claude
- **Status:** accepted (refines D08)
- **Decision:** the links of D08 and D35 are computed over all drawn pool images and the test set together. Every
  pool image whose connected component contains a test image is dropped, not only the pool images linked to a
  test image directly. The links among the remaining pool images make the groups, as before. D35's cosine floor
  stays at 0.85.
- **Why:** before, a pool image was dropped only if it was linked to a test image itself. In a burst of three
  photos with one in test, the photo linked only to the dropped one stayed in the pool and leaked the scene into
  test. The second manifest (run `54df181a`) made the gap visible: the Flickr rule added hundreds of links, so
  such chains became likely.
- **Alternatives rejected:** direct links only (the gap above); lowering D35's cosine floor to 0.75 in the same
  rebuild (its weakest links at 0.85 were still about 90% the same shoot, so more same-shoot pairs lie below,
  but the floor stays at 0.85 and that residual is reported in the findings).
- **Evidence:** `docs/findings/2026-11-08-leakage-audit.md`;
  `tests/unit/test_manifest.py::test_pool_images_chained_to_a_test_image_are_dropped`,
  `tests/integration/test_jobs.py::test_manifest_job_logs_manifest_and_audit` (a planted chain); the manifest's
  `counts.dropped_through_chain`.
- **Article:** Methods (leakage control, with D08) — "Groups were formed over the pool and the test set together,
  and every pool image grouped with a test image was removed from the pool."

## D37 · The article adds three exploratory analyses; its numbers are generated and checked

- **Date / decided by:** 2026-11-11 · Claude, while drafting the article at Leonardo Novak's request
- **Status:** proposed (the author has not reviewed the draft yet)
- **Decision:** the article (`paper/main.tex`, IEEE conference format) reports the protocol's results unchanged
  and adds three analyses that were chosen after the test results were known: (1) the validation score after
  each of the ten validations, with the difference paired by fold and the first validation that reaches a target
  score; (2) the training loss and the norm of the applied update, averaged over the 1,250 steps before each
  validation; (3) the two fold ensembles broken down by person-area bin (no person, small, large), with a paired
  bootstrap interval per bin. The article names the three in its statistics section and labels them exploratory
  where they appear; their intervals are not adjusted for the number of comparisons. The protocol's secondary
  quantities that `segstudy report` does not tabulate (the screen's scores, optimizer update time and memory,
  wall-clock time) are collected from MLflow by `paper/analysis/fetch_mlflow.py`. No number reaches the article
  by hand: the tables are written by `paper/analysis/tables.py`, and every number typed in a sentence is
  recomputed and compared with the text by `paper/analysis/check_numbers.py`.
- **Why:** the protocol's result is one number with its interval. A reader also asks how the two optimizers got
  there (Celo2 led on validation for most of training and ended behind on test) and on which images they differ
  (the micro and the per-image differences have opposite signs). Answering needs analyses the protocol did not
  plan, so they must be marked as such: they describe and suggest, they do not confirm. The generated tables
  and the text check are there because a typed number goes stale as soon as a result or a sentence changes.
- **Alternatives rejected:** report only the protocol's numbers (the opposite signs of the micro and macro
  differences would stay unexplained); present the three analyses as results (they were chosen with the outcome
  in view, and the target scores and the bins' comparison were not fixed in advance); add them to
  `segstudy report` (it would change the code and the committed report after the test evaluation; the report
  stays the confirmatory record and the article's analysis lives apart in `paper/analysis/`); adjust the
  intervals for multiple comparisons (there is no family fixed in advance to adjust over; the article states
  that they are unadjusted).
- **Evidence:** `paper/analysis/supplementary.py` (it reproduces the report's bootstrap exactly before adding its
  own) and its tables in `paper/analysis/out/`; `paper/analysis/check_numbers.py` (257 checks pass after D38; of the 357
  numbers typed in the text, a change of one digit is noticed for 340, and the other 17 are names, layout and
  definitions, listed in `paper/README.md`); `docs/research/2026-11-11-article-literature-facts.md` (the
  numbers quoted from other papers).
- **Article:** Methods (statistical analysis) — "Three analyses were added after the results were known and are
  labeled exploratory where they appear." Results (convergence; analysis by person size) and Discussion.

## D38 · The article is about the optimizer comparison; the protection of the split is one paragraph

- **Date / decided by:** 2026-11-11 · Leonardo Novak (the instruction); Claude chose what stays in short form
- **Status:** accepted (the two short passages that stay are open to the author's review)
- **Decision:** the article presents itself as a comparison of two optimizers on a segmentation task, no longer
  as a leakage-controlled study. Its title is "Celo2 Versus AdamW for Fine-Tuning a U-Net on COCO Person
  Segmentation" (before: "...: A Leakage-Controlled Comparison on COCO Person Segmentation"). Removed from the
  text: the contribution "a leakage-controlled protocol"; the related-work subsection on data leakage and the
  two references only it cited (Kapoor and Narayanan; Barz and Denzler); the methods subsection "Leakage
  Control" (the three criteria with their thresholds, the audit of the first split, the sizes of the groups);
  the keyword "data leakage"; the numbers of the final audit in the limitations. Kept in short form: one
  paragraph in "Task and Data" (what was linked, the 141 pool images removed, the 19,859 left, linked images
  in one fold) and two sentences in the limitations (similar photographs may remain on both sides of a split;
  ImageNet was not checked against COCO). The study does not change: the split, D08, D30, D35 and D36 stand.
- **Why:** the author asked for it: the subject of the paper is the segmentation comparison of Celo2 and AdamW.
  The linking of photographs is a property of the split, not a result. The paragraph stays because Table I shows
  a pool of 19,859 images where 20,000 were drawn, and because the folds are grouped. The two sentences stay so
  that the article does not imply a split cleaner than the audit found.
- **Alternatives rejected:** keep the leakage-controlled framing (not the subject of the paper); remove every
  mention (the pool size of Table I would have no explanation, and a known limitation would be left out); move
  the full description to an appendix (no room in eight pages; the repository holds it).
- **Evidence:** `paper/main.tex` (8 pages before and after; the extracted text went from 43,086 to 40,653
  characters); `paper/analysis/check_numbers.py` (257 checks pass; the checks of the removed sentences are gone,
  and it still checks that no group is split across folds and that no image is in the pool and in the test
  set). The full account stays in `docs/protocol.md`, D35, D36 and `docs/findings/2026-11-08-leakage-audit.md`.
- **Article:** Methods (Task and Data), last paragraph; Discussion (Limitations, "Data"). This replaces the
  "Methods (leakage control)" named in the Article field of D08, D35 and D36: their draft sentences with
  thresholds are not in the article.

## D39 · A third arm, ELO-Celo2, added after the primary result (revises D02)

- **Date / decided by:** 2026-11-14 · Leonardo Novak
- **Status:** accepted
- **Decision:** ELO-Celo2 joins the study as a third arm and goes through the stages the other two went
  through, unchanged: the LR screen on fold 0 over the same grid with the same selection rule (D10, D34), the
  5-fold cross-validation at the selected rate (D07, D11, D22), and one evaluation on the 5,000 test images
  (D05). The primary comparison stays Celo2 − AdamW (D12) and its table, `primary.csv`, never changes. The new
  arm is compared with each of the two by the same fold-paired difference and the same paired bootstrap, in
  `added_arms.csv` and two more rows of `bootstrap.csv`. It enters the report only once its test evaluation has
  finished. D02's "two arms only" now reads "two primary arms and one added arm"; its exclusion of the quantum
  and Muon arms stands.
- **Why:** to compare the three optimizers by one method. ELO-Celo2 is Celo2's architecture with weights
  meta-trained by a newer method from the same group, reported to beat Celo2 on every task its paper evaluates
  (Huang et al., arXiv 2607.06772, Table 1 and Fig. 5), and here Celo2 ended 0.0032 test micro Dice below
  AdamW. It is also the next reference for any later change to the learned update rule.
- **Alternatives rejected:** the screen only, on validation (no test number comparable with the two arms); one
  run at a hand-picked rate (not the tuning effort the other arms had); replacing the Celo2 arm (the primary
  result is Celo2 − AdamW and is already reported).
- **Evidence:** `tests/unit/test_config.py` (the Celo2 and AdamW run fingerprints are unchanged by the new
  config section), `tests/unit/test_report.py` and `tests/integration/test_end_to_end.py` (the primary table is
  byte-identical with and without the added arm).
- **Article:** Methods (scope) and Limitations — "ELO-Celo2 was added after the Celo2–AdamW result was known.
  It followed the same protocol, but its comparisons were not planned before the test set was first scored; we
  report them separately from the primary comparison." The test images were scored once for each arm's
  finished models, as D05 requires, and no setting of any arm was changed after a test score was seen.

## D40 · ELO-Celo2 runs with its authors' recipe and pinned weights

- **Date / decided by:** 2026-11-14 · Leonardo Novak (the recipe); Claude (the reading of the sources)
- **Status:** accepted
- **Decision:** the arm is `celo2_optax`'s forward pass at the commit already pinned (`bb7fd56`), with
  (1) the weights `model.safetensors` of Hugging Face `DiamondXL/elo-celo2` at revision
  `3bb134297a0d48ef0c31546219cf1beff50b9866`, SHA-256 `e2d9b3ed…f2cd`; (2) the gradient clipped element-wise to
  ±1000 and then to global norm 1.0; (3) bias-corrected accumulators as MLP features; (4) AdamW with
  β = (0.9, 0.95) and bias correction on 1-D parameters at 20 × the learning rate. Weight decay 0.1 and the
  schedule are D13's, shared with the other arms. The four settings are keys of `[optim.elo_celo2]`.
- **Why:** each arm runs as its authors recommend, as D13 did for Celo2. (2)–(4) are the settings of the two
  evaluation commands in the ELO repository's README (`ELO_Celo2LOpt` with `meta_train=False`, ViT-B/16 and
  GPT-2; github.com/xiaol827/ELO at `f6744c9`): `clip_grad=True`, `clip_norm=1.0`, `bias_correction=True`,
  `adam_bias_correction=True`, `adam_lr_mult=20`, and weight decay 0.1 for the language model. That repository's
  `celo2_optax.py` is byte-identical to the pinned one, so no new optimizer code had to be trusted; the arm
  differs from Celo2's in the weight file and in these settings.
- **Alternatives rejected:** only swapping the weight file under Celo2's recipe (it isolates the weights but
  runs them outside the recipe their authors evaluated them with); both recipes as two arms (twice the cost);
  PyLO's defaults for `ELO_CELO2_naive` (`adam_lr_mult` = 1 and no bias correction of the features: the
  PyTorch port's defaults differ from the commands that produced the paper's results).
- **Evidence:** `src/segstudy/optim/elo_celo2.py` and `tests/unit/test_elo_celo2.py`;
  `docs/research/2026-11-14-celo-family-characteristics.md` §4.
- **Limitations to state:**
  - The comparison ELO-Celo2 − Celo2 mixes two things: the weights and the three recipe settings. This study
    cannot separate them.
  - The weights are published for PyTorch. Their names are mapped back by the inverse of the authors' converter
    (`scripts/convert_celo2_checkpoint.py` of github.com/Belilovsky-Lab/pylo at `d05c6c1`), which copies each
    tensor without transposing. The mapping could not be checked numerically against a second file:
    `DiamondXL/celo2`, the Celo2 weights in the same format, is a different checkpoint from the official
    `amoudgl/celo2` `theta.state` used by the Celo2 arm (no value in common).
  - The paper's evaluations average the checkpoints of outer steps 97,500–100,000; the model card does not say
    whether the published file is that average.
  - Global-norm clipping to 1.0 makes the gradient's elements small on a 14-million-parameter network, where
    the ε terms inside the MLP features matter; the authors evaluated the recipe on ViT-B/16, ResNet-50 and
    GPT models, not on a U-Net.
- **Article:** Methods (optimizers) — "ELO-Celo2 used the Celo2 update rule with the weights released by its
  authors and the settings of their evaluation commands: gradient clipping at global norm 1, bias-corrected
  input statistics, and a 20× learning rate for one-dimensional parameters."

## D41 · ELO-Celo2's learning rate: 1e-5

- **Date / decided by:** 2026-11-15 · the rule of D10, applied by code (`segstudy submit cv`); recorded by Claude
  for Leonardo Novak's review
- **Status:** accepted
- **Decision:** ELO-Celo2 runs the cross-validation, and so the test evaluation, at a peak learning rate of 1e-5.
- **Why:** on fold 0 it has the highest best-checkpoint validation micro Dice of the rates tried, 0.8765. It was
  the lowest rate of the grid, so D10's extension ran 3e-6 first; that scored 0.8694, which leaves 1e-5 inside
  the tried range.
- **Alternatives rejected:** by the rule, 3e-6 (0.8694), 3e-5 (0.8675), 1e-4 (0.8358), 3e-4 (0.7794) and
  1e-3 (0.6642). No rate diverged.
- **Evidence:** `docs/findings/2026-11-15-elo-celo2-lr-screen.md`; MLflow experiment `coco-person`: screen
  parent `e02646e78b5c47a389b032e30d3b47cc`, selected run `e6b3ca3c787b4eda87fbc37bf2cf7418`, extension run
  `67d11313d78b4033a0210535f63264f4`; the tags `lr_selected` and `selection_note` of the CV parent
  `589a668b57df4ca3b3f6d134671f86a9`.
- **Article:** Methods (learning-rate selection); Results (screen table) — "For ELO-Celo2 the screen selected a
  peak learning rate of 1e-5, the rate it selected for Celo2. It was the lowest rate of the grid, so 3e-6 was
  also run, as the rule requires, and scored lower."

## D42 · The article reports ELO-Celo2 as an added arm, in every table

- **Date / decided by:** 2026-11-16 · Leonardo Novak (the framing, the scope, the length); Claude drafted the text
- **Status:** accepted for the draft (the author has not reviewed the new text yet)
- **Decision:** the article keeps Celo2 − AdamW as the primary, planned comparison and reports ELO-Celo2 as an
  added arm (D39) with its own results subsection, a Methods subsection for its recipe (D40) and the two added
  comparisons in a table of paired differences that marks each column "primary" or "added". The title becomes
  "Celo2 and ELO-Celo2 Versus AdamW for Fine-Tuning a U-Net on COCO Person Segmentation". The three analyses of
  D37 (validation score by step, training loss and update size, breakdown by person size) are redone with the
  three optimizers and stay labeled exploratory. The article may exceed eight pages; cutting it to a venue's
  limit is left for later. The Acknowledgment keeps only the funding placeholder, at the author's instruction.
- **Why:** the added arm has the best result of the study, and a reader must see both that result and that it
  was not planned before the test set was first scored. Putting the three optimizers in the same tables makes
  the comparison readable; naming the columns keeps the planned comparison apart from the added ones.
- **Alternatives rejected:** presenting a three-optimizer comparison with ELO-Celo2 as the headline (it hides
  that the arm came after the test result); a short section and one extra table with the title unchanged (the
  best result of the study would be an aside); leaving the exploratory analyses with two optimizers.
- **Consequences recorded here:**
  - *The cost benchmark was repeated.* `segstudy bench` ran again on 2026-11-16 with the three optimizers in one
    job (MLflow run `d2951e82`), and the article takes all three update costs from it: 83.1 ms for Celo2, 2.3 ms
    for AdamW, 91.7 ms for ELO-Celo2. The first job (run `a0c083ae`, 2026-11-08) had given
    76.813 ms for Celo2 and 2.005 ms for AdamW, the values of the earlier draft. The article quotes them as a
    measure of how much one job differs from another.
  - *A sentence of the earlier draft was wrong by now.* It said the published evaluation of Celo2 has no
    convolutional network. The ELO paper trains a ResNet-50 from scratch with Celo2, so the article now says that
    fine-tuning and dense prediction are what had not been evaluated, and cites that ResNet-50.
  - *The primary pair's numbers did not change*, apart from the update cost: the supplementary tables keep the
    primary pair's columns and add the added arm's beside them.
- **Evidence:** `paper/main.tex`; `paper/analysis/check_numbers.py` (the section "the added arm, ELO-Celo2");
  `paper/analysis/out/`; `docs/research/2026-11-14-celo-family-characteristics.md` (what the ELO paper reports).
- **Article:** the whole text; Methods (Protocol, "Added arm"; Statistical Analysis), Results ("Test Accuracy:
  ELO-Celo2, the Added Arm"), Discussion ("The added arm"; Limitations, "Added arm").

## D43 · A fourth arm, Quant-ELO-Celo2: a simulated 4-qubit layer in ELO-Celo2's update network

- **Date / decided by:** 2026-11-16 · Leonardo Novak (to test a quantum variant of the best arm; the circuit
  replaces only the second hidden layer; 4 qubits; no classical network is meta-trained here as a control; the
  meta-training uses the ELO authors' package and tasks); Claude (the circuit below, its simulation, the
  checkpoint rule, the tests)
- **Status:** accepted; design and code fixed before any training run of the arm
- **Decision:** the study gains an arm, `quant_elo_celo2`, that is ELO-Celo2 (D40) with one change. ELO-Celo2
  computes each kernel entry's update with a network 30 features → 8 → 8 → 3 (347 trainable values). In the
  new arm the second hidden layer, relu(h·W + b) with 72 values, is replaced by a simulated quantum circuit
  that also maps h ∈ R⁸ to 8 numbers and also has 72 trainable values, so the network keeps 347
  (248 + 72 + 27). The figure `docs/figures/quant_elo_celo2_circuit.pdf` shows it.
  - *Circuit.* 4 qubits from |0000⟩; only RY rotations and CNOT gates, so the state is 16 real numbers. A
    block is: an RY by an encoded angle on each qubit, an RY by a trainable angle on each qubit, CNOTs in a
    ring (0→1, 1→2, 2→3, 3→0). A round is two blocks, the first encoding h₀…h₃ and the second h₄…h₇. The
    circuit is 3 rounds, each with its own trainable values (data re-uploading).
  - *Encoding.* a_j = π · tanh(s_j · h_j + c_j), with a trainable scale s_j and offset c_j per round, so a
    large h saturates instead of wrapping around.
  - *Read-out.* ⟨Z_q⟩ of the four qubits and ⟨Z_q Z_q′⟩ of the four neighbouring pairs of the ring: 8 values
    in [−1, 1], with no activation after them.
  - *Trainable values.* Per round 8 scales, 8 offsets, 8 angles; 3 rounds give 72. Initialised with the
    scales from the truncated normal the reference uses for a layer with 8 inputs, offsets at zero, angles
    uniform in [−π, π].
  - *Simulation.* Exact state-vector arithmetic in JAX (`src/quantlo/layer.py`), compiled with the rest of the
    update and run on the training GPU. No quantum hardware and no sampling noise. PennyLane is a test-only
    dependency: the tests compare the layer with PennyLane's simulator and with explicit 16 × 16 matrices.
  - *Everything else is ELO-Celo2's*: the 30 features, the first and the output layer, Newton–Schulz
    orthogonalisation, the unit-RMS update, and the recipe of D40 (clip to ±1000 and to global norm 1.0,
    bias-corrected features, AdamW (0.9, 0.95) at 20 × the rate on 1-D parameters, weight decay 0.1). A test
    holds the repeated forward pass to the authors' code bit for bit when the classical layer is put back.
  - *Weights.* A circuit cannot reuse the classical layer's weights, so the whole network is meta-trained
    again, with the ELO authors' code (github.com/xiaol827/ELO at `f6744c9`, not edited) and the meta-training
    command of its README for ELO-Celo2: 100,000 outer steps on four 8 × 8 image-classification tasks (MNIST,
    Fashion-MNIST, CIFAR-10, SVHN), Muon as expert, seed 0. The command differs from the README's only in the
    optimizer class and the run's name (`metatrain/`). The weights used are the mean of the checkpoints of
    outer steps 97,500 to 100,000, the authors' own rule for ELO-Celo2; the last checkpoint is kept too. A
    weight file is used only if the meta-training environment (JAX 0.9) and the study's (JAX 0.12) compute the
    same update from it (`quantlo.crosscheck`, tolerance 10⁻⁹ in float64).
- **Why:** ELO-Celo2 is the best arm of the study (D41 and the report), and the study is a set of comparisons;
  the question is whether a quantum layer gives any gain on top of it. Replacing one layer by a circuit with
  the same number of trainable values keeps ELO-Celo2 itself as the reference: same inputs, same size, same
  recipe. Meta-training on the authors' tasks keeps the test the same as for ELO-Celo2: an update rule learned
  on tiny classifiers, applied to a segmentation model it has never seen. The circuit is fixed here, before
  any result, so that it cannot be tuned on the study's data.
- **Alternatives rejected:** the circuit in place of the whole network (the furthest from ELO-Celo2, and most
  trainable values would still be a classical encoding of 30 features into angles); a small circuit that
  corrects the published network's output (the weakest claim, and it needs a classical control of the same
  size); a quantum layer in the segmentation model's decoder trained by a learned optimizer (the design of
  2026-10-26, a different question: it changes the model, not the optimizer); running the circuit on quantum
  hardware or with sampled measurements (14.3 million circuit evaluations per training step); meta-training a
  classical ELO-Celo2 here as a control (declined by the author: one more meta-training run; the limit this
  leaves is stated in D44); PennyLane at run time (one circuit per kernel entry must be a few array operations
  compiled with the update).
- **Evidence:** `src/quantlo/` and its tests (`tests/unit/test_qlayer.py`, `test_quant_transformation.py`,
  `test_quant_checkpoint.py`); `src/segstudy/optim/quant_elo_celo2.py`; `metatrain/README.md`;
  `tools/draw_quant_circuit.py` (the figure is drawn from the list of gates the simulator runs);
  `docs/findings/2026-11-16-elo-metatraining-spike.md` (the meta-training runs on the study's PC in about
  11.6 h; the update fits on the real model and takes 189 ms against 39 ms for ELO-Celo2; the two environments
  agree to 2 × 10⁻¹⁴).
- **Article:** Methods (a subsection for the quantum layer, with the circuit figure; "Added arm").

## D44 · The comparison planned for Quant-ELO-Celo2, fixed before any run of the arm

- **Date / decided by:** 2026-11-16 · Claude proposed; Leonardo Novak approved it with the design of D43
- **Status:** accepted; recorded while the meta-training of D43 was still running, before any weight file
  existed and before any segmentation run of the arm
- **Decision:** the arm runs the protocol unchanged (learning-rate screen on fold 0 with the rule of D10,
  five-fold cross-validation, one evaluation on the 5,000 test images). Its planned comparison is
  **Quant-ELO-Celo2 − ELO-Celo2** on test micro Dice, paired by fold: mean, standard deviation and 95%
  t-interval, computed as the study's primary comparison is (D12). The paired bootstrap of the two fold
  ensembles is reported as secondary. **"A gain" means that the fold-paired t-interval lies above zero. Every
  other outcome is "no gain"**, including an interval below zero, and is reported as plainly. If the two
  intervals disagree, the t-interval decides. The arm is also tabulated beside AdamW and Celo2. The primary
  comparison of the study stays Celo2 − AdamW; this one is an added comparison (`added_arms.csv`), like
  ELO-Celo2's (D39).
- **Why:** the arm was designed after three arms had been scored on the test set, so what counts as a
  favourable result has to be written down before the arm has any result. The fold-paired interval is the
  study's rule for every comparison, and using it again keeps the four arms comparable.
- **Limits known now** (to be stated with the result, whatever it is):
  - *No classical control meta-trained here.* The reference is ELO-Celo2 with the weights its authors
    published. A difference between the two arms mixes the quantum layer with everything that differs between
    this meta-training run and theirs: the machine and software versions, the run-to-run variation of
    meta-training, and which checkpoint they published. The comparison answers "does this update rule,
    meta-trained on the same tasks with the same code, do better or worse than ELO-Celo2 on this segmentation
    task"; it cannot say that the layer is the cause.
  - *One meta-training run.* Its run-to-run variation is not measured.
  - *The test set is reused.* It will have been scored by four arms, and the fourth was designed knowing the
    first three results.
  - *One circuit.* A result of "no gain" says that this circuit did not help, not that no circuit can.
  - *The limits of the whole study:* one dataset, one model, one training budget, one seed per fold.
- **Alternatives rejected:** comparing against AdamW as the planned comparison (the question is what the
  layer adds to ELO-Celo2); the bootstrap as the deciding interval (D12 chose the fold-paired one, and the two
  disagreed once already); deciding what a gain is after seeing the scores.
- **Evidence:** D12 (the statistics), D39 (how an added arm is reported), D43 (the design);
  `src/segstudy/report.py` (`COMPARISONS`, once the arm is registered).
- **Article:** Methods (Statistical Analysis; "Added arm"), Results (the arm's subsection), Limitations.

## D45 · The weights of Quant-ELO-Celo2: the averaged checkpoints of the one meta-training run

- **Date / decided by:** 2026-11-17 · Claude, applying the rule Leonardo Novak approved with the design of D43
- **Status:** accepted; taken before any segmentation run of the arm
- **Decision:** the arm uses `averaged.msgpack` (SHA-256
  `5df17eb2397e827cf608c035b5ca3f39aec1e703a7f18d455fada2bd191b28d6`): the plain mean of the six checkpoints
  of outer steps 97,500 to 100,000 of the meta-training run `quant_elo_celo2` (100,000 outer steps, the ELO
  authors' code at `f6744c9` and their command, seed 0, 2026-11-16 to 2026-11-17 on the study's PC). The file
  of the last checkpoint alone (`last.msgpack`, `5ad6aedd…382b`) is kept and not used. All 201 checkpoints,
  the final state of the meta-trainer, the logs and the metrics are archived on the PC and off it, for a later
  release of the weights.
- **Why:** averaging the checkpoints of steps 97,500 to 100,000 is what the authors do for ELO-Celo2, and the
  arm follows their procedure wherever it can (D43). The rule fixed before the run was to use the averaged
  file unless its loss is not finite or more than 2% above the last checkpoint's. Evaluated with the
  package's own benchmark mode (the four meta-training tasks, 2,000 steps, three seeds, the same for both),
  the averaged file is 0.4% below the last one on the final training loss (0.861 against 0.864) and 0.3%
  below on the test loss (0.896 against 0.899). Both files pass the cross-environment check (largest
  difference 9 × 10⁻¹⁵ against a tolerance of 10⁻⁹).
- **What the run showed, and did not:** the run completed without interruption and without a non-finite
  loss. Through the same evaluation the authors' published ELO-Celo2 weights reach a mean test loss of 0.923
  and an accuracy of 0.695, against 0.896 and 0.703 for the averaged file: on the tasks both were
  meta-trained on, the quantum network is about as good an optimizer as the classical one. That is evidence
  that the meta-training worked, and nothing more: three seeds, no interval, the meta-training tasks, and
  weights from different runs. On the training loss averaged over the whole 2,000 steps the published
  weights are the better ones (1.065 against 1.080). It says nothing about segmentation and is not a result
  of the study.
- **Departure from the design:** the design asked for the float32 difference between the two environments to
  be recorded beside the float64 one. It was not: the comparison tool only runs in float64. The check that
  gates the file is the float64 one, which passed; the study trains in one environment.
- **Alternatives rejected:** the last checkpoint (no better, and not the authors' rule); choosing the
  checkpoint by its score on the study's data (that would tune the optimizer on the task it is supposed never
  to have seen); a second meta-training run to pick the better one (the budget is one run, and picking would
  bias the comparison of D44).
- **Evidence:** `docs/findings/2026-11-17-quant-elo-celo2-metatraining.md`;
  `metatrain/runs/quant_elo_celo2/record.json` and `loss.csv`; `metatrain/eval_all.sh`.
- **Article:** Methods ("Added arm": how the weights were obtained), Limitations (one meta-training run).

## D46 · Quant-ELO-Celo2's learning rate: 1e-5

- **Date / decided by:** 2026-11-18 · the rule of D10, applied by code (`segstudy submit cv`); recorded by Claude
  for Leonardo Novak's review
- **Status:** accepted
- **Decision:** Quant-ELO-Celo2 runs the cross-validation, and so the test evaluation, at a peak learning rate
  of 1e-5.
- **Why:** on fold 0 it has the highest best-checkpoint validation micro Dice of the rates tried, 0.8722. It was
  the lowest rate of the grid, so D10's extension ran 3e-6 first; that scored 0.8680, which leaves 1e-5 inside
  the tried range.
- **Alternatives rejected:** by the rule, 3e-6 (0.8680), 3e-5 (0.8547), 1e-4 (0.8150), 3e-4 (0.7608) and
  1e-3 (0.6361). No rate diverged.
- **Evidence:** `docs/findings/2026-11-18-quant-elo-celo2-lr-screen.md`; MLflow experiment `coco-person`: screen
  parent `a5af00c264ad4a6eb2f82c16a20edf60`, selected run `d1e4a1fb6c9a4e33b863589ff0241608`, extension run
  `f450ae5fbce14b46b4a5357e8f016bc5`; the tags `lr_selected` and `selection_note` of the CV parent
  `796df7638bd6415b883019888e28c9ed`.
- **Article:** Methods (learning-rate selection); Results (screen table) — "For Quant-ELO-Celo2 the screen
  selected a peak learning rate of 1e-5, the rate it selected for Celo2 and ELO-Celo2. It was the lowest rate
  of the grid, so 3e-6 was also run, as the rule requires, and scored lower."

## D51 · An exploratory test, kept apart from the study: amplitude loading run by PennyLane (2026-12-01)

*Numbering: D47 to D53, except this one, are decisions about the article. They are in the author's working
copy with the article and are committed with it, so this log reads D46, D51, D54 until then. The numbers are
kept so that no decision is ever renumbered.*

- **Decision:** a separate test, Quant-Amp-ELO-Celo2, of a different quantum layer in ELO-Celo2's update
  network. The eight inputs of the second hidden layer are loaded at once as the amplitudes of four qubits
  (`[h0 … h7, 1, 0 × 7]`, normalised; the constant keeps the size of h and makes h = 0 a valid state), followed
  by a Hadamard on each qubit, one R_Y per qubit (4 trainable values) and the ring of CNOTs; read-out as in
  Quant-ELO-Celo2 (⟨Z⟩ × 4, ⟨ZZ⟩ × 4). The circuit is defined and executed by PennyLane 0.45.1
  (`default.qubit`, JAX interface, back-propagation), not by a simulator written for the study, and is checked
  against explicit 16 × 16 matrices. One meta-training run with the ELO authors' code at the pinned f6744c9 and
  Quant-ELO-Celo2's command (only the optimizer class changes), then the evaluation on the four meta-training
  tasks. The work stops there and the results go to the author.
- **Why:** the author's hypothesis that the inputs should enter the circuit at once by amplitude, with a
  Hadamard and a single layer of rotations; and the author's requirement that the circuit be run by PennyLane.
- **Kept apart:** everything is in `experiments/quant_amp/` on branch `exp/quant-amp-pennylane`, with its own
  Python environment (JAX 0.9, as the meta-training environment) and, on the PC, its own home
  (`~/segstudy/metatrain-amp/`). `src/quantlo/`, `metatrain/`, the study's environment, the four arms, the report
  and the article are not changed. The article does not mention this test.
- **Same pinned ELO code as Quant-ELO-Celo2:** the run uses f6744c9, without the PES fix of 5af631c (D50), so
  that the two quantum layers are meta-trained by the same code.
- **Alternatives:** a new mode inside `src/quantlo/` (edits the files that produced the fourth arm); the study's
  own JAX simulator with PennyLane only in tests, as for Quant-ELO-Celo2 (rejected by the author).
- **Limits, to be stated with the result:** 4 trainable values in the circuit against 72 in the layer it
  replaces (the network has 279 values, not 347), so the comparison is not matched in parameters; with the
  loading fixed, the outputs are a fixed quadratic function of the normalised input turned by four angles; one
  meta-training run, evaluated on the tasks it was trained on; simulation only (loading 16 amplitudes on
  hardware needs a state-preparation circuit of its own).
- **Evidence:** `docs/superpowers/specs/2026-12-01-quant-amp-pennylane-design.md`,
  `docs/superpowers/plans/2026-12-01-quant-amp-pennylane.md`, `experiments/quant_amp/` (README, tests, records).
- **Article:** none.

## D54 · A fifth arm, Quant-Amp-ELO-Celo2: the amplitude-loading layer, executed by PennyLane

- **Date / decided by:** 2026-12-02 · Leonardo Novak, after seeing the result of the test of D51 ("Rodar
  segmentação"); the design was written by Claude and approved by him the same day
- **Status:** accepted; recorded before the arm has any segmentation run, and before its code exists in the
  study
- **Decision:** the optimizer meta-trained in the test of D51 becomes the fifth arm of the study,
  `quant_amp_elo_celo2`. It is built as the fourth arm was (D43): ELO-Celo2's recipe, setting by setting (D40:
  gradient clipped element-wise and to a global norm of 1.0, bias-corrected accumulators, AdamW (0.9, 0.95) at
  20 times the learning rate on one-axis parameters, weight decay 0.1), around the network whose second hidden
  layer is the circuit of D51: the eight inputs and a constant loaded as the amplitudes of four qubits, a
  Hadamard per qubit, one layer of four trainable R_Y rotations, the ring of CNOTs, eight expectation values.
  The layer has 4 trainable values and the network 279 (ELO-Celo2 and Quant-ELO-Celo2: 72 and 347). **The
  circuit is executed by PennyLane 0.45.1 (`default.qubit`) at training time**, in the study's environment
  (JAX 0.12), where PennyLane becomes a run-time dependency. The arm runs the protocol unchanged: the
  learning-rate screen on fold 0 with the rule of D10, five-fold cross-validation, one evaluation on the 5,000
  test images. Its planned comparison is D55 and its weights are D56.
- **Why:** the check of D51 is on the four tasks the optimizer was meta-trained on. It shows that the
  meta-training worked (test accuracy 0.4922 before it, 0.6924 after) and says nothing about segmentation: for
  Quant-ELO-Celo2 the same check was favourable (0.7031 against 0.6947 for ELO-Celo2) and its test micro Dice
  was 0.0044 below ELO-Celo2's (D44, `docs/findings/2026-11-19-quant-elo-celo2-result.md`). The author wants the
  answer on the task of the study, and may change the article depending on it.
- **PennyLane under JAX 0.12, and the other arms:** PennyLane 0.45.1 calls `jax.core.is_concrete`, a name
  that JAX 0.9 exports and JAX 0.12 does not; without it the layer cannot be traced by `jax.jit` in the study's
  environment. `quantamp._jax_compat` gives `jax.core` that name back when it is missing, pointing at JAX's
  own function (`jax._src.core.is_concrete`, still present and unchanged in 0.12.0.1), so both environments
  run the same predicate. Evidence that the layer computes the same thing in both: its test against explicit
  16 × 16 matrices passes under `jit` in each environment, and the updates computed from the weights differ by
  at most 9.8 × 10⁻¹⁵ between them (D56). This is a change to `jax.core` for the whole process, so the fifth
  arm's module, and with it PennyLane, is imported **only when that arm is built**: a process that trains
  another arm, queues jobs or writes the report loads neither and has `jax.core` as JAX ships it (a test
  checks this in a fresh process). PennyLane 0.45.1 declares another JAX version (0.7.1) for its `capture`
  module, which the arm does not use.
- **Stop rules, fixed now:** before any run on the server, the time and the peak memory of a real training
  step are measured on the PC. The work stops and the author decides if PennyLane does not compile or run the
  update of the largest kernel under `jax.jit` on the GPU, if the peak memory of a training step does not fit
  the 12 GB, or if one run is projected above 6 hours (a Quant-ELO-Celo2 run took 216 minutes).
- **Cost:** 9 to 11 training runs (five screen runs, up to two extensions by D10, four cross-validation runs,
  since fold 0 is the selected screen run) and one test evaluation; Quant-ELO-Celo2 needed ten. The time of a
  run is not known until the measurement above.
- **The pairing by fold:** the review of the test of D51 found that importing the layer drew one number from
  NumPy's global generator (PennyLane's device seeding itself). It is fixed, with a test. The study's own
  generators are keyed by seed and fold, and the arm gets a test that a run of it starts from the same first
  training loss as a run of another arm in the same fold.
  On the server the check is made against the record: the 23 finished screen runs of the four arms, all on
  fold 0, each in its own process, logged the same training loss and the same gradient norm at step 1
  (1.5014457702636719 and 4.813657760620117, read from MLflow on 2026-12-02). **The first screen run of the
  fifth arm must log these two numbers; if it does not, the screen is stopped and the cause is found before
  any other run.**
- **Alternatives rejected:** re-implementing the circuit in JAX for the study and checking it against PennyLane
  (how Quant-ELO-Celo2 works, and faster to make run, but the author required the circuit to be executed by
  PennyLane; if PennyLane cannot run the arm the work stops, it is not replaced); running the segmentation in
  the meta-training environment (JAX 0.9), which would make the fifth arm differ from the other four in more
  than the optimizer; a second meta-training run or a classical control meta-trained beside it (not asked;
  their absence is a limit stated in D55).
- **Evidence:** D51; `experiments/quant_amp/RESULT.md` and `runs/quant_amp_elo_celo2/record.json`; D43 (the
  design this one follows); the design document of 2026-12-02 (in the author's working copy).
- **Article:** none yet. Whether and how the arm enters the article is the author's decision after its result.

## D55 · The comparison planned for Quant-Amp-ELO-Celo2, fixed before any run of the arm

- **Date / decided by:** 2026-12-02 · Leonardo Novak chose it ("Contra o ELO-Celo2") between the two candidates
  Claude put to him (against ELO-Celo2, or against Quant-ELO-Celo2)
- **Status:** accepted; recorded before the arm's code exists in the study and before any of its segmentation
  runs
- **Decision:** the arm's planned comparison is **Quant-Amp-ELO-Celo2 − ELO-Celo2** on test micro Dice, paired
  by fold: mean, standard deviation and 95% t-interval, computed as the study's primary comparison is (D12).
  The paired bootstrap of the two fold ensembles is reported as secondary. **"A gain" means that the
  fold-paired t-interval lies entirely above zero. Every other outcome is "no gain"**, including an interval
  below zero, and is reported as plainly. If the two intervals disagree, the t-interval decides. This is the
  rule of D44. Two more differences are tabulated beside it, as descriptions and not as planned comparisons:
  Quant-Amp-ELO-Celo2 − Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2 − AdamW. The primary comparison of the study
  stays Celo2 − AdamW.
- **Why:** the arm was designed after four arms had been scored on the test set, so what counts as a favourable
  result has to be written down before the arm has any result. ELO-Celo2 is the network the layer modifies, so
  the question is what the layer, with its meta-training, adds to it; and the same rule as D44 judges the two
  quantum-layer variants by one yardstick.
- **Limits known now** (to be stated with the result, whatever it is):
  - *Not matched in parameters.* The layer has 4 trainable values where ELO-Celo2's and Quant-ELO-Celo2's have
    72 (279 against 347 in the network).
  - *No classical control meta-trained here.* The reference is ELO-Celo2 with the weights its authors
    published. A difference between the two arms mixes the layer with everything that differs between this
    meta-training run and theirs: the machine, the software versions, the run-to-run variation of meta-training,
    and which checkpoint they published. It cannot say that the layer is the cause.
  - *One meta-training run.* Its run-to-run variation is not measured. Its random stream was also not that of
    Quant-ELO-Celo2's run (the import fixed in D54).
  - *The test set is reused.* It will have been scored by five arms, the fifth designed knowing the first four
    results. The study will report eight comparisons where one was planned at the start, without adjustment.
  - *One circuit.* A result of "no gain" says that this circuit did not help, not that no circuit can.
  - *The limits of the whole study:* one dataset, one model, one training budget, one seed per fold.
- **Alternatives rejected:** Quant-Amp-ELO-Celo2 − Quant-ELO-Celo2 as the planned comparison (the author's
  choice went to ELO-Celo2; this difference is reported beside it); AdamW as the reference (the question is
  what the layer adds to ELO-Celo2); the bootstrap as the deciding interval (D12); deciding what a gain is
  after seeing the scores.
- **Evidence:** D12 (the statistics), D39 (how an added arm is reported), D44 (the rule reused), D54 (the
  design); `src/segstudy/report.py` (`COMPARISONS`, once the arm is registered).
- **Article:** none yet (D54).

## D56 · The weights of Quant-Amp-ELO-Celo2: the averaged checkpoints of the one meta-training run

- **Date / decided by:** 2026-12-02 · Claude, applying the rule of D45, which Leonardo Novak approved for the
  test of D51
- **Status:** accepted; taken before any segmentation run of the arm
- **Decision:** the arm uses the averaged weights of the meta-training run `quant_amp_elo_celo2`:
  `averaged.pickle` (SHA-256 `06614a4f61960c4aa4169da24cb8d1a48a78f90a8fd0ead9a5bfa3cb722054d1`), the plain mean
  of the six checkpoints of outer steps 97,500 to 100,000 (100,000 outer steps, the ELO authors' code at
  `f6744c9` and their command, 2026-12-01 to 2026-12-02 on the study's PC). The study reads them from a file in
  its own format, converted without changing any value and pinned by its SHA-256 in `configs/coco_person.cfg`.
  The last checkpoint alone (`last.pickle`, `c760aabc…8ed5`) is kept and not used.
- **Why:** the rule fixed for Quant-ELO-Celo2 (D45) and reused for the test: the averaged file, unless its
  loss is not finite or more than 2% above the last checkpoint's. In the evaluation on the four meta-training
  tasks (2,000 steps, three seeds) the averaged file's training loss of the last 100 steps equals the last
  one's to 0.02% (0.8939 against 0.8941) and its test loss is 0.3% above (0.9291 against 0.9264).
- **Converted file:** `src/segstudy/optim/data/quant_amp_elo_celo2_theta.msgpack`, SHA-256
  `bb0d80bb435a161e594701481d814df8dcbfef619690def39d3cf796e36d55f2`, written by
  `python -m quantamp.checkpoint convert` from `averaged.pickle`; a test checks that the conversion keeps
  every value.
- **The two environments:** three consecutive updates of four tensors, computed in float64 from the pickle in
  the meta-training environment (JAX 0.9, on the PC) and from the converted file in the study's (JAX 0.12, on
  the Mac), differ by at most 9.8 × 10⁻¹⁵, against a tolerance of 10⁻⁹
  (`experiments/quant_amp/runs/quant_amp_elo_celo2/crosscheck/RESULT.txt`). As for Quant-ELO-Celo2 (D45),
  the float32 difference was not recorded: the tool runs in float64 only.
- **Alternatives rejected:** the last checkpoint (not the rule); choosing the checkpoint by its score on the
  study's data (that would tune the optimizer on the task it is supposed never to have seen); a second
  meta-training run to pick the better one (one run was asked, and picking would bias the comparison of D55).
- **Evidence:** `experiments/quant_amp/runs/quant_amp_elo_celo2/record.json` (the weights, their hashes, the
  evaluation); `experiments/quant_amp/RESULT.md`.
- **Article:** none yet (D54).

## D57 · Quant-Amp-ELO-Celo2's learning rate: 1e-5

- **Date / decided by:** 2026-12-04 · the rule of D10, applied by code (`segstudy submit cv`); recorded by Claude
  for Leonardo Novak's review
- **Status:** accepted
- **Decision:** Quant-Amp-ELO-Celo2 runs the cross-validation, and so the test evaluation, at a peak learning
  rate of 1e-5.
- **Why:** on fold 0, 1e-5 has the highest best-checkpoint validation micro Dice of the rates tried, 0.8732. It
  was the lowest rate of the grid, so D10's extension ran 3e-6 first. That run scored 0.8688, which leaves 1e-5
  inside the tried range.
- **Alternatives rejected:** by the rule, every other rate tried. None diverged.

  | Rate | Best-checkpoint validation micro Dice |
  |---|---|
  | 3e-6 | 0.8688 |
  | 3e-5 | 0.8618 |
  | 1e-4 | 0.8298 |
  | 3e-4 | 0.7787 |
  | 1e-3 | 0.6295 |

- **Evidence:**
  - Findings note: `docs/findings/2026-12-04-quant-amp-elo-celo2-lr-screen.md`.
  - MLflow experiment `coco-person`:
    - screen parent `0c7fe4f19cef44fc9695341b649bf32a`;
    - selected run `ed1e29154c3d46e5a68901833488720a`;
    - extension run `6c6edabe562b478593356ed8bab05dfd`;
    - the tags `lr_selected` and `selection_note` of the CV parent `d288875dbf214f649e06a7599a9e53b7`.
- **Article:** none yet (D54).
