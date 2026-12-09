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
- **Status:** accepted; the reason given for `mult_1d` = 1 is corrected by D48 (the decision itself stands)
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

## D47 · The article reports four optimizers: a comparison of three and a test of Quant-ELO-Celo2

- **Date / decided by:** 2026-11-19 · Leonardo Novak (the framing and the tone); Claude (how it is carried out)
- **Status:** accepted; supersedes the framing of D42 (D38 and D42 stay as the record of the earlier drafts)
- **Decision:** the article is a comparison of AdamW, Celo2 and ELO-Celo2 on a segmentation setting that the
  papers of the two learned optimizers do not cover (fine-tuning a pretrained U-Net on COCO person
  segmentation), together with a test of the new variant Quant-ELO-Celo2 (D43). Title: "AdamW, Celo2 and
  ELO-Celo2 for Fine-Tuning a U-Net on COCO Person Segmentation, With a Test of a Quantum-Layer Variant". The
  text avoids an assertive tone: results are stated as observations of this setting, with their limits beside
  them, and no claim of novelty or of generality is made. Quant-ELO-Celo2 is in every table and figure, has
  its own Methods subsection with the circuit figure and its own Results subsection, and its result is
  reported as "no gain" under the rule of D44.
- **What is kept from the earlier framing:** the order in which the comparisons were fixed is stated wherever
  a comparison is reported. Celo2 − AdamW is the only one fixed before any training ("primary"); ELO-Celo2's
  two were not planned ("added"); Quant-ELO-Celo2 − ELO-Celo2 was fixed before that arm had any run, with three
  arms already scored ("planned for the fourth optimizer"); Quant-ELO-Celo2 − AdamW is "added". The article
  says that five comparisons are reported where one was planned and that no interval is adjusted.
- **Why:** the author asked for the article to be, at its centre, a comparison of the three optimizers with a
  test of the new approach, written without assertive claims. The record of what was planned when is what
  lets a reader weigh each comparison, so it cannot be dropped with the old title.
- **Consequences for the numbers:**
  - The update costs of the cost table come from a third benchmark job (2026-11-19, MLflow run `5ac40d1a`,
    the four optimizers together): 89.993 ms for Celo2, 2.395 ms for AdamW, 91.002 ms for ELO-Celo2 and
    245.354 ms for Quant-ELO-Celo2. The job of 2026-11-16 (`d2951e82`, three optimizers) had given 83.060 ms for
    Celo2, 2.332 ms for AdamW and 91.732 ms for ELO-Celo2, and the first (D42) 76.813 ms for Celo2 and 2.005 ms
    for AdamW. The article quotes the two earlier Celo2 figures as a measure of how much one job differs from
    another.
  - The tables by training step and by person size show, for the fourth optimizer, its planned comparison
    only; its difference from AdamW is in the table of paired differences and in the text.
  - In the tables the fourth optimizer is abbreviated "Q-ELO-Celo2".
- **Alternatives rejected:** keeping the title of D42 and adding the variant as a third "added arm" (the
  author's central idea is the comparison of the three and the test of the new one); presenting the four
  optimizers as one planned four-way comparison (it was not planned so); leaving the negative result of the
  variant out (D44 commits to reporting it whatever its sign).
- **Evidence:** `paper/main.tex`; `paper/analysis/check_numbers.py` (section "the fourth arm,
  Quant-ELO-Celo2"); `reports/coco_person/`; `docs/findings/2026-11-19-quant-elo-celo2-result.md`.
- **Article:** the whole article.

## D48 · Corrections to the article after its review: wording, declared settings, no new result

- **Date / decided by:** 2026-11-21 · Leonardo Novak (asked for the corrections); Claude (how they are carried out)
- **Status:** accepted
- **Context:** the article was reviewed on 2026-11-20 and 2026-11-21 (`review/artigo-otimizadores-coco-person/
  REVIEW.md`: 19 reviewers by segment, 11 sceptical verifiers). The review found no wrong number in a table or
  in the text and no critical problem. It found 2 major and 29 minor points: statements that said more than the
  records support, and settings the article did not declare.
- **Decision:** the article is corrected in its text only. No run was made, no result file changed, and no
  number already in the article changed. The corrections:
  - **The one-axis learning-rate factor (`mult_1d`).** The article said the one-axis parameters of the Celo2 arm
    follow "the same schedule ... as in the usage example of the authors". That example leaves the factor open;
    the code it links (`amoudgl/batch-size`, branch `celo2`, `pretraining/optimizer.py`) declares
    `mult_1d: float = 20.0`, where the AdamW branch covers the embeddings of a language model, and the ELO
    authors use 20 (D40). The study's value of 1 (D13) is therefore the study's own choice and was not tuned.
    The article now says so in Methods, lists the factor among the fixed settings in Limitations (with its
    consequence: the batch-normalization parameters of the Celo2 arm trained at a tenth of the rate of the AdamW
    arm and a twentieth of that of the ELO arms), and names a Celo2 arm with the factor at 20 among the next
    steps. The author's point is kept in the text: the peak learning rate of every optimizer was screened, and
    the screen selected it with this factor in place. This corrects the "Why" of D13 ("following the Celo2
    authors' recommended use"), not its decision.
  - **Run time.** The percentages of added time (7.7%, 8.2%, 26.7%) are now stated, wherever they appear, as
    measured under deterministic GPU operations, which lengthen every step: the record of 2026-10-28 gives a
    full AdamW step of 704 ms with them and 116 ms without (`docs/findings/2026-10-27-dataset-and-source-
    facts.md`, section 7). The article also says that the time an update adds to a step of a run (63 ms for
    Celo2) is smaller than the difference between the isolated updates (88 ms), that the cause was not
    identified, and that the milliseconds per step are the figures to carry to another setting.
  - **Order of events.** "Fixed before training" becomes "before the first run reported here"; the unreported
    pilot on another dataset (D14) is mentioned; the rule for Quant-ELO-Celo2 (D44) is said to have been
    recorded while its meta-training was running, before its weights existed and before any of its segmentation
    runs; the floor of 0.166 is said to come from a check made after the segmentation runs.
  - **Statistics.** The reason for reporting no p-value is the one of `docs/protocol.md` (the interval is a
    paired t-test at 5%; a rank test with five pairs cannot reach that level). The primary interval is said to
    exclude zero by the narrowest margin of the four that do, with its values on four folds; the bootstrap limit
    is printed as +0.0000; the paired differences of the validation scores and the gradient norm are listed
    among the analyses added afterwards.
  - **Quant-ELO-Celo2.** The two sentences that attributed the result to the layer now speak of the variant as
    meta-trained once with the recipe of the ELO authors, which was not tuned for the circuit. The check on the
    meta-training tasks is given by task and for its 2,000 steps; the change of the offsets and of the scales is
    given beside that of the angles; the statement "not distinguished from AdamW" is limited to micro Dice, with
    the macro Dice difference beside it.
  - **Smaller points:** "tuned AdamW" becomes "AdamW with a screened learning rate"; "trained stably" becomes
    "without a non-finite loss"; the weight decay of the one-axis parameters of the ELO arms is twice that of
    AdamW; the network has three outputs of which one is used (18 of 347 weights without effect); three, not
    all, settings of ELO-Celo2 come from its authors, and their Celo2 baseline is their own meta-training run;
    the thresholds of the links between similar photographs, batch normalization, the initialization, the
    macro convention for precision and recall, the definition of the person-area bins of the exploratory tables
    (the earlier text gave the wrong cause for the five-image difference) and what their intervals contain are
    stated; seven references are added (`paper/README.md`, "References").
- **Why:** each correction makes the text say what the records show. None of them depends on a new measurement.
- **Not done, left as follow-ups (none changes a reported number):** a Celo2 arm with `mult_1d` = 20; a new
  measurement of the step time with and without deterministic operations for the four optimizers; a two-level
  bootstrap over folds and images from the per-image counts of the 20 models (they are MLflow artifacts); the
  breakdown by person-area bin on the five single models; the review's points that were refuted or left
  uncertain (`REVIEW.md`, section 7).
- **Alternatives rejected:** leaving the attribution of `mult_1d` = 1 to the Celo2 authors (their own example
  says 20); removing the run-time percentages (they are correct for the declared configuration, and the
  milliseconds per step are given beside them); adding the numbers of the reviewers' own scripts that no file
  of the repository supports (only numbers that `check_numbers.py` can recompute or find in a record were added).
- **Evidence:** `review/artigo-otimizadores-coco-person/` (report, candidates, verdicts);
  `docs/research/2026-10-17-celo2-facts-and-bibliography.md` (addendum of 2026-11-21);
  `paper/analysis/check_numbers.py`, section "corrections after the review (D48)" (477 checks, all passing);
  build of 2026-11-21 (14 pages, no overfull line).
- **Article:** Abstract, Introduction, Related Work, Methods (data, model, loss, optimizers, protocol, metrics,
  statistics), Results, Discussion, Limitations, Conclusion, Data and Code Availability.

## D49 · Quant-ELO-Celo2 is presented as the study's proposal, built from angle rotations, and as a starting point

- **Date / decided by:** 2026-11-22 · Leonardo Novak (the framing); Claude (the analysis and the wording)
- **Status:** accepted; refines the framing of D47 for the fourth optimizer (its result and its rule, D44, are
  unchanged)
- **Decision:** the article calls Quant-ELO-Celo2 "our proposal" (it was "a variant built for this study") and
  describes it as a circuit built from angle rotations: every input enters as the angle of an R_Y rotation
  (angle encoding), every qubit then turns by a trainable angle, and CNOT gates entangle the qubits. The result
  is still reported as "no gain" under D44, and the article presents the variant as a first point from which a
  further study of quantum layers in ELO-Celo2 can start, with three directions that the data point to.
- **What the data show (`metatrain/what_moved.py`, written into `metatrain/runs/quant_elo_celo2/record.json`,
  field `what_the_meta_training_changed`):** between outer steps 2 and 100,000 the trainable angles moved by at
  most 0.11 rad, the offsets by 0.23 and the scales by 0.21. Putting the angles back to their initial values
  changes the outputs of the layer by 0.04 on average; putting back the scales and offsets changes them by 0.30,
  as much as the whole meta-training (0.30). Within a block the trainable rotation of a qubit is the next gate
  after its encoded rotation, so R_Y(theta) R_Y(a) = R_Y(a + theta): the trainable angle only shifts the encoded
  angle, as the offset does inside the tanh. The meta-training therefore changed the encoding of the inputs as
  angles, not the free angles.
- **Directions stated in the article:** trainable rotations that do not merely add to the encoded angles (after
  the entangling gates, or about another axis); a classical network meta-trained in the same run; a comparison
  on the meta-training tasks over horizons as long as the segmentation runs (the gap to ELO-Celo2 is on all five
  folds only from step 8,750 on).
- **Why:** the author designed the arm (D43) and wants it read as the study's proposal and as the start of a
  line of work. The analysis gives that framing something concrete to rest on without claiming a gain.
- **Alternatives rejected:** calling the variant an improvement or a novelty (the result is no gain, and the
  related-work search was limited, as the article says); leaving out the analysis of what moved (it is what
  makes the "starting point" concrete).
- **Related work:** the paragraph on quantum circuits in learned optimizers was rewritten the same day: each
  cited study is described as its abstract describes it, Quantum-Train (Liu et al., arXiv:2405.11304) is added as
  the closest use of a circuit in training a classical network, and the paragraph opens by saying that Celo2 and
  ELO-Celo2 are classical and that the quantum studies are other authors' work. At the author's request the
  sentence saying that no published study places a circuit inside a per-parameter learned update rule for a
  classical network was removed: the article makes no statement about novelty.
- **Evidence:** `metatrain/what_moved.py`; `record.json`; `src/quantlo/layer.py` (`gate_sequence`);
  `paper/analysis/check_numbers.py` (483 checks, all passing).
- **Article:** Abstract, Introduction (contributions), Methods (Quant-ELO-Celo2), Discussion (a new paragraph,
  "Where a further study of the quantum layer could start"), Conclusion.


## D50 · Every reference checked against its original source (2026-11-23)

- **Decision:** each of the 51 references was checked against its original source (arXiv page or PDF, the
  publisher or proceedings page, Crossref, or the GitHub repository at the cited commit), both for its
  bibliographic data and for every sentence of the article that cites it. All 51 exist. Four entries cited a
  preprint of work that has since been published and were corrected: PyLO (MLSys 2026), Quantum-Train (Quantum
  Mach. Intell. 7(2):80, 2025), Rezk et al. (PMLR 239:65-83, NeurIPS 2023 ICBINB workshop) and Metz et al.,
  practical tradeoffs (PMLR 199:142-164, CoLLAs 2022). Two sentences were corrected: Adam divides a running mean
  of the gradient by the square root of the second moment (not "scales each gradient entry"), and the AdamW
  equation is now said to be Optax's form, in which the decay is multiplied by the full learning rate, so the
  study's lambda = 0.1 is eta * lambda in the notation of Loshchilov and Hutter. Quantum-Train, also simulated
  only, joins the list of simulated circuits in the related work.
- **Why:** the author asked that every reference be checked to exist and to say what the article says it says.
- **Left as is:** the PyLO claim (tensor names) rests on its repository, now given in the entry's note; the
  study's perceptual hash is a simplified DCT hash, not exactly Zauner's pHash, but the article does not claim
  they are identical; optional DOIs were not added (IEEEtran does not print them).
- **Found after the check (ELO commit 5af631c):** the ELO repository received commit 5af631c on 2026-11-15,
  "Restore PES accumulator on buffer warm-restart", in `src/truncated_pes_custom_elo.py`. When an inner task
  ends it is restarted either from scratch or, with probability 1 - `thred`, from a state saved in its buffer
  (`src/lopt_truncated_step_elo.py`, `reset_fn`). At the pinned f6744c9 (D40) the estimator `TruncatedPES_ELO`,
  the one the run used, restarts the PES perturbation accumulator from the new perturbation alone in both cases,
  although the code that returns `reset_slot` says the estimator should restore the accumulator of that slot;
  5af631c adds that restoration. In our meta-training (`thred=0.5`, `buffer_size=1`, the authors' README command)
  warm restarts happened throughout: 41% of the 400,000 logged inner steps lie beyond the 2,000-step horizon,
  which only a warm restart can reach (maximum 19,473; `quant_elo_celo2_metrics.jsonl.gz`). For those trajectories
  the estimate ignored the perturbations under which the restored state was reached, so it was not the unbiased
  PES estimate there. Public history: the restoration was in the first public release (2026-06-11, 2cacb03 of
  2026-06-18), was removed on 2026-06-20 (1b530fe, "slim ... to the shared/used path"), was absent from the
  2026-10-10 sync from the authors' development repository (b8215c1, f6744c9) and came back on 2026-11-15. The
  ELO-Celo2 weights on Hugging Face were last updated on 2026-10-10 (soup of run cob2ceuv); which code trained
  that run is not public. If it lacked the restoration too, both networks share the estimator; if not, the
  Quant-ELO-Celo2 versus ELO-Celo2 comparison also contains this difference.
- **What was done about it (author's decision, 2026-11-23):** the run is kept, since it used the same code base
  as the ELO authors' article. A note in Limitations (Quantum-layer variant) names both commits and says that
  whether the fix has any impact on the meta-trained network remains to be tested; a meta-training after the fix
  is the planned test. No new run now.
- **Evidence:** `review/artigo-otimizadores-coco-person/REFERENCIAS.md` and `referencias/result_*.json`;
  `paper/analysis/check_numbers.py` (483 checks, all passing).
- **Article:** Related Work, Methods (AdamW), Limitations (Quantum-layer variant), References.

## D51 · An exploratory test, kept apart from the study: amplitude loading run by PennyLane (2026-12-01)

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

## D52 · A six-page version of the article, beside the full one (2026-12-01)

- **Decision:** the article to submit has at most six pages in the IEEE conference format (the author's
  instruction of 2026-12-01: "para o paper deve no maximo conter 6 paginas padrao ieee"), and Quant-ELO-Celo2
  stays in it ("tem q envolver o quant-elocelo2"). The six-page version is a new folder, `paper_6p/`; the full
  article (`paper/`, 15 pages, and its copy `paper_revised/`) is not touched and remains the complete record
  of the study. Scope, title and numbers are the same: the comparison of AdamW, Celo2 and ELO-Celo2 and the test
  of Quant-ELO-Celo2, with the order in which the comparisons were fixed stated in the abstract, the
  introduction, the protocol and the table.
- **What the six pages keep:** the four test results with their paired differences and intervals, in one table
  (one row per optimizer; the difference from AdamW and the difference from the optimizer it was derived from);
  the full description of the quantum layer with its figure, its meta-training and the check on the
  meta-training tasks; the Celo2 update equations and the settings in which the arms differ (including the
  learning-rate factor of the one-axis parameters, D48); the learning-rate screen and the validation curves as
  one single-column figure; update and run times; the discussion of the quantum layer (which trainable values
  the meta-training changed, the three directions for further study); the limitations on scope, tuning, added
  comparisons, the single meta-training run, the ELO commits f6744c9 / 5af631c (D50) and the dependence between
  folds.
- **What was left out (it stays in the full article):** the tables of the data split, of the screen, per fold,
  of all eight metrics, by training step, of cost and by person size (nine tables become one); the training-loss
  panel; the exploratory analysis by person size; the bootstrap intervals of the fold ensembles; the validation
  scores per optimizer; the equations of the loss, of the schedule, of AdamW and of the metrics; the details of
  preprocessing, of the linking of similar photographs and of the model; most of the related work; 27 of the 51
  references (24 remain).
- **Why:** the page limit. The cuts remove detail and secondary analyses, not results: every comparison the
  full article reports is still reported, with its label (fixed in advance, planned for the fourth optimizer, or
  added).
- **Alternatives considered:** (a) leave Quant-ELO-Celo2 as one paragraph, which gives the three-optimizer
  comparison more room: rejected, it is the study's proposal and the author asked for it to stay; (b) two
  six-page papers, one per part: not asked for.
- **How the numbers stay checked:** `paper_6p/analysis/check_numbers.py` runs every check of the full article on
  the short text and adds one rule: every number typed in the short text must stand inside a sentence fragment
  that was rebuilt from the result files (`paper_6p/analysis/coverage.py`, unit-tested in
  `tests/unit/test_short_paper_coverage.py`). Shortened sentences are listed as parts of the full article's
  fragments, so their numbers are recomputed too. The table, the two figures and `refs.bib` are written by
  `paper_6p/analysis/build.py` from the same result files and from `paper/refs.bib` (entries copied unchanged,
  as checked in D50). The check also reads the build log and fails above six pages.
- **Evidence:** on 2026-12-01: 6 pages (Tectonic 0.17), 323 checks passed and 0 failed, no line wider than its
  column; a mutation test changed each of the 208 numbers of the text in turn and the check reported all 208.
  About a tenth of the last column is free (76 of 668 points), for the author's affiliation, acknowledgment
  and code address. The references take 1.1 columns, from the foot of the first column of page 6.
- **Open:** whether the venue's limit counts the references and which venue it is. The text is built for
  the stricter reading (they count). On 2026-12-01 the author said they may not count; if that is confirmed,
  about 1.2 columns (0.6 page) of text can come back and the page check must stop at the references. The six
  placeholders of the full article are still to be filled in. The exploratory test of D51 is not in either
  version.
- **Article:** the whole of `paper_6p/main.tex`.

## D53 · No general statement without a source or a result of the study (2026-12-01)

- **Decision:** a sentence of the article states something as a fact only if (a) a cited source says it, and
  then the sentence says who reports it, or (b) a result file of the study shows it, or (c) it follows from an
  equation of the text. Statements about the field as a whole ("almost every", "the usual choice", "the common
  schedule", "the closest precedent") are removed or reduced to what the study itself does. Readings of a
  single meta-training run are worded as readings of one run ("indicates", "in this run", "suggest").
- **Why:** the author read the first sentences of the Introduction ("Almost every deep network is trained with
  an update rule that a person designed. Adam and AdamW are the usual choice for fine-tuning pretrained vision
  models") as too affirmative, with no proof behind them, and asked for the article to be revised for
  statements of that kind.
- **What changed (both versions unless noted):**
  - Introduction: the two opening generalizations became "Adam and AdamW are update rules designed by hand,
    and AdamW is the baseline of this study"; the two obstacles of learned optimizers are now attributed
    ("named in this literature", citing the Celo2 paper, whose abstract names both); "addresses both obstacles"
    became "whose authors set out to address both"; the 4.5 GPU-hours are reported as the authors' figure;
    "from the same group" became "the two papers have one author in common" (E. Belilovsky, the only fact the
    author lists support); "Results in optimizer research depend on the tuning protocol" became "Rankings of
    optimizers can change with the tuning protocol"; in the full article "a learned optimizer is useful only
    if it works on tasks far from those it was meta-trained on" was removed.
  - Abstract: "share one update network" became "share the architecture of their update network" (the two have
    different weights).
  - Related Work: "the closest precedent" became "the closest precedent ... that we know of"; "a large
    benchmark" lost its adjective (short version); in the full article two "showed that" became "reported
    that" / "the authors report", and "the common learning-rate schedule" became the schedule "of this study
    and of the evaluations of the Celo2 authors".
  - Methods: the step size of Celo2 is set by the learning rate "apart from the weight decay"; photographs
    "from one shoot" became "likely to come from one shoot" (the links are proxies).
  - Results: "training never diverged" removed (short) or replaced by "no run ended in a non-finite loss"
    (full); "the layer swap, together with the new meta-training, lowered the score" became "the variant, which
    differs in the layer and in its meta-training run, scored lower"; "this overhead is diluted by the forward
    and backward passes" became "the update is one part of each step"; "the milliseconds added per step are
    the figures to carry to another setting" was removed, and the short version now gives the measurement
    behind "which lengthen every step" (704 ms against 116 ms for a full AdamW step).
  - Discussion and Conclusion: "shows which of its parts were used", "What changed the layer was",
    "largely duplicate", "Three directions follow from the data" and "the next steps that the data point to"
    were reworded as readings of one run.
- **Checked and kept:** "the two papers contain no fine-tuning of a pretrained model and no dense-prediction
  task" (their evaluation lists, `docs/research/2026-10-17-celo2-facts-and-bibliography.md` and
  `docs/research/2026-11-14-celo-family-characteristics.md`); "ELO-Celo2 ... its authors report to improve on
  Celo2 and on AdamW" on both networks (76.11 against 75.76 and 75.81 with the ResNet-50, 76.42 against 75.86
  and 74.03 with the ViT-B/16, the table copied from the ELO paper); the statements of Choi et al., Rezk et
  al., Bowles et al. and Nadeau and Bengio, which are attributed and were checked in D50.
- **Evidence:** the arXiv abstracts of the two papers, read again on 2026-12-01 (arXiv:2602.19142,
  arXiv:2607.06772). After the changes: short version 6 pages, 324 checks passed, 0 failed (about 40 points
  of the last column free); full article 15 pages, 483 checks passed, 0 failed; `paper_revised/` identical to
  `paper/`.
- **Limit:** the full article was revised in the sentences it shares with the short version and swept by
  keyword for the rest; it did not get a second sentence-by-sentence reading.
- **Article:** Abstract, Introduction, Related Work, Methods, Results, Discussion, Conclusion.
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

## D58 · Quant-Amp-ELO-Celo2's result, and the six-page article with both quantum layers (2026-12-05)

- **Date / decided by:** 2026-12-04 and 2026-12-05 · Leonardo Novak (the restart of fold 1, "Recomeçar do passo
  0"; the article, "adicione ao artigo os 2 casos que fizemos ... max de 6 paginas"; the page rule, "References
  don't count"); recorded by Claude
- **Status:** accepted
- **The result (D55's rule, applied as written):** Quant-Amp-ELO-Celo2 − ELO-Celo2 in test micro Dice, paired by
  fold: −0.0040, s_d = 0.0019, 95% t-interval [−0.0064, −0.0017], behind on all five folds. The interval lies
  below zero: **no gain**. Beside it, not planned: −Quant-ELO-Celo2 +0.0003 [−0.0008, +0.0014] (three folds
  above, two below); −AdamW +0.0023 [−0.0006, +0.0052]. Test micro Dice 0.8671 ± 0.0024 (five models). With a
  Bonferroni adjustment for the eight comparisons now reported, only the two intervals of ELO-Celo2 exclude
  zero.
- **Fold 1 run again from step 0:** the author stopped the training server on 2026-12-04 at 11:41 UTC to update
  the GPU driver (621.24 → 621.47). The worker resumed fold 1 (`ea52fa2a`) from its checkpoint at step 1,635, as
  the study allows; the author chose to run the fold again from step 0 instead, so that one run has one driver.
  `ea52fa2a` was cancelled (KILLED, tags `superseded_by` and `cancel_reason`), and `segstudy submit cv` queued
  `c24f6663`, which ran from step 0 at the same commit. The data of the article skip a run tagged
  `superseded_by` (`paper/analysis/fetch_mlflow.py`).
- **The driver changed nothing that was measured:** the four earlier optimizers ran on driver 617.14, the fifth's
  screen and its first fold 1 on 621.24, its other runs on 621.47. In every fold, its step-1 training loss and
  gradient norm equal those of the other four arms bit for bit (fold 0 on 621.24, folds 1 to 4 on 621.47), and
  the new fold 1 equals the cancelled one in loss and gradient norm at all 1,760 steps both logged and in the
  validation of step 1,250.
- **The six-page article (`paper_6p/`) reports both quantum layers:** a subsection for Quant-Amp-ELO-Celo2 (its
  circuit as an equation, its meta-training and the check on the meta-training tasks), a fifth row in Table I
  (mark c: fixed before its first run), the screen, the test result with D55's comparison and the two beside it,
  its run time (its update was not part of the benchmark of the other four), the discussion and the limits
  (parameters not matched, a single meta-training run, the later driver). The title becomes "... With Tests of
  Two Quantum-Layer Variants". The full article (`paper/`) is not changed and does not report the fifth
  optimizer; its scripts read only their four arms (`check_numbers.training_runs`), and its 483 checks pass.
- **The page rule:** the six pages count the text, not the references (the author, 2026-12-05; D52 had kept the
  stricter reading until this was known). `paper_6p/analysis/check_numbers.py` reads the page of the label
  `text:end`, set after the last paragraph. Today the text ends on page 6 and the references on page 7.
- **Checks:** every new number of the short text is rebuilt from `reports/coco_person/`,
  `paper/analysis/data/training_runs.csv`, `experiments/quant_amp/runs/quant_amp_elo_celo2/record.json` and
  `metatrain/runs/quant_elo_celo2/record.json` (`check_fifth_arm`); 369 checks pass. Four numbers were changed
  one at a time and each change was reported.
- **Alternatives rejected:** keeping the resumed fold 1 (the study's own path; the author preferred one driver per
  run); updating the full article as well (not asked; it remains the record of the first four); cutting about
  one column of text to fit the references in six pages (not needed under the venue's rule).
- **Evidence:** MLflow experiment `coco-person`, CV parent `d288875dbf214f649e06a7599a9e53b7`, test run
  `5753506e4b3c4a949a7f9bae4bcdd2d5`; `reports/coco_person/added_arms.csv`; `paper_6p/README.md`.
- **Article:** six-page version: Title, Abstract, Introduction, Methods (new subsection, order of the
  comparisons), Table I, Results, Discussion, Limitations, Conclusion.

## D59 · Corrections to the six-page article after its deep review (2026-12-05)

- **Date / decided by:** 2026-12-05 · the author asked for the deep review after D58 ("depois invoque a revisao
  profunda"); the corrections were made by Claude and are for Leonardo Novak's review
- **Status:** accepted, pending the author's reading
- **Review:** `review/artigo-6p-quant-amp/REVIEW.md` (8 reviewers, 4 sceptical verifiers). No number was wrong; no
  Critical problem. Two Major problems were confirmed, and about twenty Minor ones.
- **Corrected (Major):**
  - the abstract attributed the result to the layer ("Neither quantum layer gave a gain over the network it
    modifies"); it now says that neither variant, each meta-trained once by us from a random initialization, gave
    a gain over the published ELO-Celo2 (the limit fixed in D44 and D55);
  - the discussion said that the network "ended close to its random initial values" and gave the additive layout
    as the cause of the small change of the angles. Only the angles stayed close; the offsets moved the rotation
    at h = 0 by up to 0.69 rad (`metatrain/runs/quant_elo_celo2/record.json`); and the four angles of
    Quant-Amp-ELO-Celo2, which add to no encoded angle, also moved little (0.165 rad). The layout is now a
    hypothesis, and the conclusion makes the next steps conditional on it.
- **Corrected (Minor):** Quant-Amp-ELO-Celo2 no longer "took a step in the first direction" (it was designed for
  another idea and changes several things at once); the common gap of the two variants is tied to what they
  share, without claiming a cause, and their +0.0003 is labelled not planned, with no equivalence margin; "near
  chance" replaced by the number and the divergence on CIFAR-10; the count of planned comparisons (one at the
  start, one before each variant); the fold-0 run of the cross-validation is the screen run, validated (not
  trained) on fold 0; the scope of the interval (training folds and seeds, not test sets); the later GPU driver
  where the cost appears, and the fold-1 repeat (1,760 identical steps); "within the variation between folds"
  replaced by the intervals; "three learned optimizers" → four, with the citation of the authors' claim; the
  counts and s_d of the fifth arm against AdamW and Quant-ELO-Celo2; the justification of the quadratic form;
  "72 weights" → 72 values (64 weights, 8 biases), and f_φ's three outputs; the simulator's tolerance (10⁻⁵ in the
  tests); the commits that fixed each variant's design before its runs (0c467bc, 271f2c4); Fig. 1's caption
  (each round has its own values); the structure of the amplitude circuit (the Hadamard gates only shift the
  angles; the CNOT ring only selects the parities read; three outputs depend on one angle each).
- **Cut to stay within six pages of text:** the per-fold sensitivity sentence of the primary result, the lowest
  ELO-Celo2 fold, the early lead of Celo2 over AdamW in validation, the size of the applied update, the
  "twice the deficit" remark; the introduction and the conclusion were shortened. All remain in the full article.
- **Not done (suggestions left to the author):** the convergence of Quant-Amp-ELO-Celo2 in the text; the
  Nadeau–Bengio-corrected intervals; the meta-training horizon (inner trajectories up to about 19,000 steps); the
  schedule from 0 to 0, padding, the element-wise clip and the decay's coupling to the learning rate.
- **Checks:** `paper_6p/analysis/check_numbers.py` 369 passed, 0 failed (new `check_revised_sentences`); the text
  ends on page 6, the references on page 7.
- **Article:** six-page version: Abstract, Introduction, Methods, Table I note, Fig. 1 caption, Results,
  Discussion, Limitations, Conclusion, Data and Code Availability.

## D60 · Fig. 1 shows both quantum layers; figure text at 8 pt; the data-cleaning steps in the six-page article (2026-12-05)

- **Date / decided by:** 2026-12-05 · the author: Quant-Amp-ELO-Celo2 had no figure ("onde esta a imagem do
  segundo quant-amp?"); the two circuits go side by side at a smaller size ("e se diminuirmos as 2 imagens para
  caber? uma ao lado da outra?"); the figures must follow IEEE's rules ("veja se nao foge do padrao ieee"); the
  article must say how the data were prepared (the ~20,000-image sample, the removal of images close to the test
  set). Done by Claude, for the author's review.
- **Status:** accepted, pending the author's reading
- **Fig. 1:** (a) one round of Quant-ELO-Celo2, (b) Quant-Amp-ELO-Celo2, side by side across the two columns.
  Neither panel is placed by hand: (a) walks `quantlo.layer.gate_sequence()` (as `tools/draw_quant_circuit.py`
  does); (b) walks the operations and measurements of the tape PennyLane builds from `quantamp.layer.circuit`,
  and the build stops if that tape is not the state loading, the Hadamard gates, the R_Y rotations, the CNOT ring
  and the eight read-outs. A box shows the angle of its R_Y rotation (the caption says so) in place of the full
  `R_Y(a_j)`, so the text fits at print size. The figure is now drawn at its print size and included at 100 %
  of the text width (it was drawn at 7 pt and shrunk to 85 %, about 6 pt in print); it is also shorter than
  before (1.56 in against about 2.0 in).
- **IEEE's figure rules:** the IEEE Author Center asks for figure text of about 9 to 10 pt
  (journals.ieeeauthorcenter.ieee.org, "File Formatting"); older Transactions guides use 8 pt. Both figures now
  use 8 pt for every text, the size of IEEEtran's captions (Fig. 2's text was 6.8 to 7.5 pt). 9 to 10 pt would
  not fit Fig. 2's two panels in one column or Fig. 1's two circuits in the page width without dropping content.
  Fonts are embedded as TrueType (Type 0 in the PDF), no Type 3, as IEEE requires.
- **Data:** Section III-A of the six-page article now gives the three linking criteria of near duplicates and
  same-shoot photographs (perceptual hash, Hamming distance ≤ 8; ResNet18 feature cosine ≥ 0.95; Flickr
  identifiers ≤ 2,000,000 apart with cosine ≥ 0.85), the removal of the 141 pool images linked to a test image,
  and the stratified group k-fold of scikit-learn; it already gave the 20,000-image stratified sample and the
  19,859 images left. The wording is the full article's, so the numbers are checked against it.
- **Fig. 2 (b):** the author found its lines hard to read ("fig 2 nao esta muito legivel as linhas"). The five
  mean curves lay within about 0.008 Dice of one another on an axis of 0.1, with five overlapping bands. Panel (b)
  now shows, at each validation, each optimizer's validation micro Dice minus ELO-Celo2's in the same fold, mean
  over the five folds (the pairing of the study's comparisons), without bands; ELO-Celo2 is the line at zero. The
  absolute values are in the text and in Table I; the full article keeps the absolute curves.
- **Memory in Table I:** the author asked where the memory of each optimizer is ("where is the memory usage of
  each?") and then to add it to Table I ("or add it to table 1"). Table I now has the optimizer state and the peak
  device memory of one update, in MiB, rounded to whole MiB, from the cost benchmark of the full article
  (`paper/analysis/out/cost.csv`). Quant-Amp-ELO-Celo2 was not part of that benchmark and shows "--"; the
  note says so. Its state (219.6 MB) and a whole-step peak were measured only before its runs, without the
  study's deterministic settings (`docs/findings/2026-12-02-quant-amp-elo-celo2-cost.md`), so they are not
  put beside the others. The cost paragraph says that the learned optimizers' state is twice AdamW's.
- **Macro Dice column removed from Table I:** with the memory columns the table was 58 pt wider than the page.
  The macro Dice is a secondary metric (D12); every selection, comparison and interval uses the micro Dice. Its
  definition (Methods) and the one result sentence (0.0101 for Celo2 against AdamW) stay; the full article keeps
  the macro values of every optimizer.
- **Cut to stay within six pages of text:** "The paper thus reports eight comparisons where one was planned at
  the start, and none of the intervals is adjusted for that number." The Limitations say the same; the checker's
  copy of that sentence was removed and the Limitations sentence is still checked. Also cut: the sentence on what the two variants share as where an explanation
  could be sought; "Quant-Amp-ELO-Celo2 does not test it either…"; the conclusion's sentence on the open
  question of the angles (the discussion keeps it). All remain in the full article.
- **Macro Dice, Acknowledgment, repository link** (the author: "remova o acknowledgement", "remova o
  macro-dice", "adicione o link do github ... em data and code availability"): the six-page article no longer
  defines or reports the macro Dice (its definition in Methods and the sentence "The gap is larger in the
  per-image form: 0.0101 in macro Dice" were removed; the full article keeps both). The Acknowledgment section
  and its placeholder were removed. Data and Code Availability gives https://github.com/lnovak1/data-segmentation
  in place of the placeholder. On 2026-12-05 that repository is private; the commits the section cites
  (0c467bc, 271f2c4) and the tag protocol-v1 are on it, but this branch's work (from 750107e on) is not pushed.
  The repository tracks the meta-trained weights of both quantum variants (`src/segstudy/optim/data/*.msgpack`),
  so making it public publishes them. The author confirmed that the repository opens when the research is
  finished and that the weights of both quantum circuits will be public; the section now names "the
  meta-trained weights of the two quantum-layer networks" among what the repository holds. The full
  meta-training archives (checkpoints, metrics) are not in the repository; where they go is not decided.
- **Checks:** `paper_6p/analysis/check_numbers.py` 369 passed, 0 failed; the text ends on page 6.
- **Article:** six-page version: Methods (data), Fig. 1 and its caption, Fig. 2, Section III-D, Table I,
  Results (cost), Discussion, Conclusion.

## D61 · The meta-training archives of the two quantum-layer networks go to Hugging Face (2026-12-05)

- **Date / decided by:** 2026-12-05 · the author ("we will do the same as authors does push to hugging face")
- **Status:** accepted; not done yet
- **Decision:** the meta-trained weights of Quant-ELO-Celo2 and Quant-Amp-ELO-Celo2 stay in the repository
  (`src/segstudy/optim/data/*.msgpack`, a few kB each, the files the study ran). The full meta-training archives
  (kept checkpoints, trainer state, the metrics log, the evaluation runs; about 100 MB compressed per network) are
  published on Hugging Face, as the ELO authors publish ELO-Celo2's weights (`DiamondXL/elo-celo2`), with a model
  card and their SHA-256, when the repository is opened.
- **Why:** the archives are too large for git and are not needed to run the study; Hugging Face is where the
  weights this study builds on already live.
- **Done on 2026-12-05:** the kept checkpoints of Quant-Amp-ELO-Celo2 were on the PC only
  (`~/segstudy/metatrain-amp/scratch/checkpoints/cixir6po_…/kept`, 201 files). They were archived there, as those
  of Quant-ELO-Celo2 had been, into `quant_amp_elo_celo2_metatraining_2026-12-02.tar.gz` (SHA-256 `7731b451…8e1f`,
  recorded in the run's `record.json`), now on the PC and on the Mac. `tools/stage_hf_release.py` builds one
  upload folder per network in `release/huggingface/` (git-ignored): the weight file the study ran
  (`theta.msgpack`, its pinned hash checked), the archives (each checked against the hash recorded when it was
  made), the model card from `docs/huggingface/<name>.md` and a `SHA256SUMS`. Nothing was uploaded.
- **Account and licence (the author, 2026-12-05):** the account is `lnovak1` (repositories
  `lnovak1/quant-elo-celo2` and `lnovak1/quant-amp-elo-celo2`). The licence: "license just have to mention myself
  on using it but permisive", that is CC BY 4.0 (`cc-by-4.0`): use, sharing and adaptation for any purpose,
  with credit to the author. MIT and Apache-2.0 only require keeping the notice in copies. Each card states the
  licence in words and gives a citation to use; the published ELO-Celo2 weights inside the Quant-ELO-Celo2
  archive keep their Apache-2.0 licence. The models are uploaded as private and made public with the repository.
- **Uploaded (2026-12-05), private:** the author uploaded both folders with their own login.
  `lnovak1/quant-elo-celo2` (commit `aacd7c9`) and `lnovak1/quant-amp-elo-celo2` (commit `0c3fc43`) each hold
  every file of the staged folder, with the same SHA-256 (checked through the Hub's API against the local
  `SHA256SUMS`), and carry `cc-by-4.0`. They become public with the GitHub repository. The README and the
  six-page article's Data and Code Availability link them. The uploads through Hugging Face's Xet storage ran at
  20 to 35 kB/s from this network (the connection itself uploads at 12 to 14 MB/s);
  `HF_HUB_DISABLE_XET=1` was suggested as the way around it.
- **Licence of the code repository (the author, 2026-12-06: "use cc by too"):** CC BY 4.0, as the models
  (`LICENSE`, `license = "CC-BY-4.0"` in `pyproject.toml`, a paragraph in the README). Creative Commons itself
  advises against its licences for software (they say nothing about source code or patents); the author chose it
  for one licence across code, weights and results that asks for credit. The parts taken from other projects
  keep their licences and are listed with their texts in `THIRD_PARTY_NOTICES.md`: the forward pass of
  `celo2_optax` in `src/quantlo/transformation.py` and `src/quantamp/transformation.py` (MIT, Abhinav Moudgil;
  each file now opens with a comment saying so, its code unchanged) and `teaching/celo2_standalone.py` (MIT, its
  own header); the ELO code (Apache-2.0), subclassed but not copied; the U-Net of segmentation_models.pytorch
  (MIT), reimplemented in Flax.
- **Open:** making both Hugging Face repositories public with the GitHub repository.
- **Article:** Data and Code Availability (the link is added when the Hugging Face repository exists).

## D62 · The six-page article in the IEEE conference template, with its co-authors, and its last deep review (2026-12-06)

- **Date / decided by:** 2026-12-06 · the author ("invoque a skill uma ultima vez de revisao profunda no artigo
  apos a adicao do novo conjunto quantico"; "para o paper siga o padrao dos templates da IEEE"; the co-authors,
  Karla Tereza Figueiredo Leite second and Leonardo Alfredo Forero Mendoza third). The corrections were made by
  Claude and are for the authors' review.
- **Status:** accepted, pending the authors' reading
- **Co-authors:** the author block follows the IEEE conference template (`\IEEEauthorblockN` / `\IEEEauthorblockA`,
  separated by `\and`, in citation order). The affiliation of both co-authors, Universidade do Estado do Rio de
  Janeiro, is the one their public Lattes summaries give (read on 2026-12-06); the departments are left out, as
  the template asks for succinct affiliations. The first author's affiliation is PUC-Rio (the author,
  2026-12-06), written in full as Pontifícia Universidade Católica do Rio de Janeiro. The line with the e-mail or ORCID of
  each author was removed for now at the author's request (2026-12-08: "tire a parte do [e-mail address or
  ORCID] por enquanto"); the template has it, so it is to be filled in before submission. `pdfauthor` lists the three names, and the check compares it with the block.
- **IEEE conference template** (rules read from the official template's source, saved in
  `review/artigo-6p-final/IEEE_TEMPLATE_RULES.md`): the abstract has no math and no symbol (the intervals are in
  the text and in Table I; "95 percent"), and 250 words; the keywords are in alphabetical order; "Fig. 1(a)";
  "nonfinite"; ReLU, CNOT and ViT-B/16 are spelled out at first use; the last panel of Fig. 2 has its axis
  labelled in words. Already in place: the class with no change to margins or fonts, floats at the top with
  captions below figures and titles above tables, equations cited as "(5)", 8 pt Times figure text, embedded
  fonts with no Type 3, numbered references in order of citation.
- **Review:** `review/artigo-6p-final/REVIEW.md` (re-review: 8 reviewers, 3 sceptical verifiers). Of the 25
  problems of the review of 2026-12-05, 24 were resolved and 1 in part. No number was wrong. No Critical problem;
  one Major one that only the authors can fix (the placeholders of the author block). Corrected in the text:
  - the isolated update times do not add to a step of a run (63 against 88 ms for Celo2): the caveat of the full
    article is back, and Table I calls its memory figure the peak of the benchmark process;
  - Data and Code Availability said that the tag `protocol-v1` pins the ELO weights and code. It pins the split,
    the encoder and the Celo2 weights and code; the ELO-Celo2 weights were pinned when that optimizer was added,
    in commit 5508180 (2026-11-14), which the section now says;
  - the planned secondary analysis (D12, D44, D55), the paired bootstrap of the fold ensembles, was not in the
    six pages. It is back, in one paragraph: for Celo2 − AdamW its interval reaches zero, and for both variants
    against AdamW it lies above zero while the fold interval includes zero; the fold interval decides;
  - the discussion no longer says that the angles "stayed close to their random initial values" as if that were
    special to them: an offset moves its rotation by up to π times its own change and a round has twice as many
    scales and offsets as angles, which may account for the difference without the layout;
  - the Hadamard gates of Quant-Amp-ELO-Celo2 are equivalent to replacing each angle θ by −θ − π/2 (checked
    against the QNode to 1e-15), so they do not change what the layer can represent; the text says so;
  - that two very different circuits ended within 0.0003 of each other is compatible with a shared cause, which
    the text now says; "the longer horizon" was removed as an explanation (in meta-training, warm restarts
    carried inner runs past the 12,500 steps of the segmentation runs, D50);
  - the convergence sentence (Quant-ELO-Celo2 was not close to ELO-Celo2 at the first validation; the fifth
    optimizer is now described); the statement that the ELO authors claim generalization "far beyond" their
    tasks; "the same ordering"; "at a similar cost"; the reason for linking by Flickr identifiers; the parity of
    the Flax model with its reference (1e-4); the search behind "the only convolutional network"; the source of
    the checkpoint averaging; the residual near-duplicates and the unchecked ImageNet overlap (D38) in the
    limitations.
- **Cut to stay within six pages of text:** the conclusion no longer repeats every interval; the sentence on one
  author in common; the closing sentences of the introduction and of the quantum related work; the joint-effect
  sentence of III-B (the discussion says it); the fold-1 repeat of 1,760 steps (D58 keeps it); the description
  of the later ELO commit was shortened; the ensemble sentence of Quant-ELO-Celo2 alone (replaced by the
  bootstrap paragraph); Fig. 2 is 1.8 in high; with the first author's affiliation on two lines, the sentence
  "Two circuits were tried..." of the limitations (the protocol says it) and a few words of the discussion's last sentence.
- **Not done (left to the authors):** the placeholders; the state size of Quant-Amp-ELO-Celo2 in Table I (it
  was measured only before its runs); a limitation on the missing Muon arm; the threshold, resolution and
  padding in the definition of the micro Dice; the element-wise gradient clip of the ELO arms; two more related
  works on quantum learned optimizers; the capitalization of two reference titles, kept as their sources give
  them (D50); balancing the columns of the last page.
- **Abstract and wording (the author, 2026-12-08):** the abstract said more than an IEEE abstract should
  ("o abstract fala mais coisa do que deve. siga o padrao do IEEE de abstrct"). It is now one paragraph of 200
  words: purpose, method, the paired differences of the planned and added comparisons, the limits. The five mean
  scores and the description of each circuit left it; they are in Table I and in Section III. The sentence on
  what the two papers do not evaluate was rewritten. "Hand-designed" and "designed by hand" were replaced in
  both articles ("ja disse que isto nao é uma expressao boa"): Adam and AdamW "update the parameters by a fixed
  formula", "fixed-formula optimizer", "the AdamW baseline".
  The introduction's paragraph "The study grew in steps…" was removed ("you dont need that"); one sentence
  keeps the fact a reader needs there: the comparison of Celo2 with AdamW was fixed before the first run, the
  others were added later, each variant with its planned comparison fixed before its runs (Section III-E has
  the full account).
- **Abstract without numbers, and no "added later" in the summary sections (the author, 2026-12-08: "abstract
  is not results"; "we do not need to say that some were added later. this is our reasearch as full"):** the
  abstract (184 words) now gives the findings in words (ELO-Celo2 highest and ahead of AdamW, Celo2 slightly
  behind AdamW, neither variant improved on the published ELO-Celo2); the numbers are in Section IV and Table I.
  The abstract, the introduction and the conclusion no longer say which optimizers were added later. Kept, for
  the author to decide: Section III-E ("Order of the comparisons"), the footnotes of Table I, the run-in heads
  of IV-B, one sentence of the discussion and the limitation on eight unadjusted comparisons, which say which
  comparison was fixed before its data were seen; that bears on how the unadjusted intervals are read.
- **The simulator of Quant-ELO-Celo2 is not named in the six pages (the author, 2026-12-08: "do not say this was
  not in pennylane"):** the sentence "In the tests of the code, the simulator matches PennyLane and explicit
  gate matrices to within 10^-5" was removed from Section III-C. The article still says that the circuit is
  simulated exactly, without sampling noise or quantum hardware, and it does not say that this circuit ran in
  PennyLane: it is simulated by the study's own code (`src/quantlo/`), checked against PennyLane in the tests
  (D43). Section III-D still says, correctly, that the circuit of Quant-Amp-ELO-Celo2 is defined and executed by
  PennyLane. The repository, its README and the model cards keep the full account.
- **The check on the meta-training tasks is not a claim of an advantage (the author, 2026-12-08: "dangerous
  saying that we beat elo-celo2 that was not true"):** Section III-C gave "0.703 with the quantum-layer network
  and 0.695 with the published weights" side by side, which reads as a win. Both numbers are the record's
  (`metatrain/runs/quant_elo_celo2/record.json`) and stay, but the sentence now says what the check was for
  (to confirm that the meta-training had produced a working optimizer), that 0.703 is at the level of the
  published weights (0.695), and that with one meta-training run and three seeds the difference is not evidence
  of an advantage. The sentence "The published ELO-Celo2 weights cannot be used in this network…" before it
  was rewritten for clarity.
- **Fig. 2(b) is the validation score against the training step (the author, 2026-12-08: the gap to ELO-Celo2
  "is not a good graph … check what other articles use as metrics graphs and use the same"):** the Celo2 and
  ELO papers compare optimizers with the validation metric (loss or accuracy) on the y-axis against the training
  step or tokens on the x-axis, one line per optimizer, on linear axes (Celo2, Figs. 1 to 3 and 5; ELO, Fig. 5),
  and give final scores in a table (ELO, Table 1). Panel (b) now does the same: the validation micro Dice at
  each of the ten validations, mean of the five folds, one line per optimizer. It has no bands (the ±1 SD bands
  of the first version overlapped, which is what made it unreadable in D60) and is a little wider than panel
  (a). The paired gap of D60 is no longer drawn; the text still gives its numbers.
- **Fig. 2 is a loss graph and an accuracy graph (the author, later on 2026-12-08: "what is fig 2 graph b; make
  a loss or accuracy graph is way better"):** panel (b) had no label on its y-axis and a title that did not say
  what it showed. Fig. 2 is now, as Fig. 2 of the Celo2 paper: (a) the training loss, averaged over the 1,250
  steps before each validation (`train_windows.csv`, log axis, as panel (c) of the full article's figure), and
  (b) the validation micro Dice, each against the optimizer step, mean of the five folds, one line per
  optimizer. The learning-rate screen left the figure; its results stay in Section IV-A (the best rates, the
  scores at the highest rate, the six rates of each variant) and in Table II of the full article. Section IV-C
  cites panel (a) with a sentence of the full article (ELO-Celo2's training loss below Celo2's in every window
  on every fold).
- **The run time of the two quantum-layer variants is not reported as a cost (the author, 2026-12-08: "time of
  quant to celo isnt a good thing in convergence cost since we are in simulated not quantum hardware"):** the
  circuits are simulated on the training GPU, so the time and the memory of their update measure the
  simulation, not the cost of running a circuit. Section IV-C no longer gives the update time of
  Quant-ELO-Celo2 (245.4 ms, 2.7 times ELO-Celo2's) nor the run times of the two variants (216.2 and 218.1 min,
  26.7% and 27.8% more than AdamW); it says in one sentence that their run time measures the simulation and is
  not compared. Table I gives "--" for their run time and memory, with a note; the conclusion no longer gives
  their time; the limitation says the same. The figures stay in `paper/analysis/out/cost.csv`, in the full
  article and in the findings notes. The cost of Celo2 and ELO-Celo2 against AdamW is unchanged.
- **The six pages no longer say which comparison was planned and which was added (the author, 2026-12-08:
  "again you dont need to say that some was added later... just compare our tests that we made"):** asked
  whether the wording should also leave the body, with the note that it bears on how eight unadjusted intervals
  are read, the author decided that it should. Removed: the paragraph "Order of the comparisons" of III-E
  (replaced by a neutral "Comparisons" paragraph that lists the pairs and keeps the rule for calling a result a
  gain), the footnotes a, b, c of Table I, the qualifiers of the run-in heads of IV-B, "in the comparison
  planned for it", "by the rule fixed before its runs", "not planned", "not a confirmatory result", the
  commits of the pre-specification in Data and Code Availability. Kept, in neutral form: the limitation that
  eight comparisons are reported without adjustment and that with a Bonferroni adjustment only the two
  intervals of ELO-Celo2 would exclude zero. No comparison is presented as confirmatory. The order in which the
  comparisons were fixed remains recorded here (D12, D39, D44, D55) and in the full article.
- **The discussion compares the quantum-layer variants with ELO-Celo2 only (the author, 2026-12-08: "just
  compare quant with elo-celo2 on V discussion"):** "and their intervals against AdamW included zero" left the
  discussion; the differences of the variants from AdamW stay in Section IV-B and in Table I. The first
  paragraph of the discussion is headed "AdamW, Celo2 and ELO-Celo2" and no longer says that a comparison was
  added.
- **The discussion was rewritten and its paragraph on further study removed (the author, 2026-12-08: the
  paragraph "seems irrelevant and easily removable"; "rewrite the V discussion with relevant writting"; the page
  limit is a maximum, not a target):** the paragraph "Where a further study of the quantum layers could start"
  (what the one meta-training run changed in the layer: 0.11 rad, 0.23, 0.21, 0.69 rad, the 0.04 against 0.30
  ablation, 0.165 rad, the layout hypothesis, three directions) left the six pages; it stays in the full article
  and in `metatrain/what_moved.py`. The discussion now has three paragraphs: the three optimizers; transfer;
  the quantum-layer variants compared with ELO-Celo2, with why the result is read narrowly (one meta-training
  run each, made by us, against the authors' released weights), the two circuits ending close to each other,
  and two next steps (a classical network meta-trained in the same way, several meta-training runs). The
  conclusion's next steps follow it. The checks of the removed sentences were removed.
- **The limitation on eight unadjusted comparisons was removed (the author, 2026-12-08: "irrelevant"):** the
  paragraph "Multiple comparisons" (eight comparisons on one test set, unadjusted; with a Bonferroni adjustment
  only the two intervals of ELO-Celo2 would exclude zero) left the limitations. The note of Table I still says
  that the intervals are not adjusted for the number of comparisons, and the discussion still says that the
  interval of Celo2 against AdamW would include zero if it were a fifth wider. The check of the Bonferroni
  statement stays in `check_numbers.py` as a fact about the data; the sentence is no longer in the text.
- **The first sentences of the limitation on the quantum-layer variants were removed (the author, 2026-12-08:
  "irrelevant also"):** "Each variant was meta-trained once … so the comparisons with it also contain the
  difference between our runs and that of the ELO authors" and "The layer of Quant-Amp-ELO-Celo2 has 4 trainable
  values where the others have 72, so its comparisons are not matched in parameters" left the limitations. The
  discussion keeps both facts (a single meta-training run made by us against the authors' released weights; 72
  and 4 trainable values), and the abstract keeps "each meta-trained once for this study". The paragraph keeps
  the simulation, the later GPU driver and the ELO commit. With this cut the article, references included,
  is six pages long.
- **The date of the later ELO commit is in the text (the author, 2026-12-08):** commit 5af631c of the ELO
  repository ("Restore PES accumulator on buffer warm-restart") is dated 2026-11-15, read again from the
  repository on 2026-12-08 (D50 had recorded it); the commit used for both meta-trainings, f6744c9, is dated
  2026-10-10. The limitation now reads "a later commit (5af631c, of 15 November 2026)".
- **The limitation on the statistics was removed (the author, 2026-12-08: "irrelevant"):** the paragraph that
  said that the five models of an optimizer share three quarters of their training images and one test set, so
  that the five differences are not independent and the interval is likely too narrow (Nadeau and Bengio), and
  that the interval describes the variation over folds and seeds, not over test sets, left the six pages, with
  its reference. Claude noted to the author that this is the caveat that bears most on the reported intervals;
  the author's decision stands. Section III-E still says how the interval is computed (paired by fold, t with
  4 degrees of freedom), and the discussion still says that the interval of Celo2 against AdamW would include
  zero if it were a fifth wider. The full article keeps the paragraph.
- **The order of the gates of Quant-Amp-ELO-Celo2 was checked (the author: "the sequence is hadarmard amp rot.
  check image"):** the circuit that ran, and that Fig. 1(b) draws from the QNode's tape, is amplitude loading,
  then a Hadamard gate, then R_Y(θ) on each qubit, then the ring of CNOT gates (`src/quantamp/layer.py`). This
  is the order of the design of 2026-12-01: "Hadamard (decided by the author) on every qubit, after the loading.
  Before the loading it would have no effect: the loading sets the whole state." The figure was not changed.
- **Transfer learning, said explicitly (the author, 2026-12-08: "we didnt trained everything, we used
  transferlearning"):** the runs did use transfer learning, in the form of fine-tuning: the encoder starts from
  its ImageNet weights and no layer is frozen. `segstudy.train.make_train_step` takes the gradient of the loss
  with respect to the whole parameter tree and the optimizer updates all of it (14,328,209 parameters: the
  cost benchmark times "one update of the 14.3 million parameters", and the learned rule acts on the 31
  convolution kernels, 20 of them in the encoder). The sentence "…which are initialized at random. All of them
  are trained." could be read as if the whole model started at random, so both articles now say: transfer
  learning by fine-tuning, the encoder from its ImageNet weights, the decoder and the head from a random
  initialization, no layer frozen. A frozen encoder would be another experiment; none was run.
- **Checks:** `paper_6p/analysis/check_numbers.py` passes (371 checks); the text ends on page 6; the full
  article's check passes (483).
- **Article:** six-page version: every section; full article: the wording only.
