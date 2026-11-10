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
