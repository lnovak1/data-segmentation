# Study protocol: Celo2 vs AdamW on COCO 2017 person segmentation

This page fixes, before any training, how data are separated, how the study runs, and how results are
reported. Decision ids (`Dxx`) refer to [`decisions.md`](decisions.md).

## 1. Three disjoint sets in every run (D05–D07)

| Set | Size | Source | Used for |
|---|---|---|---|
| **Test** | 5,000 | all of COCO `val2017` | final evaluation only, once per finished model (§5) |
| **Validation** | ≈ 4,000 | fold *k* of the pool | the best checkpoint of each run; the LR choice in the screen |
| **Train** | ≈ 16,000 | the other four folds | gradient steps; the only set that is augmented |

The **pool** is 20,000 images drawn from `train2017` with seed 20261107, stratified by person-area bin (D06).
It is cut into 5 folds by `StratifiedGroupKFold`, keeping each near-duplicate group whole (D07, D08). The
committed `manifests/coco_person_v1.json` lists every id, group, fold and image hash, and is never rewritten:
a change is a new version.

## 2. How leakage is prevented

`load_manifest()` is the only way the code obtains image ids, and it validates the manifest every time.

| # | Leak path | Enforced by | Tested by |
|---|---|---|---|
| 1 | The same image in two sets | `data.manifest.validate_manifest` (via `load_manifest`) | `tests/unit/test_manifest.py::test_validate_refuses` (overlap, partition, two folds) |
| 2 | Near-copies across sets | `data.similarity.phash_links`, `data.manifest.groups_from_links`, `dropped_for_test` (chains, D36), `validate_manifest` | `tests/unit/test_similarity.py`, `test_validate_refuses[group_spans_folds, link_across_folds, link_pool_test]`, `test_pool_images_chained_to_a_test_image_are_dropped` |
| 3 | Same scene, different shot | `data.similarity.cosine_links`, `data.similarity.flickr_links` (uploaded together, D35); `data.audit.audit` | `tests/unit/test_audit.py::test_audit_flags_a_planted_cross_fold_duplicate`, `test_audit_flags_a_pool_image_uploaded_with_a_test_image`; `tests/unit/test_similarity.py::test_flickr_links_*` |
| 4 | Statistics fitted on the data | nothing is fitted: `model.normalize_u8` uses ImageNet constants; loss weights and threshold are fixed in the config | `tests/unit/test_loader.py::test_encode_uses_imagenet_constants` |
| 5 | BatchNorm statistics moved by evaluation | `train.make_eval_step` (inference mode, nothing written back) | `tests/integration/test_train.py::test_evaluation_leaves_params_and_batch_stats_identical` |
| 6 | A validation image served during training | `data.loader.TrainLoader` (built from train ids only); `train.assert_disjoint` | `tests/unit/test_loader.py::test_train_loader_yields_only_train_ids_over_full_epoch`; `test_assert_disjoint_names_shared_ids` |
| 7 | Augmenting validation or test | `data.loader.iter_eval` (no augmentation) | `tests/unit/test_loader.py::test_eval_inputs_identical_across_passes_and_last_batch_padded` |
| 8 | A resumed run switching manifest, fold or config | `train.run_fold` (identity check) | `tests/integration/test_train.py::test_resume_refuses_changed_config_or_manifest` |
| 9 | A cache built from other images | `data.cache.build_cache` (hash and size checks), `Cache.open` | `tests/unit/test_cache.py` |

Every run also logs the SHA-256 of the sorted id lists it used (`train_ids_sha256`, `val_ids_sha256`,
`test_ids_sha256`), so a reader can verify the separation from the records alone.

**Permitted uses of validation** (not leaks): choosing a run's best checkpoint and choosing the LR in the
screen. Neither puts validation pixels into the weights; both make validation scores optimistic, which is why
the headline numbers come from test (D10).

**Leakage audit.** Before the freeze, the manifest job reports, for every fold, how close each validation image
comes to any train image of its run, and for test against the pool, and shows the closest pairs on a page for
a person to confirm that none is the same scene, with the weakest links of the uploaded-together rule. No pair
may reach a threshold or be uploaded together (D08, D35). The thresholds, counts and the MLflow run id are
recorded in `docs/findings/`.

**Not checkable:** the ImageNet-pretrained encoder may have seen Flickr photos that are also in COCO (D16).

## 3. Stages

| Stage | Command | What runs |
|---|---|---|
| 0 | `segstudy submit manifest`, `fetch-manifest`, then the freeze | manifest and leakage audit; the manifest is committed and the commit tagged `protocol-v1` |
| 0 | `segstudy submit prepare`, `segstudy submit bench` | the verified cache; the optimizer cost benchmark |
| 1 | `segstudy submit screen` | fold 0, seed 0, both arms × LR grid {1e-5, 3e-5, 1e-4, 3e-4, 1e-3} |
| 2 | `segstudy submit cv` | each arm's selected LR on folds 1–4 (fold 0 is the screen run) |
| 3 | `segstudy submit test` | each fold model and the fold ensemble on the test set, behind the test lock |
| 4 | `segstudy report` | tables and figures from MLflow alone |

**Added arm** (D39, D40): ELO-Celo2 joined after the Celo2–AdamW result was reported. It runs stages 1 to 3
unchanged, queued by arm: `segstudy submit screen --arm elo_celo2`, then `cv` and `test` the same way (always
with `--arm`, because the other arms' test evaluations are behind the test lock). `segstudy fetch-weights` downloads its pinned
weight file. The primary table of stage 4 stays Celo2 − AdamW; the added arm's comparisons are written to
`added_arms.csv` once its test evaluation has finished.

**Second added arm** (D43, D44, D45): Quant-ELO-Celo2 is ELO-Celo2 with the second hidden layer of its update
network replaced by a simulated 4-qubit circuit (`docs/figures/quant_elo_celo2_circuit.pdf`); the recipe
around the network is ELO-Celo2's, unchanged. Its weights were meta-trained once for this study, with the ELO
authors' code and settings on the same four small image tasks (`metatrain/`), and are a file of the
repository, pinned by hash; nothing is downloaded for it. It runs stages 1 to 3 unchanged, queued by arm
(`segstudy submit screen --arm quant_elo_celo2`, then `cv` and `test`). Its planned comparison, fixed before
the arm had any run, is Quant-ELO-Celo2 − ELO-Celo2 on test micro Dice, paired by fold: "a gain" means that
the 95% t-interval lies above zero, and every other outcome is "no gain". It is written to `added_arms.csv`
with the arm's difference from AdamW. ELO-Celo2 was not meta-trained again here, so the comparison cannot
attribute a difference to the layer alone (D44).

**Third added arm** (D54, D55, D56): Quant-Amp-ELO-Celo2 is ELO-Celo2 with the second hidden layer of its update
network replaced by another 4-qubit circuit: the eight inputs and a constant are loaded at once as amplitudes,
followed by a Hadamard on each qubit, one layer of four trainable rotations and a ring of CNOTs. The layer has 4
trainable values where the one it replaces has 72 (279 against 347 in the network), and the circuit is executed
by PennyLane at every training step (`src/quantamp/`). The recipe around the network is ELO-Celo2's, unchanged.
Its weights were meta-trained once, with the ELO authors' code and settings on the same four small image tasks
(`experiments/quant_amp/`), and are a file of the repository, pinned by hash. It runs stages 1 to 3 unchanged,
queued by arm (`segstudy submit screen --arm quant_amp_elo_celo2`, then `cv` and `test`). Its planned
comparison, fixed before the arm had any run and after four arms had been scored, is Quant-Amp-ELO-Celo2 −
ELO-Celo2 on test micro Dice, paired by fold, with the rule of the second added arm: "a gain" means that the 95%
t-interval lies above zero, and every other outcome is "no gain". It is written to `added_arms.csv` with the
arm's differences from Quant-ELO-Celo2 and from AdamW, which are descriptions and not planned comparisons. The
comparison is not matched in trainable values and ELO-Celo2 was not meta-trained again here, so it cannot
attribute a difference to the layer alone (D55).

**One run** (D11, D22): 12,500 optimizer steps at batch 8, validation every 1,250 steps, the best of the 10
checkpoints by validation micro Dice (ties to the earlier). Seed = fold index, the same for both arms.

**LR selection rule** (D10, applied by code): the highest best-checkpoint validation micro Dice wins; ties go to
the smaller LR. If the winner is at an edge of what has been tried, the next half-decade value beyond it
(3e-6 then 1e-6 below; 3e-3 then 1e-2 above) is run first, at most twice per side. An LR whose run diverged
(non-finite loss) counts as tried with the worst score. The CV refuses to start while an extension is owed or while
any screen job lacks a final outcome (D34). The selected LRs are recorded as D24 (Celo2) and D25 (AdamW).

## 4. Jobs

Every job runs on the training PC from a clean checkout of a pushed commit (D19). Screen, CV and test jobs
refuse a commit that does not descend from `protocol-v1`.

## 5. The test lock

A test evaluation refuses to run if any fold of the arm's CV has not finished, if the code does not descend from
`protocol-v1`, or if the working tree is dirty. A second evaluation of the same CV needs a stated reason, is
flagged `reevaluation=true`, and needs its own register entry.

## 6. Statistics (D12)

- **Primary:** test micro Dice. Per fold *k*, d_k = Dice(Celo2, k) − Dice(AdamW, k). Reported: the mean d̄, its
  standard deviation, and the 95% interval d̄ ± t₀.₉₇₅,₄ · s/√5.
- **Secondary:** a paired bootstrap over the 5,000 test images for the two fold ensembles (10,000 resamples,
  seed 20261107, percentile interval; D28, D29); each arm's mean ± sd over folds of micro and per-image Dice,
  IoU, precision and recall; the cross-validated validation scores (fold 0 is optimistic, D10); training
  curves; optimizer update time and memory; wall-clock time.
- **Stated in the article:** with 5 folds a Wilcoxon signed-rank test cannot reach p < 0.05, so the headline is
  the effect size with its interval, not a p-value.

---

Frozen at tag protocol-v1; changes after the freeze need a decision entry.
